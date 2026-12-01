# %% [0] Setup: download the CPS ASEC public-use files (2019-2026) from census.gov
import os, glob, zipfile, subprocess, json, io, time
import numpy as np, pandas as pd

YEARS = list(range(2019, 2027))
RAW = "/kaggle/working/raw"; OUT = "/kaggle/working/processed"   # notebook output = durable storage on Kaggle
os.makedirs(RAW, exist_ok=True); os.makedirs(OUT, exist_ok=True)
for y in YEARS:
    url = f"https://www2.census.gov/programs-surveys/cps/datasets/{y}/march/asecpub{str(y)[2:]}csv.zip"
    subprocess.run(["wget", "-q", "-O", f"{RAW}/asecpub{str(y)[2:]}csv.zip", url], check=True)
    print("downloaded", y, os.path.getsize(f"{RAW}/asecpub{str(y)[2:]}csv.zip") // 2**20, "MB", flush=True)

# %% [1] Person-level extract (age 16+), own-children counts from parent pointers, household and spouse links
P_COLS = ["PERIDNUM", "PH_SEQ", "PF_SEQ", "P_SEQ", "A_LINENO", "PERRP", "A_EXPRRP", "A_FAMREL", "A_SPOUSE", "PECOHAB",
          "PEPAR1", "PEPAR2", "A_AGE", "A_SEX", "PRDTRACE", "PEHSPNON", "A_HGA", "A_MARITL", "PRCITSHP", "PENATVTY",
          "PEINUSYR", "PEAFEVER", "PRDISFLG", "A_ENRLW", "A_FTPT", "A_HSCOL",
          "PEMLR", "A_CLSWKR", "PRCOW1", "A_HRS1", "A_USLHRS", "A_MJOCC", "A_MJIND", "PEIOOCC", "PEIOIND",
          "WEMOCG", "WEMIND", "OCCUP", "INDUSTRY", "WSAL_VAL", "ERN_VAL", "SEMP_VAL", "PEARNVAL", "PTOTVAL",
          "HRSWK", "WKSWORK", "WORKYN", "WEXP", "LJCW", "CLWK", "PTYN", "RSNNOTW", "PYRSN",
          "I_WSVAL", "I_ERNVAL", "I_HRSWK", "I_WKSWK", "MARSUPWT", "A_FNLWGT", "A_ERNLWT"]
H_COLS = ["H_SEQ", "GESTFIPS", "GEREG", "GTMETSTA", "HTOTVAL", "H_NUMPER"]
frames, counts = [], []
for y in YEARS:
    zf = zipfile.ZipFile(f"{RAW}/asecpub{str(y)[2:]}csv.zip")
    name = lambda stem: next(n for n in zf.namelist() if os.path.basename(n).lower().startswith(stem))
    hdr = pd.read_csv(zf.open(name("pppub")), nrows=0).columns
    use = [c for c in P_COLS if c in hdr]
    missing = sorted(set(P_COLS) - set(use))
    p = pd.read_csv(zf.open(name("pppub")), usecols=use)
    h = pd.read_csv(zf.open(name("hhpub")), usecols=H_COLS)
    n_all = len(p)
    # own children of each person: count household members whose parent pointer is this person's line number
    kids = p[["PH_SEQ", "A_LINENO", "A_AGE", "PEPAR1", "PEPAR2"]]
    rows = []
    for par in ("PEPAR1", "PEPAR2"):
        k = kids[kids[par] > 0][["PH_SEQ", par, "A_AGE"]].rename(columns={par: "A_LINENO"})
        rows.append(k)
    k = pd.concat(rows)
    k = k.assign(u6=(k.A_AGE < 6).astype(int), a6_17=((k.A_AGE >= 6) & (k.A_AGE <= 17)).astype(int),
                 u18=(k.A_AGE <= 17).astype(int)).groupby(["PH_SEQ", "A_LINENO"])[["u6", "a6_17", "u18"]].sum()
    k.columns = ["nkids_u6", "nkids_6_17", "nkids_u18"]
    p = p.merge(k, left_on=["PH_SEQ", "A_LINENO"], right_index=True, how="left")
    p[["nkids_u6", "nkids_6_17", "nkids_u18"]] = p[["nkids_u6", "nkids_6_17", "nkids_u18"]].fillna(0).astype(int)
    # spouse's earnings (same household, line number A_SPOUSE)
    sp = p[["PH_SEQ", "A_LINENO", "PEARNVAL", "A_AGE"]].rename(columns={"A_LINENO": "A_SPOUSE", "PEARNVAL": "SP_EARNVAL", "A_AGE": "SP_AGE"})
    p = p.merge(sp, on=["PH_SEQ", "A_SPOUSE"], how="left")
    p = p.merge(h, left_on="PH_SEQ", right_on="H_SEQ", how="left").drop(columns="H_SEQ")
    p = p[p.A_AGE >= 16].copy()
    p.insert(0, "YEAR", y); p.insert(1, "INCOME_YEAR", y - 1)
    for c in set(P_COLS) - set(use):
        p[c] = np.nan
    frames.append(p[["YEAR", "INCOME_YEAR"] + P_COLS + ["nkids_u6", "nkids_6_17", "nkids_u18", "SP_EARNVAL", "SP_AGE"] + H_COLS[1:]])
    counts.append({"year": y, "persons_all_ages": n_all, "persons_16plus": len(p), "missing_cols": ";".join(missing)})
    print(y, "persons", n_all, "16+", len(p), "missing", missing, flush=True)
df = pd.concat(frames, ignore_index=True)
df["PERIDNUM"] = df["PERIDNUM"].astype(str)
for c in df.columns:
    if df[c].dtype == "float64" and c not in ("MARSUPWT", "A_FNLWGT", "A_ERNLWT"):
        if df[c].notna().all() and (df[c] % 1 == 0).all():
            df[c] = df[c].astype("int64")
print(df.shape, df.memory_usage().sum() / 2**20, "MB")
df.to_parquet(f"{OUT}/cps_asec_2019_2026_persons16plus.parquet", index=False)
pd.DataFrame(counts).to_csv(f"{OUT}/file_counts.csv", index=False)

# %% [2] CPI-U annual averages (FRED CPIAUCSL), used to express earnings in constant dollars
cpi = None
for attempt in range(3):
    try:
        m = pd.read_csv("https://fred.stlouisfed.org/graph/fredgraph.csv?id=CPIAUCSL")
        m.columns = ["date", "cpi"]; m["year"] = pd.to_datetime(m.date).dt.year
        g = m.groupby("year").cpi.agg(["mean", "count"]).reset_index()
        # Oct 2025 was never published (federal shutdown), so 2025 is the mean of the 11 published months
        cpi = g[(g.year >= 2018) & (g["count"] >= 11)].rename(columns={"mean": "cpi_u", "count": "months"})[["year", "cpi_u", "months"]]
        cpi["source"] = "FRED CPIAUCSL (seasonally adjusted), mean of published months"
        break
    except Exception as e:
        print("FRED failed", e); time.sleep(5)
assert cpi is not None and set(range(2018, 2026)) <= set(cpi.year), cpi
print(cpi)
cpi.to_csv(f"{OUT}/cpi_u_annual.csv", index=False)

# %% [3] Storage: this notebook's output (raw/ and processed/) is versioned on Kaggle and attached to the analysis notebook
readme = f"""CPS ASEC 2019-2026 (survey years; income years 2018-2025)
Source: U.S. Census Bureau public-use files (public domain)
https://www2.census.gov/programs-surveys/cps/datasets/<year>/march/asecpub<yy>csv.zip

raw/asecpub<yy>csv.zip          original Census files, unchanged (person, family, household, replicate weights)
processed/cps_asec_2019_2026_persons16plus.parquet   persons 16+, {len(df):,} rows, {df.shape[1]} columns
processed/cpi_u_annual.csv      CPI-U annual means (FRED CPIAUCSL; 2025 = 11 published months)
processed/file_counts.csv       record counts per survey year
Built by kaggle/data/cps_data.py (https://github.com/Onethybeing/us-labour-market-cps)
"""
open("/kaggle/working/README.txt", "w").write(readme)
for root, _, files in os.walk("/kaggle/working"):
    for f in files:
        print(os.path.join(root, f), os.path.getsize(os.path.join(root, f)) // 2**20, "MB")
