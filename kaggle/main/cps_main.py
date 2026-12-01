# %% [0] Setup: libraries, folders, data from the Hugging Face dataset repo
import os, glob, json, time, warnings, textwrap
import numpy as np, pandas as pd
import statsmodels.api as sm
from statsmodels.genmod.families import Binomial
from statsmodels.genmod.families.links import Probit as ProbitLink, Logit as LogitLink
from statsmodels.regression.quantile_regression import QuantReg
from statsmodels.stats.outliers_influence import variance_inflation_factor
from scipy import stats
from scipy.stats import norm
from sklearn.metrics import roc_auc_score, roc_curve
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
QUICK = False                      # make_main.py sets this; quick = 12% subsample, few bootstrap draws
SEED = 2026
rng = np.random.default_rng(SEED)
B_OB, B_HECK, B_RIF = (20, 10, 10) if QUICK else (200, 100, 100)
QR_N = 20000 if QUICK else 120000
W = "/kaggle/working" if os.path.exists("/kaggle") else "."
RES = f"{W}/results"; TAB = f"{RES}/tables"; FIG = f"{RES}/figures"; MOD = f"{RES}/model_output"
for p in (TAB, FIG, MOD):
    os.makedirs(p, exist_ok=True)
T0 = time.time()
def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)

# data: output of the Kaggle notebook onethybeing/cps-asec-data-build (attached as a kernel source)
pq = glob.glob("/kaggle/input/**/cps_asec_2019_2026_persons16plus.parquet", recursive=True)[0]
cpi_p = glob.glob("/kaggle/input/**/cpi_u_annual.csv", recursive=True)[0]
raw = pd.read_parquet(pq)
CPI = pd.read_csv(cpi_p).set_index("year").cpi_u
if QUICK:
    hh = raw[["YEAR", "PH_SEQ"]].drop_duplicates().sample(frac=0.12, random_state=SEED)
    raw = raw.merge(hh, on=["YEAR", "PH_SEQ"])
log("loaded", raw.shape, "CPI", CPI.to_dict())
R = {"quick": QUICK, "seed": SEED, "survey_years": "2019-2026", "income_years": "2018-2025",
     "n_raw_16plus": int(len(raw)), "cpi_base_year": 2025}

def save(df, name, index=False):
    df.to_csv(f"{TAB}/{name}.csv", index=index)
    return df

# ---- chart style (reference palette, light mode; thin marks, recessive grid) ----
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
C1, C2, C3, C4 = "#257de0", "#f47230", "#00b894", "#6a4ce2"      # blue, orange, aqua, violet
MEN, WOMEN = C1, C2
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7,
                     "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.8, "lines.markersize": 5.5,
                     "legend.frameon": False, "figure.dpi": 110, "savefig.dpi": 220, "axes.titleweight": "bold",
                     "axes.titlesize": 11, "axes.axisbelow": True})
def savefig(fig, name):
    fig.tight_layout()
    fig.savefig(f"{FIG}/{name}.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log("figure", name)

# %% [1] Variable coding and analysis samples
d = raw.copy()
d["w"] = d.MARSUPWT / 100.0                                   # ASEC supplement weight (2 implied decimals)
d["female"] = (d.A_SEX == 2).astype(int)
d["age"] = d.A_AGE.astype(float); d["age2"] = d.age ** 2 / 100
YRS = {31: 0, 32: 2.5, 33: 5.5, 34: 7.5, 35: 9, 36: 10, 37: 11, 38: 11.5, 39: 12, 40: 13, 41: 14, 42: 14,
       43: 16, 44: 18, 45: 19, 46: 20}
d["yrs_school"] = d.A_HGA.map(YRS)
d["educ"] = np.select([d.A_HGA <= 38, d.A_HGA == 39, d.A_HGA == 40, d.A_HGA.isin([41, 42]), d.A_HGA == 43, d.A_HGA >= 44],
                      ["Less than high school", "High school", "Some college", "Associate", "Bachelor's", "Advanced"], "NA")
EDU_ORDER = ["Less than high school", "High school", "Some college", "Associate", "Bachelor's", "Advanced"]
for c, lab in zip(["lt_hs", "hs", "some_col", "assoc", "ba", "adv"], EDU_ORDER):
    d[c] = (d.educ == lab).astype(int)
hisp = d.PEHSPNON == 1
d["hisp"] = hisp.astype(int)
d["nh_white"] = (~hisp & (d.PRDTRACE == 1)).astype(int)
d["nh_black"] = (~hisp & (d.PRDTRACE == 2)).astype(int)
d["nh_asian"] = (~hisp & (d.PRDTRACE == 4)).astype(int)
d["nh_other"] = 1 - d[["hisp", "nh_white", "nh_black", "nh_asian"]].sum(axis=1)
d["race"] = np.select([d.hisp == 1, d.nh_white == 1, d.nh_black == 1, d.nh_asian == 1],
                      ["Hispanic", "White", "Black", "Asian"], "Other")
d["married"] = d.A_MARITL.isin([1, 2]).astype(int)
d["prev_married"] = d.A_MARITL.isin([3, 4, 5, 6]).astype(int)
d["never_married"] = (d.A_MARITL == 7).astype(int)
d["foreign_born"] = d.PRCITSHP.isin([4, 5]).astype(int)
d["disabled"] = (d.PRDISFLG == 1).astype(int)
d["metro"] = (d.GTMETSTA == 1).astype(int)
for c, k in [("reg_ne", 1), ("reg_mw", 2), ("reg_s", 3), ("reg_w", 4)]:
    d[c] = (d.GEREG == k).astype(int)
d["kids_u6"] = d.nkids_u6.clip(upper=3); d["kids_6_17"] = d.nkids_6_17.clip(upper=4)
d["any_u6"] = (d.nkids_u6 > 0).astype(int)
d["lfp"] = d.PEMLR.between(1, 4).astype(int)
d["employed"] = d.PEMLR.isin([1, 2]).astype(int)
d["unemployed"] = d.PEMLR.isin([3, 4]).astype(int)
d["pexp"] = (d.age - d.yrs_school - 6).clip(lower=0); d["pexp2"] = d.pexp ** 2 / 100
YEARS = sorted(d.YEAR.unique())
for y in YEARS[1:]:
    d[f"y{y}"] = (d.YEAR == y).astype(int)
YD = [f"y{y}" for y in YEARS[1:]]
d["hhid"] = d.YEAR.astype(str) + "_" + d.PH_SEQ.astype(str)
d["defl"] = CPI[2025] / d.INCOME_YEAR.map(CPI)
log("LJCW codes", d.LJCW.value_counts().sort_index().to_dict())
log("WEMOCG codes", d.WEMOCG.value_counts().sort_index().to_dict())
log("WEMIND codes", d.WEMIND.value_counts().sort_index().to_dict())
log("I_ERNVAL codes", d.I_ERNVAL.value_counts().sort_index().to_dict())

flow = [("Persons aged 16+ in ASEC 2019-2026", len(d))]
lf = d[(d.age >= 25) & (d.age <= 64)]; flow.append(("Aged 25-64", len(lf)))
lf = lf[lf.PEMLR >= 1]; flow.append(("Civilian (labour-force status in universe)", len(lf)))
lf = lf[lf.educ != "NA"].copy(); flow.append(("LFP sample (valid education)", len(lf)))
# wage sample: wage-and-salary workers on their longest job last year
wg = lf[(lf.LJCW.between(1, 4)) & (lf.WSAL_VAL > 0) & (lf.WKSWORK >= 1) & (lf.HRSWK >= 1)].copy()
flow.append(("Wage and salary workers with positive earnings, weeks and hours", len(wg)))
wg["hourly_nom"] = wg.WSAL_VAL / (wg.WKSWORK * wg.HRSWK)
wg["hourly"] = wg.hourly_nom * wg.defl
p995 = wg.groupby("YEAR").hourly.transform(lambda s: s.quantile(0.995))
wg = wg[(wg.hourly_nom >= 3.625) & (wg.hourly <= p995)].copy()
flow.append(("Wage sample after trimming (below half the federal minimum, above 99.5th pct.)", len(wg)))
wg["lnw"] = np.log(wg.hourly)
wg["ln_earn"] = np.log(wg.WSAL_VAL * wg.defl)
wg["part_time"] = (wg.HRSWK < 35).astype(int)
wg["ftfy"] = ((wg.WKSWORK >= 50) & (wg.HRSWK >= 35)).astype(int)
wg["ln_hours"] = np.log(wg.HRSWK); wg["ln_weeks"] = np.log(wg.WKSWORK)
wg["imputed"] = ((wg.I_ERNVAL > 0) | (wg.I_WSVAL > 0) | (wg.I_HRSWK > 0) | (wg.I_WKSWK > 0)).astype(int)
# civilian major groups only: occupation 1-22, industry 1-13 (23/14 = armed forces, 24/15 = not in universe)
wg = wg[wg.WEMOCG.between(1, 22) & wg.WEMIND.between(1, 13)].copy()
flow.append(("Wage sample with a civilian occupation and industry of longest job", len(wg)))
OCC = pd.get_dummies(wg.WEMOCG.astype(int), prefix="occ", drop_first=True, dtype=int)
IND = pd.get_dummies(wg.WEMIND.astype(int), prefix="ind", drop_first=True, dtype=int)
wg = pd.concat([wg, OCC, IND], axis=1)
OCCV, INDV = list(OCC.columns), list(IND.columns)
STATE = pd.get_dummies(wg.GESTFIPS.astype(int), prefix="st", drop_first=True, dtype=int)
STV = list(STATE.columns)
flow_df = save(pd.DataFrame(flow, columns=["Step", "Observations"]), "sample_flow")
print(flow_df.to_string())
R.update({"n_lfp": int(len(lf)), "n_wage": int(len(wg)), "n_lfp_women": int(lf.female.sum()),
          "n_lfp_men": int((1 - lf.female).sum()), "n_wage_women": int(wg.female.sum()), "n_wage_men": int((1 - wg.female).sum()),
          "imputed_share": float(np.average(wg.imputed, weights=wg.w))})
counts = save(lf.groupby("YEAR").agg(lfp_sample=("lfp", "size"), women=("female", "sum")).join(
    wg.groupby("YEAR").agg(wage_sample=("lnw", "size"))).reset_index(), "sample_by_year")

# %% [2] Descriptive statistics and charts
def wmean(x, w):
    return float(np.average(x, weights=w))
DESC_VARS = [("lfp", "In labour force (March)"), ("employed", "Employed"), ("unemployed", "Unemployed"), ("age", "Age (years)"),
             ("yrs_school", "Years of schooling"), ("ba", "Bachelor's degree"), ("adv", "Advanced degree"), ("married", "Married, spouse present"),
             ("prev_married", "Previously married"), ("kids_u6", "Own children under 6"), ("kids_6_17", "Own children 6-17"),
             ("hisp", "Hispanic"), ("nh_black", "Black (non-Hispanic)"), ("nh_asian", "Asian (non-Hispanic)"),
             ("foreign_born", "Foreign born"), ("disabled", "Has a disability"), ("metro", "Lives in a metro area")]
rows = []
for v, lab in DESC_VARS:
    r = {"Variable": lab}
    for g, nm in [(lf, "All"), (lf[lf.female == 0], "Men"), (lf[lf.female == 1], "Women")]:
        r[f"{nm} mean"] = wmean(g[v], g.w)
    r["All sd"] = float(np.sqrt(np.cov(lf[v], aweights=lf.w)))
    rows.append(r)
desc_lfp = save(pd.DataFrame(rows), "summary_lfp_sample")
WDESC = [("hourly", "Real hourly wage (2025 $)"), ("lnw", "Log real hourly wage"), ("WSAL_VAL", "Annual wage and salary income (nominal $)"),
         ("HRSWK", "Usual weekly hours"), ("WKSWORK", "Weeks worked"), ("part_time", "Part time (<35 h)"), ("ftfy", "Full time, full year"),
         ("yrs_school", "Years of schooling"), ("pexp", "Potential experience (years)"), ("married", "Married, spouse present"),
         ("imputed", "Earnings or hours imputed")]
rows = []
for v, lab in WDESC:
    r = {"Variable": lab}
    for g, nm in [(wg, "All"), (wg[wg.female == 0], "Men"), (wg[wg.female == 1], "Women")]:
        r[f"{nm} mean"] = wmean(g[v], g.w)
    r["All sd"] = float(np.sqrt(np.cov(wg[v], aweights=wg.w)))
    rows.append(r)
desc_wage = save(pd.DataFrame(rows), "summary_wage_sample")
R["lfp_rate_men"] = wmean(lf[lf.female == 0].lfp, lf[lf.female == 0].w)
R["lfp_rate_women"] = wmean(lf[lf.female == 1].lfp, lf[lf.female == 1].w)
R["mean_wage_men"] = wmean(wg[wg.female == 0].hourly, wg[wg.female == 0].w)
R["mean_wage_women"] = wmean(wg[wg.female == 1].hourly, wg[wg.female == 1].w)
R["raw_gap_log"] = wmean(wg[wg.female == 0].lnw, wg[wg.female == 0].w) - wmean(wg[wg.female == 1].lnw, wg[wg.female == 1].w)

def wrate(df, by, v="lfp"):
    return df.groupby(by).apply(lambda g: pd.Series({"rate": np.average(g[v], weights=g.w), "n": len(g)})).reset_index()

# Fig 1: LFP by age and sex
lf["age5"] = (lf.age // 5 * 5).astype(int)
a = save(wrate(lf, ["female", "age5"]), "lfp_by_age_sex")
fig, ax = plt.subplots(figsize=(6.4, 3.6))
for f, col, lab in [(0, MEN, "Men"), (1, WOMEN, "Women")]:
    s = a[a.female == f]
    ax.plot(s.age5 + 2, 100 * s.rate, "-o", color=col, label=lab)
    ax.annotate(lab, (s.age5.iloc[0] + 2, 100 * s.rate.iloc[0]), xytext=(-4, 8), textcoords="offset points", color=INK, fontsize=9)
ax.set_xlabel("Age group (midpoint)"); ax.set_ylabel("Labour-force participation (%)"); ax.legend(loc="lower left")
ax.set_title("Participation by age and sex, 2019-2026 pooled"); savefig(fig, "fig01_lfp_by_age_sex")

# Fig 2: LFP and unemployment rate by survey year and sex (two panels, own axes)
y1 = save(wrate(lf, ["female", "YEAR"]), "lfp_by_year_sex")
u = lf[lf.lfp == 1]
y2 = save(wrate(u, ["female", "YEAR"], "unemployed"), "unemp_by_year_sex")
fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
for f, col, lab in [(0, MEN, "Men"), (1, WOMEN, "Women")]:
    axs[0].plot(y1[y1.female == f].YEAR, 100 * y1[y1.female == f].rate, "-o", color=col, label=lab)
    axs[1].plot(y2[y2.female == f].YEAR, 100 * y2[y2.female == f].rate, "-o", color=col, label=lab)
axs[0].set_title("Labour-force participation, age 25-64 (%)"); axs[1].set_title("Unemployment rate, age 25-64 (%)")
for ax in axs:
    ax.set_xticks(YEARS); ax.tick_params(axis="x", labelsize=8); ax.set_xlabel("ASEC survey year (March)")
axs[0].legend(); savefig(fig, "fig02_lfp_unemp_by_year")

# Fig 3: LFP by education and sex
e = save(wrate(lf, ["female", "educ"]), "lfp_by_educ_sex")
fig, ax = plt.subplots(figsize=(7.2, 3.6)); xs = np.arange(len(EDU_ORDER)); bw = 0.38
for i, (f, col, lab) in enumerate([(0, MEN, "Men"), (1, WOMEN, "Women")]):
    s = e[e.female == f].set_index("educ").loc[EDU_ORDER]
    bars = ax.bar(xs + (i - 0.5) * (bw + 0.02), 100 * s.rate, width=bw, color=col, label=lab)
    for b, v in zip(bars, s.rate):
        ax.text(b.get_x() + b.get_width() / 2, 100 * v + 1, f"{100 * v:.0f}", ha="center", fontsize=7.5, color=INK)
ax.set_xticks(xs); ax.set_xticklabels([t.replace(" than ", " than\n") for t in EDU_ORDER], fontsize=8.5)
ax.set_ylim(0, 105); ax.set_ylabel("Participation (%)"); ax.legend(loc="upper left", ncol=2)
ax.set_title("Participation by education and sex"); savefig(fig, "fig03_lfp_by_educ_sex")

# Fig 4: participation by number of own children under 6, by sex and marital status
lf["ku6"] = lf.nkids_u6.clip(upper=2).map({0: "0", 1: "1", 2: "2+"})
lf["mar3"] = np.select([lf.married == 1, lf.prev_married == 1], ["Married", "Previously married"], "Never married")
k = save(wrate(lf, ["female", "mar3", "ku6"]), "lfp_by_kids_marital_sex")
fig, axs = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
MAR = ["Married", "Previously married", "Never married"]; cols = [C1, C2, C3]
for ax, f, ttl in [(axs[0], 0, "Men"), (axs[1], 1, "Women")]:
    for i, (m, col) in enumerate(zip(MAR, cols)):
        s = k[(k.female == f) & (k.mar3 == m)].set_index("ku6").reindex(["0", "1", "2+"])
        ax.bar(np.arange(3) + (i - 1) * 0.27, 100 * s.rate, width=0.25, color=col, label=m)
    ax.set_xticks(range(3)); ax.set_xticklabels(["0", "1", "2+"]); ax.set_xlabel("Own children under 6"); ax.set_title(ttl)
axs[0].set_ylabel("Participation (%)"); axs[0].set_ylim(0, 100)
h_, l_ = axs[1].get_legend_handles_labels(); fig.legend(h_, l_, loc="upper center", ncol=3, fontsize=9, bbox_to_anchor=(0.5, 1.07))
savefig(fig, "fig04_lfp_by_children")

# Fig 5: distribution of log real hourly wage by sex
fig, ax = plt.subplots(figsize=(6.4, 3.6)); grid = np.linspace(1.3, 5.6, 300)
for f, col, lab in [(0, MEN, "Men"), (1, WOMEN, "Women")]:
    s = wg[wg.female == f].sample(min(60000, (wg.female == f).sum()), random_state=SEED)
    kde = stats.gaussian_kde(s.lnw, weights=s.w)
    ax.plot(grid, kde(grid), color=col, label=lab)
ax.set_xlabel("Log real hourly wage (2025 dollars)"); ax.set_ylabel("Density"); ax.legend()
sec = ax.secondary_xaxis("top", functions=(np.exp, np.log)); sec.set_xticks([5, 10, 20, 40, 80, 160]); sec.set_xlabel("$ per hour")
ax.set_title("Wage distributions of men and women", pad=28); savefig(fig, "fig05_wage_density")

# Fig 6: age-earnings profiles by sex and degree
wg["ba_plus"] = (wg.ba + wg.adv).clip(upper=1)
ae = save(wg.groupby(["female", "ba_plus", "age"]).apply(lambda g: np.average(g.lnw, weights=g.w)).rename("mean_lnw").reset_index(), "age_earnings_profiles")
fig, ax = plt.subplots(figsize=(6.4, 3.6))
for f, col, lab in [(0, MEN, "Men"), (1, WOMEN, "Women")]:
    for bp, ls in [(1, "-"), (0, "--")]:
        s = ae[(ae.female == f) & (ae.ba_plus == bp)]
        sm_ = s.mean_lnw.rolling(3, center=True, min_periods=1).mean()
        ax.plot(s.age, np.exp(sm_), ls, color=col, label=f"{lab}, {'bachelor+' if bp else 'no bachelor'}")
ax.set_xlabel("Age"); ax.set_ylabel("Geometric mean hourly wage (2025 $)"); ax.legend(fontsize=8, ncol=2)
ax.set_title("Age-earnings profiles"); savefig(fig, "fig06_age_earnings")

# correlation matrix of main regressors (LFP sample)
CORRV = ["lfp", "female", "age", "yrs_school", "married", "kids_u6", "kids_6_17", "foreign_born", "disabled", "metro", "hisp", "nh_black"]
cm = lf[CORRV].sample(min(200000, len(lf)), random_state=SEED).corr()
save(cm.round(3), "correlation_matrix", index=True)
fig, ax = plt.subplots(figsize=(6.6, 5.4))
from matplotlib.colors import LinearSegmentedColormap
div = LinearSegmentedColormap.from_list("div", ["#ec4647", "#efefef", "#257de0"])
im = ax.imshow(cm.values, cmap=div, vmin=-1, vmax=1)
ax.set_xticks(range(len(CORRV))); ax.set_yticks(range(len(CORRV)))
ax.set_xticklabels(CORRV, rotation=60, ha="right", fontsize=8); ax.set_yticklabels(CORRV, fontsize=8); ax.grid(False)
for i in range(len(CORRV)):
    for j in range(len(CORRV)):
        ax.text(j, i, f"{cm.values[i, j]:.2f}", ha="center", va="center", fontsize=6.5, color=INK)
fig.colorbar(im, ax=ax, fraction=0.04); ax.set_title("Correlation matrix, LFP sample"); savefig(fig, "fig07_correlation")

# %% [3] Bivariate tests: chi-square (LFP x group, by sex), Welch t and Mann-Whitney (wages)
rows = []
for f, nm in [(0, "Men"), (1, "Women")]:
    s = lf[lf.female == f]
    for v, lab in [("educ", "Education"), ("mar3", "Marital status"), ("ku6", "Children under 6"), ("race", "Race/ethnicity"),
                   ("foreign_born", "Foreign born"), ("disabled", "Disability")]:
        tab = pd.crosstab(s[v], s.lfp)
        chi2, p, dof, _ = stats.chi2_contingency(tab)
        V = np.sqrt(chi2 / (tab.values.sum() * (min(tab.shape) - 1)))
        rows.append({"Sex": nm, "Variable": lab, "chi2": chi2, "df": dof, "p": p, "Cramers V": V})
chi = save(pd.DataFrame(rows), "chi_square_tests")
m_, f_ = wg[wg.female == 0].lnw, wg[wg.female == 1].lnw
t = stats.ttest_ind(m_, f_, equal_var=False)
mw = stats.mannwhitneyu(m_.sample(50000, random_state=1, replace=len(m_) < 50000), f_.sample(50000, random_state=1, replace=len(f_) < 50000))
ttab = save(pd.DataFrame([{"Test": "Welch t-test, log wage men vs women", "Statistic": t.statistic, "p": t.pvalue,
                           "Mean men": m_.mean(), "Mean women": f_.mean()},
                          {"Test": "Mann-Whitney U, log wage (50,000 each)", "Statistic": mw.statistic, "p": mw.pvalue,
                           "Mean men": m_.median(), "Mean women": f_.median()}]), "wage_tests")

# %% [4] Labour-force participation: probit (main), logit and LPM, by sex; AMEs with delta-method SEs
LFPX = ["age", "age2", "lt_hs", "some_col", "assoc", "ba", "adv", "nh_black", "hisp", "nh_asian", "nh_other", "married",
        "prev_married", "kids_u6", "kids_6_17", "foreign_born", "disabled", "metro", "reg_mw", "reg_s", "reg_w"] + YD
LABEL = {"age": "Age (years)", "lt_hs": "Less than high school", "some_col": "Some college", "assoc": "Associate degree",
         "ba": "Bachelor's degree", "adv": "Advanced degree", "nh_black": "Black", "hisp": "Hispanic", "nh_asian": "Asian",
         "nh_other": "Other race", "married": "Married", "prev_married": "Previously married", "kids_u6": "Children under 6 (each)",
         "kids_6_17": "Children 6-17 (each)", "foreign_born": "Foreign born", "disabled": "Disability", "metro": "Metro area",
         "reg_mw": "Midwest", "reg_s": "South", "reg_w": "West", "female": "Female", "yrs_school": "Years of schooling",
         "pexp": "Potential experience", "part_time": "Part time", "imr": "Inverse Mills ratio", "ln_othinc": "Log other household income"}
LABEL.update({f"y{y}": f"Year {y}" for y in YEARS})
QUAD = {"age": "age2", "pexp": "pexp2"}

def fit_glm(df, y, X, link, w="w", cluster="hhid"):
    Xm = sm.add_constant(df[X].astype(float)); wn = df[w] / df[w].mean()
    fam = Binomial(link=ProbitLink() if link == "probit" else LogitLink())
    res = sm.GLM(df[y].astype(float), Xm, family=fam, var_weights=wn).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(df[cluster])[0]})
    return res, Xm, wn.values

def ame(res, Xm, wt, link):
    """Average marginal effects (weighted); discrete change for 0/1 regressors, derivative (incl. quadratic) otherwise."""
    cols = list(Xm.columns); Xv = Xm.values
    binary = {c for c in cols if c != "const" and set(np.unique(Xv[:, cols.index(c)])) <= {0.0, 1.0}}
    F = (lambda z: norm.cdf(z)) if link == "probit" else (lambda z: 1 / (1 + np.exp(-z)))
    f = (lambda z: norm.pdf(z)) if link == "probit" else (lambda z: np.exp(-z) / (1 + np.exp(-z)) ** 2)
    names = [c for c in cols if c != "const" and c not in QUAD.values()]
    def est(b):
        xb = Xv @ b; out = []
        for c in names:
            j = cols.index(c)
            if c in binary:
                out.append(np.average(F(xb + b[j] * (1 - Xv[:, j])) - F(xb - b[j] * Xv[:, j]), weights=wt))
            elif c in QUAD and QUAD[c] in cols:
                jj = cols.index(QUAD[c]); out.append(np.average(f(xb) * (b[j] + 2 * b[jj] * Xv[:, j] / 100), weights=wt))
            else:
                out.append(np.average(f(xb) * b[j], weights=wt))
        return np.array(out)
    b = res.params.values; V = res.cov_params().values; m = est(b)
    G = np.zeros((len(m), len(b)))
    for k in range(len(b)):
        h = 1e-5 * max(1, abs(b[k])); bp = b.copy(); bp[k] += h; bm = b.copy(); bm[k] -= h
        G[:, k] = (est(bp) - est(bm)) / (2 * h)
    se = np.sqrt(np.diag(G @ V @ G.T)); z = m / se
    return pd.DataFrame({"Variable": names, "AME": m, "SE": se, "z": z, "p": 2 * norm.sf(np.abs(z)),
                         "CI low": m - 1.96 * se, "CI high": m + 1.96 * se})

def fit_lpm(df, y, X, w="w", cluster="hhid"):
    Xm = sm.add_constant(df[X].astype(float))
    return sm.WLS(df[y].astype(float), Xm, weights=df[w]).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(df[cluster])[0]})

def hosmer_lemeshow(y, p, g=10):
    q = pd.qcut(p, g, labels=False, duplicates="drop"); dfh = pd.DataFrame({"y": y, "p": p, "q": q}).groupby("q")
    obs, exp_, n = dfh.y.sum(), dfh.p.sum(), dfh.size()
    hl = (((obs - exp_) ** 2) / (exp_ * (1 - exp_ / n))).sum()
    return hl, stats.chi2.sf(hl, len(obs) - 2)

lfp_models, ame_tabs, fit_rows, roc_pts = {}, [], [], []
for f, nm in [(0, "Men"), (1, "Women")]:
    s = lf[lf.female == f]
    for link in ["probit", "logit"]:
        res, Xm, wt = fit_glm(s, "lfp", LFPX, link)
        lfp_models[(nm, link)] = res
        a_ = ame(res, Xm, wt, link); a_.insert(0, "Model", link); a_.insert(0, "Sex", nm); ame_tabs.append(a_)
        p_hat = res.predict(Xm); yv = s.lfp.values
        auc = roc_auc_score(yv, p_hat, sample_weight=s.w); hl, hlp = hosmer_lemeshow(yv, p_hat.values)
        llf = res.llf; lln = res.llnull
        lr = 2 * (llf - lln)
        pred = (p_hat >= 0.5).astype(int)
        fit_rows.append({"Sex": nm, "Model": link, "N": len(s), "Weighted LR chi2": lr, "df": len(LFPX),
                         "McFadden pseudo R2": 1 - llf / lln, "AUC": auc, "Correctly classified (0.5)": np.average(pred == yv, weights=s.w),
                         "Sensitivity": np.average(pred[yv == 1] == 1, weights=s.w[yv == 1]),
                         "Specificity": np.average(pred[yv == 0] == 0, weights=s.w[yv == 0]),
                         "Hosmer-Lemeshow": hl, "HL p": hlp, "AIC": res.aic})
        if link == "probit":
            fpr, tpr, _ = roc_curve(yv, p_hat, sample_weight=s.w); idx = np.linspace(0, len(fpr) - 1, 200).astype(int)
            roc_pts.append(pd.DataFrame({"Sex": nm, "fpr": fpr[idx], "tpr": tpr[idx]}))
            open(f"{MOD}/lfp_probit_{nm.lower()}.txt", "w").write(str(res.summary()))
        log("LFP", nm, link, "done")
    lp = fit_lpm(s, "lfp", LFPX); lfp_models[(nm, "lpm")] = lp
    a_ = pd.DataFrame({"Variable": lp.params.index, "AME": lp.params.values, "SE": lp.bse.values, "z": lp.tvalues.values,
                       "p": lp.pvalues.values, "CI low": lp.conf_int()[0].values, "CI high": lp.conf_int()[1].values})
    a_ = a_[(a_.Variable != "const") & (a_.Variable != "age2")]
    a_.loc[a_.Variable == "age", "AME"] = np.average(lp.params["age"] + 2 * lp.params["age2"] * s.age / 100, weights=s.w)
    a_.insert(0, "Model", "lpm"); a_.insert(0, "Sex", nm); ame_tabs.append(a_)
    fit_rows.append({"Sex": nm, "Model": "lpm", "N": len(s), "R2": lp.rsquared})
    open(f"{MOD}/lfp_lpm_{nm.lower()}.txt", "w").write(str(lp.summary()))
AME_LFP = save(pd.concat(ame_tabs, ignore_index=True), "lfp_ame_all_models")
save(pd.DataFrame(fit_rows), "lfp_model_fit")
save(pd.concat(roc_pts), "lfp_roc_points")
coef_rows = []
for (nm, link), res in lfp_models.items():
    for v in res.params.index:
        coef_rows.append({"Sex": nm, "Model": link, "Variable": v, "Coef": res.params[v], "SE": res.bse[v], "p": res.pvalues[v]})
save(pd.DataFrame(coef_rows), "lfp_coefficients")

# pooled model with a female dummy (and female x children interactions)
res_p, Xp, wtp = fit_glm(lf, "lfp", ["female"] + LFPX, "probit")
ap = ame(res_p, Xp, wtp, "probit"); save(ap, "lfp_pooled_probit_ame")
R["ame_female_pooled"] = float(ap.set_index("Variable").loc["female", "AME"])
R["ame_female_pooled_p"] = float(ap.set_index("Variable").loc["female", "p"])
lf["fem_ku6"] = lf.female * lf.kids_u6; lf["fem_married"] = lf.female * lf.married
lpi = fit_lpm(lf, "lfp", ["female", "fem_ku6", "fem_married"] + LFPX)
save(pd.DataFrame({"Variable": lpi.params.index, "Coef": lpi.params.values, "SE": lpi.bse.values, "p": lpi.pvalues.values}), "lfp_pooled_lpm_interactions")
R["lpm_fem_ku6"] = float(lpi.params["fem_ku6"]); R["lpm_fem_ku6_p"] = float(lpi.pvalues["fem_ku6"])
for nm in ["Men", "Women"]:
    t_ = AME_LFP[(AME_LFP.Sex == nm) & (AME_LFP.Model == "probit")].set_index("Variable")
    for v in ["kids_u6", "kids_6_17", "ba", "adv", "married", "disabled", "lt_hs", "foreign_born"]:
        R[f"ame_{v}_{nm.lower()}"] = float(t_.loc[v, "AME"]); R[f"ame_{v}_{nm.lower()}_p"] = float(t_.loc[v, "p"])

# VIF (women, 60k subsample)
sv = lf[lf.female == 1].sample(min(60000, int(lf.female.sum())), random_state=SEED)
Xv_ = sm.add_constant(sv[[c for c in LFPX if c not in YD and c != "age2"]].astype(float))
vif = save(pd.DataFrame({"Variable": Xv_.columns[1:], "VIF": [variance_inflation_factor(Xv_.values, i) for i in range(1, Xv_.shape[1])]}), "vif_lfp")
R["max_vif"] = float(vif.VIF.max())

# Fig 8: AMEs of the probit, men vs women
SHOW = ["lt_hs", "some_col", "assoc", "ba", "adv", "married", "prev_married", "kids_u6", "kids_6_17", "nh_black", "hisp", "nh_asian",
        "foreign_born", "disabled", "metro"]
fig, ax = plt.subplots(figsize=(7, 5.6)); ys = np.arange(len(SHOW))[::-1]
for k_, (nm, col, off) in enumerate([("Men", MEN, 0.17), ("Women", WOMEN, -0.17)]):
    t_ = AME_LFP[(AME_LFP.Sex == nm) & (AME_LFP.Model == "probit")].set_index("Variable").loc[SHOW]
    ax.errorbar(100 * t_.AME, ys + off, xerr=[100 * (t_.AME - t_["CI low"]), 100 * (t_["CI high"] - t_.AME)], fmt="o", color=col,
                ms=5.5, elinewidth=1.2, capsize=0, label=nm)
ax.axvline(0, color=INK2, lw=0.8); ax.set_yticks(ys); ax.set_yticklabels([LABEL[v] for v in SHOW], fontsize=8.5)
ax.set_xlabel("Average marginal effect on participation (percentage points)"); ax.legend(loc="upper left")
ax.set_title("Probit AMEs of participation, by sex (95% CI)"); savefig(fig, "fig08_lfp_ame")

# Fig 9: ROC curves
roc = pd.concat(roc_pts)
fig, ax = plt.subplots(figsize=(4.6, 4.2))
fr = pd.DataFrame(fit_rows)
for nm, col in [("Men", MEN), ("Women", WOMEN)]:
    s = roc[roc.Sex == nm]; auc = fr[(fr.Sex == nm) & (fr.Model == "probit")].AUC.iloc[0]
    ax.plot(s.fpr, s.tpr, color=col, label=f"{nm} (AUC = {auc:.3f})")
ax.plot([0, 1], [0, 1], ":", color=INK2, lw=1); ax.set_xlabel("False-positive rate"); ax.set_ylabel("True-positive rate")
ax.legend(loc="lower right"); ax.set_title("ROC curves, probit participation models"); savefig(fig, "fig09_roc")

# Year-specific effect of a child under 6 on participation (LPM with any_u6 x year), women and men
rows = []
for f, nm in [(0, "Men"), (1, "Women")]:
    s = lf[lf.female == f].copy(); IX = []
    for y in YEARS:
        s[f"u6_{y}"] = s.any_u6 * (s.YEAR == y); IX.append(f"u6_{y}")
    m = fit_lpm(s, "lfp", [c for c in LFPX if c != "kids_u6"] + IX)
    for y in YEARS:
        c = f"u6_{y}"; rows.append({"Sex": nm, "Year": y, "Effect": m.params[c], "SE": m.bse[c], "p": m.pvalues[c]})
u6y = save(pd.DataFrame(rows), "child_u6_effect_by_year")
fig, ax = plt.subplots(figsize=(6.6, 3.6))
for nm, col, off in [("Men", MEN, -0.08), ("Women", WOMEN, 0.08)]:
    s = u6y[u6y.Sex == nm]
    ax.errorbar(s.Year + off, 100 * s.Effect, yerr=196 * s.SE, fmt="-o", color=col, label=nm, elinewidth=1.1, capsize=0)
ax.axhline(0, color=INK2, lw=0.8); ax.set_xticks(YEARS); ax.set_xlabel("ASEC survey year")
ax.set_ylabel("Effect of a child under 6 (pp)"); ax.legend(); ax.set_title("Participation gap of parents of young children, by year")
savefig(fig, "fig10_child_effect_by_year")
R["u6_effect_women_min"] = float(u6y[u6y.Sex == "Women"].Effect.min()); R["u6_effect_women_max"] = float(u6y[u6y.Sex == "Women"].Effect.max())
R["u6_effect_women_2021"] = float(u6y[(u6y.Sex == "Women") & (u6y.Year == 2021)].Effect.iloc[0])
R["u6_effect_women_2019"] = float(u6y[(u6y.Sex == "Women") & (u6y.Year == 2019)].Effect.iloc[0])
R["u6_effect_women_2026"] = float(u6y[(u6y.Sex == "Women") & (u6y.Year == YEARS[-1])].Effect.iloc[0])

# %% [5] Wage equations: Mincer OLS (WLS, state-clustered SEs), returns to schooling by year, Heckman two-step
DEM = ["nh_black", "hisp", "nh_asian", "nh_other", "married", "prev_married", "kids_u6", "kids_6_17", "foreign_born", "metro",
       "reg_mw", "reg_s", "reg_w"]
def wls(df, y, X, w="w", cluster="GESTFIPS", weighted=True):
    X = [c for c in X if df[c].nunique() > 1]          # drop regressors that are constant in a subsample
    Xm = sm.add_constant(df[X].astype(float))
    mod = sm.WLS(df[y], Xm, weights=df[w]) if weighted else sm.OLS(df[y], Xm)
    return mod.fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(df[cluster])[0]})
SPEC = {"M1 Mincer": ["yrs_school", "pexp", "pexp2"] + YD,
        "M2 + female, demographics": ["yrs_school", "pexp", "pexp2", "female"] + DEM + YD,
        "M3 + hours, occupation, industry": ["yrs_school", "pexp", "pexp2", "female", "part_time"] + DEM + YD + OCCV + INDV,
        "M4 M3 + state FE": ["yrs_school", "pexp", "pexp2", "female", "part_time"] + [c for c in DEM if not c.startswith("reg_")] + YD + OCCV + INDV + STV}
wgS = pd.concat([wg, STATE], axis=1)
wage_models, rows = {}, []
for nm, X in SPEC.items():
    m = wls(wgS, "lnw", X); wage_models[nm] = m
    for v in ["yrs_school", "pexp", "pexp2", "female", "part_time", "married", "kids_u6", "nh_black", "hisp", "nh_asian", "foreign_born", "metro"]:
        if v in m.params:
            rows.append({"Model": nm, "Variable": v, "Coef": m.params[v], "SE": m.bse[v], "p": m.pvalues[v]})
    rows.append({"Model": nm, "Variable": "N", "Coef": m.nobs}); rows.append({"Model": nm, "Variable": "R2", "Coef": m.rsquared})
    open(f"{MOD}/wage_{nm.split()[0].lower()}.txt", "w").write(str(m.summary()))
    log("wage", nm, "R2", round(m.rsquared, 3))
for f, nm in [(0, "Men"), (1, "Women")]:
    s = wg[wg.female == f]; X = [c for c in SPEC["M3 + hours, occupation, industry"] if c != "female"]
    m = wls(s, "lnw", X); wage_models[f"M3 {nm}"] = m
    for v in ["yrs_school", "pexp", "pexp2", "part_time", "married", "kids_u6", "nh_black", "hisp", "nh_asian", "foreign_born", "metro"]:
        rows.append({"Model": f"M3 {nm}", "Variable": v, "Coef": m.params[v], "SE": m.bse[v], "p": m.pvalues[v]})
    rows.append({"Model": f"M3 {nm}", "Variable": "N", "Coef": m.nobs}); rows.append({"Model": f"M3 {nm}", "Variable": "R2", "Coef": m.rsquared})
WAGE = save(pd.DataFrame(rows), "wage_models")
# education dummies (sheepskin) specification
m5 = wls(wg, "lnw", ["lt_hs", "some_col", "assoc", "ba", "adv", "pexp", "pexp2", "female"] + DEM + YD)
save(pd.DataFrame({"Variable": m5.params.index, "Coef": m5.params.values, "SE": m5.bse.values, "p": m5.pvalues.values}).iloc[:9], "wage_educ_dummies")
R.update({"ret_school_m1": float(wage_models["M1 Mincer"].params["yrs_school"]), "ret_school_m2": float(wage_models["M2 + female, demographics"].params["yrs_school"]),
          "ret_school_m3": float(wage_models["M3 + hours, occupation, industry"].params["yrs_school"]),
          "female_m2": float(wage_models["M2 + female, demographics"].params["female"]), "female_m3": float(wage_models["M3 + hours, occupation, industry"].params["female"]),
          "female_m4": float(wage_models["M4 M3 + state FE"].params["female"]), "r2_m1": float(wage_models["M1 Mincer"].rsquared),
          "r2_m3": float(wage_models["M3 + hours, occupation, industry"].rsquared),
          "pexp_m2": float(wage_models["M2 + female, demographics"].params["pexp"]), "pexp2_m2": float(wage_models["M2 + female, demographics"].params["pexp2"]),
          "ba_premium": float(m5.params["ba"]), "adv_premium": float(m5.params["adv"]), "lths_penalty": float(m5.params["lt_hs"])})
R["exp_peak_m2"] = float(-R["pexp_m2"] / (2 * R["pexp2_m2"] / 100))

# returns to schooling and adjusted gap by income year
rows = []
for y in YEARS:
    s = wg[wg.YEAR == y]
    for grp, ss in [("Men", s[s.female == 0]), ("Women", s[s.female == 1])]:
        m = wls(ss, "lnw", ["yrs_school", "pexp", "pexp2"] + DEM)
        rows.append({"Year": y, "Income year": y - 1, "Group": grp, "Return": m.params["yrs_school"], "SE": m.bse["yrs_school"]})
    m2 = wls(s, "lnw", [c for c in SPEC["M3 + hours, occupation, industry"] if c not in YD])
    raw_gap = np.average(s[s.female == 0].lnw, weights=s[s.female == 0].w) - np.average(s[s.female == 1].lnw, weights=s[s.female == 1].w)
    rows.append({"Year": y, "Income year": y - 1, "Group": "Adjusted gap (M3)", "Return": -m2.params["female"], "SE": m2.bse["female"]})
    rows.append({"Year": y, "Income year": y - 1, "Group": "Raw gap", "Return": raw_gap, "SE": np.nan})
RY = save(pd.DataFrame(rows), "returns_and_gap_by_year")
fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.5))
for g, col in [("Men", MEN), ("Women", WOMEN)]:
    s = RY[RY.Group == g]
    axs[0].errorbar(s["Income year"], 100 * s.Return, yerr=196 * s.SE, fmt="-o", color=col, label=g, elinewidth=1.1)
axs[0].set_title("Return to a year of schooling (%)"); axs[0].legend()
for g, col in [("Raw gap", C1), ("Adjusted gap (M3)", C2)]:
    s = RY[RY.Group == g]
    axs[1].plot(s["Income year"], 100 * s.Return, "-o", color=col, label=g)
axs[1].set_title("Gender gap in log hourly wage (x100)"); axs[1].legend(); axs[1].set_ylim(bottom=0)
for ax in axs:
    ax.set_xlabel("Income year"); ax.set_xticks(sorted(RY["Income year"].unique())); ax.tick_params(axis="x", labelsize=8)
savefig(fig, "fig11_returns_gap_by_year")

# Heckman two-step: selection = has a valid wage last year, among non-self-employed civilians 25-64
lf["othinc"] = ((lf.HTOTVAL - lf.PEARNVAL).clip(lower=0) * lf.defl) / 1000
lf["ln_othinc"] = np.log1p(lf.othinc)
sel = lf[~lf.LJCW.isin([5, 6, 7])].copy()
key = wg[["YEAR", "PH_SEQ", "A_LINENO", "lnw"]]
sel = sel.merge(key, on=["YEAR", "PH_SEQ", "A_LINENO"], how="left"); sel["s"] = sel.lnw.notna().astype(int)
HX = ["yrs_school", "pexp", "pexp2", "nh_black", "hisp", "nh_asian", "nh_other", "foreign_born", "metro", "reg_mw", "reg_s", "reg_w"] + YD
ZX = HX + ["married", "prev_married", "kids_u6", "kids_6_17", "ln_othinc"]
def heckman(df, start=None, HX=HX, ZX=ZX):
    Z = sm.add_constant(df[ZX].astype(float)).values
    pr = sm.Probit(df.s.values, Z).fit(disp=0, start_params=start, maxiter=100)
    zg = Z @ pr.params; imr = norm.pdf(zg) / norm.cdf(zg)
    o = df.s.values == 1
    X = np.column_stack([np.ones(o.sum()), df.loc[o, HX].astype(float).values, imr[o]])
    b = np.linalg.lstsq(X, df.lnw.values[o], rcond=None)[0]
    e = df.lnw.values[o] - X @ b
    delta = imr[o] * (imr[o] + zg[o]); sig = np.sqrt(e @ e / o.sum() + b[-1] ** 2 * delta.mean())
    return b, pr.params, b[-1] / sig, pr
heck_rows = []
HXB = HX + ["married", "prev_married"]          # variant B: marital status in both equations
ZXB = HXB + ["kids_u6", "kids_6_17", "ln_othinc"]
for f, nm in [(0, "Men"), (1, "Women")]:
    s = sel[sel.female == f].reset_index(drop=True)
    bB_, _, rhoB, _ = heckman(s, HX=HXB, ZX=ZXB)
    namesB = ["const"] + HXB + ["imr"]
    for v in ("yrs_school", "imr"):
        heck_rows.append({"Sex": nm, "Variable": f"variant B: {v}", "Heckman": bB_[namesB.index(v)]})
    heck_rows.append({"Sex": nm, "Variable": "variant B: rho", "Heckman": rhoB})
    R[f"heckB_imr_{nm.lower()}"] = float(bB_[-1]); R[f"heckB_ret_{nm.lower()}"] = float(bB_[namesB.index("yrs_school")]); R[f"heckB_rho_{nm.lower()}"] = float(rhoB)
    b, g0, rho, pr = heckman(s)
    hh_ids = s.hhid.values; uniq = np.unique(hh_ids); idx_by = pd.Series(np.arange(len(s))).groupby(hh_ids).apply(np.array)
    draws = []
    for r in range(B_HECK):
        pick = rng.choice(len(uniq), len(uniq), replace=True)
        ii = np.concatenate(idx_by.iloc[pick].values)
        try:
            bb, _, rr, _ = heckman(s.iloc[ii].reset_index(drop=True), start=g0); draws.append(np.r_[bb, rr])
        except Exception as ex:
            log("heckman draw failed", ex)
        if r % 20 == 0:
            log("heckman", nm, r)
    draws = np.array(draws); se = draws.std(axis=0, ddof=1)
    names = ["const"] + HX + ["imr"]
    ols = sm.OLS(s.lnw[s.s == 1], sm.add_constant(s.loc[s.s == 1, HX].astype(float))).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(s.hhid[s.s == 1])[0]})
    for i, v in enumerate(names):
        if v in ("yrs_school", "pexp", "pexp2", "imr", "foreign_born", "nh_black", "hisp"):
            heck_rows.append({"Sex": nm, "Variable": v, "Heckman": b[i], "Bootstrap SE": se[i], "p": 2 * norm.sf(abs(b[i] / se[i])),
                              "OLS (selected)": ols.params.get(v, np.nan), "OLS SE": ols.bse.get(v, np.nan)})
    heck_rows.append({"Sex": nm, "Variable": "rho", "Heckman": rho, "Bootstrap SE": se[-1]})
    heck_rows.append({"Sex": nm, "Variable": "selection rate", "Heckman": s.s.mean()})
    for v in ["kids_u6", "kids_6_17", "ln_othinc", "married"]:
        j = ["const"] + ZX
        heck_rows.append({"Sex": nm, "Variable": f"selection: {v}", "Heckman": pr.params[j.index(v)], "Bootstrap SE": pr.bse[j.index(v)],
                          "p": pr.pvalues[j.index(v)]})
    R[f"heck_imr_{nm.lower()}"] = float(b[-1]); R[f"heck_imr_p_{nm.lower()}"] = float(2 * norm.sf(abs(b[-1] / se[-2])))
    R[f"heck_ret_{nm.lower()}"] = float(b[names.index("yrs_school")]); R[f"ols_ret_{nm.lower()}"] = float(ols.params["yrs_school"])
    R[f"heck_rho_{nm.lower()}"] = float(rho); R[f"heck_selrate_{nm.lower()}"] = float(s.s.mean())
    log("heckman", nm, "imr", b[-1], "rho", rho)
HECK = save(pd.DataFrame(heck_rows), "heckman_two_step")

# %% [6] Oaxaca-Blinder decomposition of the gender wage gap (pooled reference, bootstrap SEs, three specifications)
GROUPS = {"Education": ["lt_hs", "some_col", "assoc", "ba", "adv"], "Experience": ["pexp", "pexp2"],
          "Race and ethnicity": ["nh_black", "hisp", "nh_asian", "nh_other"], "Family (marriage, children)": ["married", "prev_married", "kids_u6", "kids_6_17"],
          "Nativity and location": ["foreign_born", "metro", "reg_mw", "reg_s", "reg_w"], "Survey year": YD,
          "Part-time work": ["part_time"], "Occupation": OCCV, "Industry": INDV}
OBSPEC = {"S1 Human capital": ["Education", "Experience", "Survey year"],
          "S2 + demographics": ["Education", "Experience", "Survey year", "Race and ethnicity", "Family (marriage, children)", "Nativity and location"],
          "S3 + hours, occupation, industry": list(GROUPS)}
def wlsq(X, y, w):
    sw = np.sqrt(w); return np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]
def oaxaca(df, X, ref="pooled", y="lnw"):
    A, Bm = df[df.female == 0], df[df.female == 1]
    XA = np.column_stack([np.ones(len(A)), A[X].values.astype(float)]); XB = np.column_stack([np.ones(len(Bm)), Bm[X].values.astype(float)])
    bA = wlsq(XA, A[y].values, A.w.values); bB = wlsq(XB, Bm[y].values, Bm.w.values)
    if ref == "pooled":
        XP = np.column_stack([np.ones(len(df)), df[X].values.astype(float), df.female.values])
        bR = wlsq(XP, df[y].values, df.w.values)[:-1]
    elif ref == "male": bR = bA
    elif ref == "female": bR = bB
    elif ref == "reimers": bR = 0.5 * bA + 0.5 * bB
    elif ref == "cotton":
        sA = A.w.sum() / df.w.sum(); bR = sA * bA + (1 - sA) * bB
    xA = np.average(XA, axis=0, weights=A.w); xB = np.average(XB, axis=0, weights=Bm.w)
    det = (xA - xB) * bR
    gap = xA @ bA - xB @ bB
    return {"gap": gap, "explained": det.sum(), "unexplained": gap - det.sum(), "detail": det[1:]}
ob_rows, ob_det = [], []
for sname, groups in OBSPEC.items():
    X = sum([GROUPS[g] for g in groups], [])
    base = wg[X + ["lnw", "w", "female"]]
    full = oaxaca(base, X)
    boots = []
    ia, ib = np.where(wg.female.values == 0)[0], np.where(wg.female.values == 1)[0]
    for r in range(B_OB):
        ii = np.r_[rng.choice(ia, len(ia)), rng.choice(ib, len(ib))]
        o = oaxaca(base.iloc[ii], X); boots.append([o["gap"], o["explained"], o["unexplained"]] + [o["detail"][[X.index(v) for v in GROUPS[g]]].sum() for g in groups])
    boots = np.array(boots); se = boots.std(axis=0, ddof=1)
    for i, comp in enumerate(["gap", "explained", "unexplained"]):
        ob_rows.append({"Specification": sname, "Component": comp, "Estimate": full[comp], "Bootstrap SE": se[i],
                        "Share of gap": full[comp] / full["gap"], "p": 2 * norm.sf(abs(full[comp] / se[i]))})
    for k, g in enumerate(groups):
        v = full["detail"][[X.index(c) for c in GROUPS[g]]].sum()
        ob_det.append({"Specification": sname, "Group": g, "Explained contribution": v, "Bootstrap SE": se[3 + k], "Share of gap": v / full["gap"]})
    log("oaxaca", sname, {k: round(full[k], 4) for k in ("gap", "explained", "unexplained")})
OB = save(pd.DataFrame(ob_rows), "oaxaca_summary"); OBD = save(pd.DataFrame(ob_det), "oaxaca_detailed")
X3 = sum([GROUPS[g] for g in OBSPEC["S3 + hours, occupation, industry"]], [])
alt = []
for ref, lab in [("pooled", "Pooled (Neumark/Jann)"), ("male", "Male coefficients (Blinder)"), ("female", "Female coefficients (Oaxaca)"),
                 ("reimers", "Reimers (0.5/0.5)"), ("cotton", "Cotton (employment shares)")]:
    o = oaxaca(wg, X3, ref); alt.append({"Reference": lab, "Gap": o["gap"], "Explained": o["explained"], "Unexplained": o["unexplained"],
                                        "Unexplained share": o["unexplained"] / o["gap"]})
save(pd.DataFrame(alt), "oaxaca_reference_sensitivity")
peryear = []
for y in YEARS:
    s = wg[wg.YEAR == y]; o = oaxaca(s, [c for c in X3 if c not in YD])
    peryear.append({"Income year": y - 1, "Gap": o["gap"], "Explained": o["explained"], "Unexplained": o["unexplained"]})
OBY = save(pd.DataFrame(peryear), "oaxaca_by_year")
ob3 = OB[OB.Specification == "S3 + hours, occupation, industry"].set_index("Component")
ob2 = OB[OB.Specification == "S2 + demographics"].set_index("Component")
ob1 = OB[OB.Specification == "S1 Human capital"].set_index("Component")
R.update({"ob_gap": float(ob3.loc["gap", "Estimate"]), "ob_expl_s3": float(ob3.loc["explained", "Estimate"]), "ob_unexpl_s3": float(ob3.loc["unexplained", "Estimate"]),
          "ob_unexpl_s3_se": float(ob3.loc["unexplained", "Bootstrap SE"]), "ob_unexpl_share_s3": float(ob3.loc["unexplained", "Share of gap"]),
          "ob_unexpl_s1": float(ob1.loc["unexplained", "Estimate"]), "ob_unexpl_s2": float(ob2.loc["unexplained", "Estimate"]),
          "ob_expl_s1": float(ob1.loc["explained", "Estimate"]), "ob_expl_s2": float(ob2.loc["explained", "Estimate"])})
d3 = OBD[OBD.Specification == "S3 + hours, occupation, industry"].set_index("Group")
for g in GROUPS:
    R["ob_det_" + g.split()[0].lower().replace("-", "")] = float(d3.loc[g, "Explained contribution"])

# Fig 12: decomposition by specification (bars) and detailed explained contributions
fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.9), gridspec_kw={"width_ratios": [1, 1.25]})
specs = list(OBSPEC); xs = np.arange(len(specs))
ex = [OB[(OB.Specification == s) & (OB.Component == "explained")].Estimate.iloc[0] for s in specs]
ux = [OB[(OB.Specification == s) & (OB.Component == "unexplained")].Estimate.iloc[0] for s in specs]
axs[0].bar(xs - 0.2, 100 * np.array(ex), 0.38, color=C1, label="Explained"); axs[0].bar(xs + 0.2, 100 * np.array(ux), 0.38, color=C2, label="Unexplained")
axs[0].axhline(100 * R["ob_gap"], color=INK2, ls="--", lw=1)
axs[0].text(len(specs) - 0.05, 100 * R["ob_gap"] + 0.5, f"total gap {100 * R['ob_gap']:.1f}", ha="right", va="bottom", fontsize=8, color=INK)
axs[0].set_xticks(xs); axs[0].set_xticklabels(["S1", "S2", "S3"], fontsize=9.5)
axs[0].set_xlabel("Specification (S1 human capital; S2 + demographics; S3 + job)", fontsize=8.5)
axs[0].set_ylabel("Log points x100"); axs[0].legend(loc="upper right", ncol=2, fontsize=8); axs[0].set_title("Explained and unexplained gap")
axs[0].set_xlim(-0.6, len(specs)); axs[0].set_ylim(top=100 * max(max(ux), R["ob_gap"]) + 9)
d3s = d3.sort_values("Explained contribution")
axs[1].barh(range(len(d3s)), 100 * d3s["Explained contribution"], xerr=196 * d3s["Bootstrap SE"], error_kw={"ecolor": INK2, "elinewidth": 1}, color=[C1 if v > 0 else C3 for v in d3s["Explained contribution"]], height=0.6)
axs[1].set_yticks(range(len(d3s))); axs[1].set_yticklabels(d3s.index, fontsize=8.5); axs[1].axvline(0, color=INK2, lw=0.8)
axs[1].set_xlabel("Contribution to the gap (log points x100)"); axs[1].set_title("Detailed explained part (S3)")
savefig(fig, "fig12_oaxaca")

fig, ax = plt.subplots(figsize=(6.4, 3.5))
for c, col in [("Gap", C1), ("Explained", C3), ("Unexplained", C2)]:
    ax.plot(OBY["Income year"], 100 * OBY[c], "-o", color=col, label=c)
ax.set_xlabel("Income year"); ax.set_ylabel("Log points x100"); ax.set_xticks(OBY["Income year"]); ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
ax.set_ylim(bottom=min(0, 100 * OBY.Explained.min() - 2)); ax.set_title("Oaxaca-Blinder decomposition by income year (S3)")
savefig(fig, "fig13_oaxaca_by_year")

# %% [7] Distribution: RIF-OB decomposition at quantiles and conditional quantile regressions
def wquant(x, w, q):
    i = np.argsort(x); x, w = x[i], w[i]; c = (np.cumsum(w) - 0.5 * w) / w.sum(); return np.interp(q, c, x)
def wdens(x, w, pt):
    w = w / w.sum(); sd = np.sqrt(np.cov(x, aweights=w)); iqr = wquant(x, w, 0.75) - wquant(x, w, 0.25)
    h = 0.9 * min(sd, iqr / 1.34) * (1 / np.sum(w ** 2)) ** (-0.2)
    return np.sum(w * norm.pdf((pt - x) / h)) / h
def rif(y, w, tau):
    q = wquant(y, w, tau); fq = wdens(y, w, q); return q + (tau - (y <= q)) / fq
TAUS = [0.1, 0.25, 0.5, 0.75, 0.9]
def rif_ob(df, X, tau):
    A, Bm = df[df.female == 0], df[df.female == 1]
    ra, rb = rif(A.lnw.values, A.w.values, tau), rif(Bm.lnw.values, Bm.w.values, tau)
    XA = np.column_stack([np.ones(len(A)), A[X].values.astype(float)]); XB = np.column_stack([np.ones(len(Bm)), Bm[X].values.astype(float)])
    bA, bB = wlsq(XA, ra, A.w.values), wlsq(XB, rb, Bm.w.values)
    xA = np.average(XA, axis=0, weights=A.w); xB = np.average(XB, axis=0, weights=Bm.w)
    gap = xA @ bA - xB @ bB; expl = (xA - xB) @ bA
    return gap, expl, gap - expl
rif_rows = []
for tau in TAUS:
    g, e_, u_ = rif_ob(wg, X3, tau)
    bs = []
    for r in range(B_RIF):
        ii = rng.choice(len(wg), min(len(wg), 150000), replace=True); bs.append(rif_ob(wg.iloc[ii], X3, tau))
    bs = np.array(bs); scale = np.sqrt(min(len(wg), 150000) / len(wg)); se = bs.std(axis=0, ddof=1) * scale
    rif_rows.append({"Quantile": tau, "Gap": g, "Gap SE": se[0], "Explained": e_, "Explained SE": se[1], "Unexplained": u_, "Unexplained SE": se[2]})
    log("RIF", tau, round(g, 4), round(u_, 4))
RIF = save(pd.DataFrame(rif_rows), "rif_oaxaca_quantiles")
qs = wg.sample(min(QR_N, len(wg)), random_state=SEED)
QX = ["female"] + [c for c in X3]
Xq = sm.add_constant(qs[QX].astype(float)); qrows = []
for tau in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
    m = QuantReg(qs.lnw, Xq).fit(q=tau, max_iter=5000)
    qrows.append({"Quantile": tau, "Female": m.params["female"], "SE": m.bse["female"], "Years of schooling (S2 returns)": np.nan})
    log("QR", tau, round(m.params["female"], 4))
ols_q = sm.OLS(qs.lnw, Xq).fit(cov_type="HC1")
QR = save(pd.DataFrame(qrows), "quantile_regression_female")
R.update({"rif_gap_q10": float(RIF.Gap.iloc[0]), "rif_gap_q50": float(RIF.Gap.iloc[2]), "rif_gap_q90": float(RIF.Gap.iloc[-1]),
          "rif_unexpl_q10": float(RIF.Unexplained.iloc[0]), "rif_unexpl_q50": float(RIF.Unexplained.iloc[2]), "rif_unexpl_q90": float(RIF.Unexplained.iloc[-1]),
          "rif_unexpl_q90_se": float(RIF["Unexplained SE"].iloc[-1]), "rif_unexpl_q10_se": float(RIF["Unexplained SE"].iloc[0]),
          "qr_female_q10": float(QR.Female.iloc[0]), "qr_female_q50": float(QR.Female.iloc[4]), "qr_female_q90": float(QR.Female.iloc[-1]),
          "qr_female_ols": float(ols_q.params["female"]), "qr_n": int(len(qs))})
fig, axs = plt.subplots(1, 2, figsize=(9.4, 3.6))
for c, col in [("Gap", C1), ("Explained", C3), ("Unexplained", C2)]:
    axs[0].errorbar(RIF.Quantile, 100 * RIF[c], yerr=196 * RIF[c + " SE"], fmt="-o", color=col, label=c, elinewidth=1)
axs[0].set_xlabel("Quantile of the wage distribution"); axs[0].set_ylabel("Log points x100"); axs[0].legend(fontsize=8)
axs[0].set_title("RIF decomposition across the distribution"); axs[0].set_xticks(TAUS)
axs[1].fill_between(QR.Quantile, 100 * (QR.Female - 1.96 * QR.SE), 100 * (QR.Female + 1.96 * QR.SE), color=C2, alpha=0.2, lw=0)
axs[1].plot(QR.Quantile, 100 * QR.Female, "-o", color=C2, label="Quantile regression")
axs[1].axhline(100 * ols_q.params["female"], color=C1, ls="--", label="OLS")
axs[1].set_xlabel("Quantile"); axs[1].set_ylabel("Female coefficient x100"); axs[1].legend(fontsize=8)
axs[1].set_title("Conditional female wage gap (S3 controls)"); savefig(fig, "fig14_distribution")

# %% [8] Robustness checks
rob = []
def gap_of(df, X, label, weighted=True, y="lnw"):
    m = wls(df, y, X, weighted=weighted); rob.append({"Check": label, "Female coef": m.params["female"], "SE": m.bse["female"], "N": int(m.nobs)})
XM3 = SPEC["M3 + hours, occupation, industry"]
gap_of(wg, XM3, "Baseline (M3, weighted, state-clustered)")
gap_of(wg, XM3, "Unweighted", weighted=False)
gap_of(wg[wg.imputed == 0], XM3, "Drop imputed earnings/hours")
gap_of(wg[wg.ftfy == 1], [c for c in XM3 if c != "part_time"], "Full-time, full-year workers")
gap_of(wg[wg.age <= 54], XM3, "Prime age 25-54")
gap_of(wg[~wg.INCOME_YEAR.isin([2020, 2021])], XM3, "Excluding income years 2020-2021")
gap_of(wgS, SPEC["M4 M3 + state FE"], "State fixed effects")
gap_of(wg.assign(ln_annual=wg.ln_earn), [c for c in XM3 if c != "part_time"] + ["ln_hours", "ln_weeks"], "Log annual earnings, hours and weeks controls", y="ln_annual")
gap_of(wg[(wg.never_married == 1) & (wg.nkids_u18 == 0)], [c for c in XM3 if c not in ("married", "prev_married", "kids_u6", "kids_6_17")], "Never married, no children")
gap_of(wg[wg.ba_plus == 1], XM3, "Bachelor's degree or more")
gap_of(wg[wg.ba_plus == 0], XM3, "No bachelor's degree")
ROB = save(pd.DataFrame(rob), "robustness_gender_gap")
fig, ax = plt.subplots(figsize=(7, 4.2)); ys = np.arange(len(ROB))[::-1]
ax.errorbar(100 * ROB["Female coef"], ys, xerr=196 * ROB.SE, fmt="o", color=C2, elinewidth=1.2)
ax.axvline(100 * ROB["Female coef"].iloc[0], color=INK2, ls="--", lw=0.8); ax.axvline(0, color=INK2, lw=0.6)
ax.set_yticks(ys); ax.set_yticklabels(ROB.Check, fontsize=8.5); ax.set_xlabel("Female coefficient (log points x100), 95% CI")
ax.set_title("Robustness of the adjusted gender wage gap"); savefig(fig, "fig15_robustness_gap")
R.update({"rob_female_min": float(ROB["Female coef"].min()), "rob_female_max": float(ROB["Female coef"].max()),
          "rob_never_married": float(ROB.set_index("Check").loc["Never married, no children", "Female coef"]),
          "rob_ba": float(ROB.set_index("Check").loc["Bachelor's degree or more", "Female coef"]),
          "rob_noba": float(ROB.set_index("Check").loc["No bachelor's degree", "Female coef"])})
# LFP robustness: probit vs logit vs LPM AMEs; unweighted; prime age; state FE (LPM)
rl = []
KEYV = ["kids_u6", "kids_6_17", "married", "ba", "adv", "lt_hs", "disabled"]
for nm in ["Men", "Women"]:
    for mdl in ["probit", "logit", "lpm"]:
        t_ = AME_LFP[(AME_LFP.Sex == nm) & (AME_LFP.Model == mdl)].set_index("Variable")
        rl.append({"Sex": nm, "Check": mdl.upper() if mdl == "lpm" else mdl.capitalize(), **{v: t_.loc[v, "AME"] for v in KEYV}})
    s = lf[lf.female == (nm == "Women")]
    for lab, ss, wcol in [("Probit, unweighted", s, None), ("Probit, prime age 25-54", s[s.age <= 54], "w")]:
        if wcol is None:
            ss = ss.assign(w1=1.0); res, Xm, wt = fit_glm(ss, "lfp", LFPX, "probit", w="w1")
        else:
            res, Xm, wt = fit_glm(ss, "lfp", LFPX, "probit")
        t_ = ame(res, Xm, wt, "probit").set_index("Variable"); rl.append({"Sex": nm, "Check": lab, **{v: t_.loc[v, "AME"] for v in KEYV}})
    sS = pd.concat([s, pd.get_dummies(s.GESTFIPS.astype(int), prefix="st", drop_first=True, dtype=int)], axis=1)
    m = fit_lpm(sS, "lfp", [c for c in LFPX if not c.startswith("reg_")] + [c for c in sS.columns if c.startswith("st_")], cluster="GESTFIPS")
    rl.append({"Sex": nm, "Check": "LPM, state FE, state-clustered", **{v: m.params[v] for v in KEYV}})
    log("LFP robustness", nm)
save(pd.DataFrame(rl), "robustness_lfp")

# %% [9] Hypotheses, results.json, Excel workbook
aw = AME_LFP[AME_LFP.Model == "probit"].set_index(["Sex", "Variable"])
H = [("H1", "Women participate less than comparable men", "Pooled probit AME of female", R["ame_female_pooled"], R["ame_female_pooled_p"], R["ame_female_pooled"] < 0),
     ("H2a", "Young children lower mothers' participation", "AME of children under 6, women", aw.loc[("Women", "kids_u6"), "AME"], aw.loc[("Women", "kids_u6"), "p"], aw.loc[("Women", "kids_u6"), "AME"] < 0),
     ("H2b", "Young children do not lower fathers' participation", "AME of children under 6, men", aw.loc[("Men", "kids_u6"), "AME"], aw.loc[("Men", "kids_u6"), "p"], aw.loc[("Men", "kids_u6"), "AME"] >= 0 or aw.loc[("Men", "kids_u6"), "p"] > 0.05),
     ("H3", "A bachelor's degree raises participation for both sexes", "AME of bachelor's (women; men in text)", aw.loc[("Women", "ba"), "AME"], aw.loc[("Women", "ba"), "p"], (aw.loc[("Women", "ba"), "AME"] > 0) and (aw.loc[("Men", "ba"), "AME"] > 0)),
     ("H4", "Schooling has a positive return in wages", "Mincer return per year (M2)", R["ret_school_m2"], float(wage_models["M2 + female, demographics"].pvalues["yrs_school"]), R["ret_school_m2"] > 0),
     ("H5", "The experience-earnings profile is concave", "pexp^2/100 coefficient (M2)", R["pexp2_m2"], float(wage_models["M2 + female, demographics"].pvalues["pexp2"]), R["pexp2_m2"] < 0),
     ("H6", "A gender wage gap remains after controls", "Unexplained OB component (S3)", R["ob_unexpl_s3"], float(ob3.loc["unexplained", "p"]), R["ob_unexpl_s3"] > 0),
     ("H7", "The unexplained gap is larger at the top (glass ceiling)", "RIF unexplained, q90 minus q10", R["rif_unexpl_q90"] - R["rif_unexpl_q10"],
      float(2 * norm.sf(abs((R["rif_unexpl_q90"] - R["rif_unexpl_q10"]) / np.hypot(R["rif_unexpl_q90_se"], R["rif_unexpl_q10_se"])))), R["rif_unexpl_q90"] > R["rif_unexpl_q10"]),
     ("H8", "Selection into work matters for women's wage equation", "Inverse Mills ratio, women", R["heck_imr_women"], R["heck_imr_p_women"], R["heck_imr_p_women"] < 0.05)]
HYP = pd.DataFrame(H, columns=["Hypothesis", "Statement", "Test statistic", "Estimate", "p", "Direction as expected"])
HYP["Supported at 5%"] = HYP["Direction as expected"] & (HYP.p < 0.05)
HYP.loc[HYP.Hypothesis == "H2b", "Supported at 5%"] = HYP.loc[HYP.Hypothesis == "H2b", "Direction as expected"]
save(HYP, "hypothesis_tests"); print(HYP.to_string())
R["hypotheses_supported"] = HYP[HYP["Supported at 5%"]].Hypothesis.tolist()
R["runtime_minutes"] = (time.time() - T0) / 60
json.dump({k: (bool(v) if isinstance(v, np.bool_) else float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in R.items()}, open(f"{RES}/results.json", "w"), indent=1)
with pd.ExcelWriter(f"{RES}/CPS_Labour_Market_Results.xlsx") as xw:
    for p in sorted(glob.glob(f"{TAB}/*.csv")):
        pd.read_csv(p).to_excel(xw, sheet_name=os.path.basename(p)[:-4][:31], index=False)
log("DONE", json.dumps({k: R[k] for k in ["n_lfp", "n_wage", "ob_gap", "ob_unexpl_s3", "ret_school_m2", "hypotheses_supported"]}, default=str))

# %% [10] Keep a copy of the executed notebook (papermill saves it after every cell; Kaggle does not export it)
import shutil
for nbp in ["/kaggle/working/__notebook__.ipynb", "__notebook__.ipynb"]:
    if os.path.exists(nbp):
        shutil.copy(nbp, f"{RES}/executed_notebook.ipynb"); log("saved executed notebook from", nbp); break
