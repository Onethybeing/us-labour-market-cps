"""QA for both PDFs: cross-references, overflow, figure resolution, blank space, artefacts and key numbers vs results.json.
python report/qa_check.py"""
import json
import os
import re

import fitz

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(os.path.dirname(HERE), "results", "results.json")))
KEY = {"LFP sample N": f"{R['n_lfp']:,}", "wage sample N": f"{R['n_wage']:,}", "female AME (pp)": f"{-100 * R['ame_female_pooled']:.1f}",
       "kids<6 AME women": f"{-100 * R['ame_kids_u6_women']:.1f}", "return to schooling": f"{100 * R['ret_school_m2']:.1f}%",
       "raw gap": f"{100 * R['ob_gap']:.1f}", "unexplained S3": f"{100 * R['ob_unexpl_s3']:.1f}",
       "unexplained share": f"{100 * R['ob_unexpl_share_s3']:.0f}%", "RIF unexpl q10": f"{100 * R['rif_unexpl_q10']:.1f}",
       "RIF unexpl q90": f"{100 * R['rif_unexpl_q90']:.1f}", "BA AME women": f"{100 * R['ame_ba_women']:.1f}",
       "Heckman rho women": f"{R['heck_rho_women']:.2f}"}
fails = 0


def check(name, paper):
    global fails
    d = fitz.open(os.path.join(HERE, name))
    text = "\n".join(p.get_text() for p in d)
    flat = re.sub(r"\s+", " ", text)  # references may break across lines
    print(f"\n=== {name}: {len(d)} pages")
    if paper:
        caps_t = set(re.findall(r"^TABLE ([IVXL]+)$", text, re.M))
        refs_t = set(re.findall(r"Tables? ([IVXL]+)\b", flat))
        caps_f = set(re.findall(r"^Fig\. (\d+)\. ", text, re.M))
        refs_f = set(re.findall(r"Fig\. (\d+)(?!\d*\. [A-Z(])", flat))
        eqs = re.findall(r"^\((\d+)\)$", text, re.M)
    else:
        caps_t = set(re.findall(r"^Table ([A-Z0-9]+\.\d+)\.", text, re.M))
        refs_t = set(re.findall(r"Tables? ([A-Z0-9]+\.\d+)", flat))
        caps_f = set(re.findall(r"^Figure ([A-Z0-9]+\.\d+)\.", text, re.M))
        refs_f = set(re.findall(r"Figures? ([A-Z0-9]+\.\d+)", flat))
        eqs = re.findall(r"^\(([1-9]\.[1-9])\)$", text, re.M)
    miss_t, miss_f = sorted(refs_t - caps_t), sorted(refs_f - caps_f)
    unref_t, unref_f = sorted(caps_t - refs_t), sorted(caps_f - refs_f)
    print(f"tables {len(caps_t)}, figures {len(caps_f)}, numbered equations {len(eqs)}")
    print("references to missing tables/figures:", miss_t, miss_f, "| never referenced:", unref_t, unref_f)
    fails += len(miss_t) + len(miss_f) + len(unref_t) + len(unref_f)
    W, H = d[0].rect.width, d[0].rect.height
    over, lowres = [], []
    for i, p in enumerate(d):
        for b in p.get_text("blocks"):
            if b[2] > W - 28 or b[0] < 28 or b[3] > H - 20:
                over.append((i + 1, [round(x) for x in b[:4]]))
        for im in p.get_image_info(xrefs=True):
            x0, y0, x1, y1 = im["bbox"]
            if x1 > W - 28 or x0 < 28:
                over.append((i + 1, "image"))
            if im["width"] and (x1 - x0) > 40 and im["width"] / ((x1 - x0) / 72) < 150:
                lowres.append((i + 1, round(im["width"] / ((x1 - x0) / 72))))
    print("content outside margins:", over[:5] or "none")
    print("images below 150 dpi:", lowres or "none")
    fails += len(over) + len(lowres)
    bad = {pat: len(re.findall(pat, text)) for pat in [r"\bnan\b", r"\bNaN\b", r"\binf\b", r"\bNone\b", r"[{}]", r"\?\?", "TODO"]}
    bad = {k: v for k, v in bad.items() if v}
    print("artefacts:", bad or "none")
    fails += sum(bad.values())
    miss = [k for k, v in KEY.items() if v not in text]
    print("key numbers present:", len(KEY) - len(miss), "/", len(KEY), "missing:", miss)
    fails += len(miss)
    print("non-embedded fonts:", [f[3] for p in d for f in p.get_fonts() if not f[1] and f[3] != "Helvetica"] or "none")
    fill = []
    for i, p in enumerate(d):
        bl = [b for b in p.get_text("blocks") if H - 45 > b[3] and b[1] > 45]
        low = max([b[3] for b in bl] + [im["bbox"][3] for im in p.get_image_info()] + [0])
        fill.append(round(100 * low / H))
    print("lowest content per page (% of page height):", fill)


check("CPS_Labour_Market_Report.pdf", paper=False)
check("CPS_Labour_Market_Paper.pdf", paper=True)
print("\nQA FAILURES:", fails)


# ------------------------------------------------------------------ numeric consistency of the formulas (result tables)
import pandas as pd
TAB = os.path.join(os.path.dirname(HERE), "results", "tables")
t = lambda n: pd.read_csv(os.path.join(TAB, n + ".csv"))
problems = []
ob = t("oaxaca_summary")
for sp, g in ob.groupby("Specification"):             # eq. OB: gap = explained + unexplained
    e = g.set_index("Component").Estimate
    if abs(e["gap"] - e["explained"] - e["unexplained"]) > 1e-9:
        problems.append(f"OB identity fails for {sp}")
od = t("oaxaca_detailed")
for sp, g in od.groupby("Specification"):             # detailed explained parts sum to the explained part
    tot = ob[(ob.Specification == sp) & (ob.Component == "explained")].Estimate.iloc[0]
    if abs(g["Explained contribution"].sum() - tot) > 1e-9:
        problems.append(f"detailed OB does not sum for {sp}")
ref = t("oaxaca_reference_sensitivity")
if not all(abs(ref.Gap - ref.Explained - ref.Unexplained) < 1e-9):
    problems.append("reference-sensitivity identity")
rif = t("rif_oaxaca_quantiles")                          # eq. RIF decomposition: gap = explained + unexplained
if not all(abs(rif.Gap - rif.Explained - rif.Unexplained) < 1e-9):
    problems.append("RIF identity")
oby = t("oaxaca_by_year")
if not all(abs(oby.Gap - oby.Explained - oby.Unexplained) < 1e-9):
    problems.append("OB-by-year identity")
am = t("lfp_ame_all_models")                             # eq. AME: CI = AME +/- 1.96 SE, z = AME/SE
d_ = am[am.Model != "lpm"]
if not (all(abs(d_["CI low"] - (d_.AME - 1.96 * d_.SE)) < 1e-9) and all(abs(d_.z - d_.AME / d_.SE) < 1e-6)):
    problems.append("AME CI / z inconsistent")
hy = t("hypothesis_tests")                               # hypothesis flags agree with estimate signs and p-values
for r in hy.itertuples():
    if r.Hypothesis != "H2b" and bool(r[7]) != (bool(r[6]) and r.p < 0.05):
        problems.append(f"hypothesis flag {r.Hypothesis}")
R_ = R
if abs(R_["raw_gap_log"] - R_["ob_gap"]) > 1e-9:       # raw gap in descriptives equals OB total gap
    problems.append("raw gap differs from OB gap")
if abs(R_["exp_peak_m2"] - (-R_["pexp_m2"] / (2 * R_["pexp2_m2"] / 100))) > 1e-9:   # Mincer: peak = -b2 / (2 b3)
    problems.append("experience peak")
he = t("heckman_two_step")
print("\n=== formula / number consistency checks:", "all passed" if not problems else problems)
print("checked: OB identity (3 specs, by year, 5 references), detailed-OB sums, RIF identity (5 quantiles), AME CIs and z,",
      "hypothesis flags, raw gap = OB gap, Mincer experience peak")
