"""Redraw the paper's figures at IEEE single-column size (3.4 in wide) from results/tables and results.json.
python report/paper_figures.py  ->  results/figures_paper/*.png
Same numbers as the notebook figures; only size, fonts and panel arrangement differ (two-panel figures are stacked)."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAB = os.path.join(ROOT, "results", "tables")
OUT = os.path.join(ROOT, "results", "figures_paper")
os.makedirs(OUT, exist_ok=True)
R = json.load(open(os.path.join(ROOT, "results", "results.json")))
T = lambda n: pd.read_csv(os.path.join(TAB, n + ".csv"))

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
C1, C2, C3 = "#257de0", "#f47230", "#00b894"
MEN, WOMEN = C1, C2
W = 3.4
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5,
                     "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.spines.top": False,
                     "axes.spines.right": False, "lines.linewidth": 1.3, "lines.markersize": 3.5, "legend.frameon": False,
                     "axes.titleweight": "bold", "savefig.dpi": 400, "axes.axisbelow": True, "xtick.major.size": 2, "ytick.major.size": 2})
YEARS = sorted(T("lfp_by_year_sex").YEAR.unique())


def save(fig, name):
    fig.tight_layout(pad=0.3, h_pad=0.8)
    fig.savefig(os.path.join(OUT, name + ".png"), bbox_inches="tight", facecolor="white", pad_inches=0.02)
    plt.close(fig)
    print("saved", name)


# 1 participation by age and sex
a = T("lfp_by_age_sex")
fig, ax = plt.subplots(figsize=(W, 1.9))
for f, col, lab in [(0, MEN, "Men"), (1, WOMEN, "Women")]:
    s = a[a.female == f]
    ax.plot(s.age5 + 2, 100 * s.rate, "-o", color=col, label=lab)
ax.set_xlabel("Age group (midpoint)"); ax.set_ylabel("Participation (%)"); ax.legend(loc="lower left")
save(fig, "p01_lfp_age")

# 2 participation and unemployment by year (stacked)
y1, y2 = T("lfp_by_year_sex"), T("unemp_by_year_sex")
fig, axs = plt.subplots(2, 1, figsize=(W, 3.2), sharex=True)
for f, col, lab in [(0, MEN, "Men"), (1, WOMEN, "Women")]:
    axs[0].plot(y1[y1.female == f].YEAR, 100 * y1[y1.female == f].rate, "-o", color=col, label=lab)
    axs[1].plot(y2[y2.female == f].YEAR, 100 * y2[y2.female == f].rate, "-o", color=col, label=lab)
axs[0].set_ylabel("Participation (%)"); axs[1].set_ylabel("Unemployment (%)"); axs[0].legend(loc="center right", ncol=2)
axs[0].set_title("(a) Labour-force participation", loc="left"); axs[1].set_title("(b) Unemployment rate", loc="left")
axs[1].set_xticks(YEARS); axs[1].set_xlabel("ASEC survey year (March)")
save(fig, "p02_lfp_unemp_year")

# 3 participation by young children, marital status and sex (stacked)
k = T("lfp_by_kids_marital_sex")
fig, axs = plt.subplots(2, 1, figsize=(W, 3.1), sharex=True)
MAR = ["Married", "Previously married", "Never married"]
for ax, f, ttl in [(axs[0], 0, "(a) Men"), (axs[1], 1, "(b) Women")]:
    for i, (m, col) in enumerate(zip(MAR, [C1, C2, C3])):
        s = k[(k.female == f) & (k.mar3 == m)].set_index("ku6").reindex(["0", "1", "2+"])
        ax.bar(np.arange(3) + (i - 1) * 0.27, 100 * s.rate, width=0.25, color=col, label=m)
    ax.set_ylim(0, 100); ax.set_ylabel("Participation (%)"); ax.set_title(ttl, loc="left")
axs[1].set_xticks(range(3)); axs[1].set_xticklabels(["0", "1", "2+"]); axs[1].set_xlabel("Own children under 6")
axs[0].legend(loc="lower center", ncol=3, bbox_to_anchor=(0.5, 1.12))
save(fig, "p03_lfp_children")

# 4 probit AMEs by sex
LAB = {"lt_hs": "Less than high school", "some_col": "Some college", "assoc": "Associate degree", "ba": "Bachelor's degree",
       "adv": "Advanced degree", "married": "Married", "prev_married": "Previously married", "kids_u6": "Children under 6 (each)",
       "kids_6_17": "Children 6-17 (each)", "nh_black": "Black", "hisp": "Hispanic", "nh_asian": "Asian", "foreign_born": "Foreign born",
       "disabled": "Disability", "metro": "Metro area"}
am = T("lfp_ame_all_models"); am = am[am.Model == "probit"]
SHOW = list(LAB)
fig, ax = plt.subplots(figsize=(W, 3.3)); ys = np.arange(len(SHOW))[::-1]
for nm, col, off in [("Men", MEN, 0.17), ("Women", WOMEN, -0.17)]:
    t = am[am.Sex == nm].set_index("Variable").loc[SHOW]
    ax.errorbar(100 * t.AME, ys + off, xerr=[100 * (t.AME - t["CI low"]), 100 * (t["CI high"] - t.AME)], fmt="o", color=col, ms=3,
                elinewidth=0.9, capsize=0, label=nm)
ax.axvline(0, color=INK2, lw=0.6); ax.set_yticks(ys); ax.set_yticklabels([LAB[v] for v in SHOW])
ax.set_xlabel("AME on participation (percentage points)"); ax.legend(loc="upper left")
save(fig, "p04_lfp_ame")

# 5 child-under-6 effect by year
u6 = T("child_u6_effect_by_year")
fig, ax = plt.subplots(figsize=(W, 1.9))
for nm, col, off in [("Men", MEN, -0.08), ("Women", WOMEN, 0.08)]:
    s = u6[u6.Sex == nm]
    ax.errorbar(s.Year + off, 100 * s.Effect, yerr=196 * s.SE, fmt="-o", color=col, label=nm, elinewidth=0.9, capsize=0)
ax.axhline(0, color=INK2, lw=0.6); ax.set_xticks(YEARS); ax.set_xlabel("ASEC survey year"); ax.set_ylabel("Effect of a child < 6 (pp)")
ax.legend(loc="center right")
save(fig, "p05_child_year")

# 6 returns to schooling and gender gaps by income year (stacked)
ry = T("returns_and_gap_by_year")
fig, axs = plt.subplots(2, 1, figsize=(W, 3.2), sharex=True)
for g, col in [("Men", MEN), ("Women", WOMEN)]:
    s = ry[ry.Group == g]
    axs[0].errorbar(s["Income year"], 100 * s.Return, yerr=196 * s.SE, fmt="-o", color=col, label=g, elinewidth=0.9)
for g, col in [("Raw gap", C1), ("Adjusted gap (M3)", C2)]:
    s = ry[ry.Group == g]
    axs[1].plot(s["Income year"], 100 * s.Return, "-o", color=col, label=g)
axs[0].set_ylabel("Return per year (%)"); axs[0].legend(loc="upper center", ncol=2)
lo, hi = axs[0].get_ylim(); axs[0].set_ylim(lo, hi + 0.6); axs[0].set_title("(a) Return to schooling", loc="left")
axs[1].set_ylabel("Log points x100"); axs[1].legend(loc="lower left", ncol=2); axs[1].set_title("(b) Gender gap in log hourly wage", loc="left")
axs[1].set_xticks(sorted(ry["Income year"].unique())); axs[1].set_xlabel("Income year")
save(fig, "p06_returns_gap")

# 7 Oaxaca-Blinder: components by specification and detailed explained part (stacked)
ob, od = T("oaxaca_summary"), T("oaxaca_detailed")
specs = list(ob.Specification.unique()); xs = np.arange(len(specs))
ex = [ob[(ob.Specification == s) & (ob.Component == "explained")].Estimate.iloc[0] for s in specs]
ux = [ob[(ob.Specification == s) & (ob.Component == "unexplained")].Estimate.iloc[0] for s in specs]
fig, axs = plt.subplots(2, 1, figsize=(W, 3.9), gridspec_kw={"height_ratios": [1, 1.25]})
axs[0].bar(xs - 0.2, 100 * np.array(ex), 0.38, color=C1, label="Explained"); axs[0].bar(xs + 0.2, 100 * np.array(ux), 0.38, color=C2, label="Unexplained")
axs[0].axhline(100 * R["ob_gap"], color=INK2, ls="--", lw=0.8)
axs[0].text(len(specs) - 0.45, 100 * R["ob_gap"] + 0.6, f"total gap {100 * R['ob_gap']:.1f}", ha="right", va="bottom", fontsize=6.5, color=INK)
axs[0].set_xticks(xs); axs[0].set_xticklabels(["S1", "S2", "S3"])
axs[0].set_ylabel("Log points x100"); axs[0].legend(loc="upper right", ncol=2); axs[0].set_xlim(-0.6, len(specs) - 0.4)
axs[0].set_ylim(top=100 * max(max(ux), R["ob_gap"]) + 8); axs[0].set_title("(a) Explained and unexplained gap", loc="left")
d3 = od[od.Specification == specs[-1]].sort_values("Explained contribution")
axs[1].barh(range(len(d3)), 100 * d3["Explained contribution"], xerr=196 * d3["Bootstrap SE"], error_kw={"ecolor": INK2, "elinewidth": 0.8},
            color=[C1 if v > 0 else C3 for v in d3["Explained contribution"]], height=0.6)
axs[1].set_yticks(range(len(d3))); axs[1].set_yticklabels(d3.Group); axs[1].axvline(0, color=INK2, lw=0.6)
axs[1].set_xlabel("Contribution to the gap (log points x100)"); axs[1].set_title("(b) Detailed explained part, S3", loc="left")
save(fig, "p07_oaxaca")

# 8 distribution: RIF decomposition and conditional quantile regressions (stacked)
rif, qr = T("rif_oaxaca_quantiles"), T("quantile_regression_female")
fig, axs = plt.subplots(2, 1, figsize=(W, 3.4))
for c, col in [("Gap", C1), ("Explained", C3), ("Unexplained", C2)]:
    axs[0].errorbar(rif.Quantile, 100 * rif[c], yerr=196 * rif[c + " SE"], fmt="-o", color=col, label=c, elinewidth=0.9)
axs[0].set_xticks(rif.Quantile); axs[0].set_ylabel("Log points x100"); axs[0].legend(loc="upper left", ncol=3)
lo, hi = axs[0].get_ylim(); axs[0].set_ylim(lo, hi + 6)
axs[0].set_title("(a) RIF decomposition by quantile", loc="left")
axs[1].fill_between(qr.Quantile, 100 * (qr.Female - 1.96 * qr.SE), 100 * (qr.Female + 1.96 * qr.SE), color=C2, alpha=0.2, lw=0)
axs[1].plot(qr.Quantile, 100 * qr.Female, "-o", color=C2, label="Quantile regression")
axs[1].axhline(100 * R["qr_female_ols"], color=C1, ls="--", lw=1, label="OLS")
axs[1].set_xlabel("Quantile of log hourly wage"); axs[1].set_ylabel("Female coef. x100"); axs[1].legend(loc="lower left")
axs[1].set_title("(b) Conditional female coefficient", loc="left")
save(fig, "p08_distribution")

# 9 robustness of the adjusted gap
rob = T("robustness_gender_gap")
fig, ax = plt.subplots(figsize=(W, 2.6)); ys = np.arange(len(rob))[::-1]
ax.errorbar(100 * rob["Female coef"], ys, xerr=196 * rob.SE, fmt="o", color=C2, ms=3, elinewidth=0.9)
ax.axvline(100 * rob["Female coef"].iloc[0], color=INK2, ls="--", lw=0.6); ax.axvline(0, color=INK2, lw=0.5)
ax.set_yticks(ys); ax.set_yticklabels([c.replace("Baseline (M3, weighted, state-clustered)", "Baseline (M3)").replace(
    "Log annual earnings, hours and weeks controls", "Log annual earnings").replace("Drop imputed earnings/hours", "Drop imputed records")
    for c in rob.Check])
ax.set_xlabel("Female coef. x100 (95% CI)")
save(fig, "p09_robustness")

# 10 Oaxaca-Blinder decomposition by income year (used in the thesis report as Fig. 5.6)
oby = T("oaxaca_by_year")
fig, ax = plt.subplots(figsize=(W, 2.0))
for cc, col in [("Gap", C1), ("Explained", C3), ("Unexplained", C2)]:
    ax.plot(oby["Income year"], 100 * oby[cc], "-o", color=col, label=cc)
ax.set_xticks(oby["Income year"]); ax.set_xlabel("Income year"); ax.set_ylabel("Log points x100")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
save(fig, "p10_oaxaca_year")
