"""Build the research-paper variant (IEEE two-column style) from results/.
python report/build_paper.py      ->  report/CPS_Labour_Market_Paper.pdf
Figures come from results/figures_paper (report/paper_figures.py); every number is read from results/."""
from __future__ import annotations

import json
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (BaseDocTemplate, CondPageBreak, Frame, Image, NextPageTemplate, PageTemplate, Paragraph, Spacer,
                                Table, TableStyle)
from reportlab.platypus.flowables import _listWrapOn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import layout  # noqa: E402  (registers Times New Roman; provides the float-aware flowable classes)
from layout import BodyPara, EqTable, FloatBlock, Heading  # noqa: E402
from refs import REFS, Citer  # noqa: E402

REPO = os.path.dirname(HERE)
RES = os.path.join(REPO, "results")
TAB, FIGP = os.path.join(RES, "tables"), os.path.join(RES, "figures_paper")
OUT = os.path.join(HERE, "CPS_Labour_Market_Paper.pdf")
EQDIR = os.path.join(HERE, "build_eq", "paper")
os.makedirs(EQDIR, exist_ok=True)
REPO_URL = "https://github.com/Onethybeing/us-labour-market-cps"
R = json.load(open(os.path.join(RES, "results.json")))
T = {f[:-4]: pd.read_csv(os.path.join(TAB, f)) for f in os.listdir(TAB) if f.endswith(".csv")}
assert not R["quick"]

# ------------------------------------------------------------------------------------------------ page geometry (IEEE-like, A4)
PAGE_W, PAGE_H = A4
ML, MR, MT, MB, GAP = 1.65 * cm, 1.65 * cm, 1.9 * cm, 2.0 * cm, 0.55 * cm
BODY_W = PAGE_W - ML - MR
COL_W = (BODY_W - GAP) / 2
COL_H = PAGE_H - MT - MB
INK = colors.HexColor("#111111")

S = {
    "title": ParagraphStyle("title", fontName="TNR", fontSize=21, leading=25, alignment=TA_CENTER, spaceAfter=10),
    "author": ParagraphStyle("author", fontName="TNR", fontSize=10.5, leading=12.5, alignment=TA_CENTER),
    "affil": ParagraphStyle("affil", fontName="TNR-I", fontSize=8.5, leading=10, alignment=TA_CENTER),
    "abs": ParagraphStyle("abs", fontName="TNR-B", fontSize=9, leading=10.6, alignment=TA_JUSTIFY, spaceAfter=4),
    "body": ParagraphStyle("body", fontName="TNR", fontSize=10, leading=11.6, alignment=TA_JUSTIFY, firstLineIndent=10, spaceAfter=0),
    "h1": ParagraphStyle("h1", fontName="TNR", fontSize=10, leading=12, alignment=TA_CENTER, spaceBefore=8, spaceAfter=4),
    "h2": ParagraphStyle("h2", fontName="TNR-I", fontSize=10, leading=12, alignment=TA_LEFT, spaceBefore=5, spaceAfter=2),
    "bullet": ParagraphStyle("bullet", fontName="TNR", fontSize=10, leading=11.6, alignment=TA_JUSTIFY, leftIndent=12, bulletIndent=2,
                             spaceAfter=1, bulletFontName="TNR"),
    "figcap": ParagraphStyle("figcap", fontName="TNR", fontSize=8, leading=9.4, alignment=TA_JUSTIFY, spaceBefore=2, spaceAfter=6),
    "tabno": ParagraphStyle("tabno", fontName="TNR", fontSize=8, leading=9.4, alignment=TA_CENTER),
    "tabcap": ParagraphStyle("tabcap", fontName="TNR", fontSize=8, leading=9.4, alignment=TA_CENTER, spaceAfter=3),
    "cell": ParagraphStyle("cell", fontName="TNR", fontSize=7.4, leading=8.6, alignment=TA_LEFT),
    "cellc": ParagraphStyle("cellc", fontName="TNR", fontSize=7.4, leading=8.6, alignment=TA_CENTER),
    "cellh": ParagraphStyle("cellh", fontName="TNR-B", fontSize=7.4, leading=8.6, alignment=TA_CENTER),
    "note": ParagraphStyle("note", fontName="TNR", fontSize=7, leading=8.2, alignment=TA_JUSTIFY, spaceBefore=1, spaceAfter=6),
    "ref": ParagraphStyle("ref", fontName="TNR", fontSize=8, leading=9.3, alignment=TA_LEFT, leftIndent=16, firstLineIndent=-16, spaceAfter=1.5),
}


def smallcaps(text, size=10, small=8):
    """Emulate small capitals: first letter of each word full size, rest upper-case at a smaller size."""
    out, buf = [], ""
    for ch in text:                      # capitals stay full size, lower-case letters become small capitals
        if ch.islower():
            buf += ch.upper()
        else:
            if buf:
                out.append(f"<font size='{small}'>{buf}</font>"); buf = ""
            out.append(ch)
    if buf:
        out.append(f"<font size='{small}'>{buf}</font>")
    return "".join(out)


def roman(n):
    vals = [(10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")]
    s = ""
    for v, r in vals:
        while n >= v:
            s += r; n -= v
    return s


# ------------------------------------------------------------------------------------------------ helpers (numbers from results/)
def n0(x): return f"{int(round(x)):,}"
def pp(x, d=1): return f"{100 * x:+.1f} pp".replace("-", "−")
def lp(x, d=1): return f"{100 * x:.{d}f}".replace("-", "−")
def pc(x, d=1): return f"{100 * x:.{d}f}%"
def sgn(x, d=3): return f"{x:.{d}f}".replace("-", "−")
def fp(p): return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
def stars(p): return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else ""
def ame(sex, var, model="probit"):
    t = T["lfp_ame_all_models"]; return t[(t.Sex == sex) & (t.Model == model) & (t.Variable == var)].iloc[0]
def wrow(model, var):
    t = T["wage_models"]; r = t[(t.Model == model) & (t.Variable == var)]; return None if r.empty else r.iloc[0]
def fit(sex, model, col):
    t = T["lfp_model_fit"]; return t[(t.Sex == sex) & (t.Model == model)][col].iloc[0]
def ob(spec, comp, col="Estimate"):
    t = T["oaxaca_summary"]; return t[(t.Specification == spec) & (t.Component == comp)][col].iloc[0]
def obd(spec, group, col="Explained contribution"):
    t = T["oaxaca_detailed"]; return t[(t.Specification == spec) & (t.Group == group)][col].iloc[0]
def heck(sex, var, col="Heckman"):
    t = T["heckman_two_step"]; return t[(t.Sex == sex) & (t.Variable == var)][col].iloc[0]
def desc(table, var, col):
    t = T[table]; return t[t.Variable == var][col].iloc[0]

S1, S2, S3 = "S1 Human capital", "S2 + demographics", "S3 + hours, occupation, industry"
HYP = T["hypothesis_tests"].set_index("Hypothesis")
LY, UY = T["lfp_by_year_sex"], T["unemp_by_year_sex"]
ly = lambda f, y: LY[(LY.female == f) & (LY.YEAR == y)].rate.iloc[0]
YEARS = sorted(LY.YEAR.unique()); Y0, Y1 = YEARS[0], YEARS[-1]
u6 = T["child_u6_effect_by_year"]; u6w = u6[u6.Sex == "Women"].set_index("Year"); u6m = u6[u6.Sex == "Men"].set_index("Year")
RY = T["returns_and_gap_by_year"]; RIF = T["rif_oaxaca_quantiles"]; ROB = T["robustness_gender_gap"].set_index("Check")
OBY = T["oaxaca_by_year"]; alt = T["oaxaca_reference_sensitivity"]
peak_u = UY.loc[UY.rate.idxmax()]
nsup = len(R["hypotheses_supported"])

# ------------------------------------------------------------------------------------------------ plan (resolved after numbering)
c = Citer()
PLAN = []
NUM = {}
counters = {"F": 0, "T": 0, "E": 0, "S": 0}


def h1(title, key):
    counters["S"] += 1; NUM["S:" + key] = roman(counters["S"])
    PLAN.append(("h1", f"{roman(counters['S'])}. {smallcaps(title)}"))
    h1.sub = 0


def h2(title):
    h1.sub += 1
    PLAN.append(("h2", f"{chr(64 + h1.sub)}. {title}"))


def p(text):
    PLAN.append(("p", text))


def bullets(items):
    for it in items:
        PLAN.append(("b", it))


def eq(latex, key):
    counters["E"] += 1; NUM["E:" + key] = f"({counters['E']})"
    PLAN.append(("eq", latex, counters["E"]))


def figure(name, caption, key):
    counters["F"] += 1; NUM["F:" + key] = f"Fig. {counters['F']}"
    PLAN.append(("fig", os.path.join(FIGP, name + ".png"), caption, counters["F"]))


def table(rows, caption, key, widths, align=None, note=None, font=7.4, header_rows=1):
    counters["T"] += 1; NUM["T:" + key] = f"Table {roman(counters['T'])}"
    PLAN.append(("tab", rows, caption, roman(counters["T"]), widths, align, note, font, header_rows))


def resolve(text):
    def sub(m):
        k = m.group(1)
        if k not in NUM:
            raise KeyError(f"unresolved reference {k}")
        return NUM[k]
    return re.sub(r"\{([FTESA]:[a-z0-9_]+)\}", sub, text)


# ================================================================================================ content
TITLE = "Labour-Force Participation, Returns to Schooling and the Gender Wage Gap in the United States: Evidence from the CPS, 2019-2026"
AUTHORS = ["Atharv Lodhi", "Sourav Choudhary", "Piyush Bisht"]
AFFIL = "Department of Humanities and Social Sciences, Indian Institute of Technology Kharagpur, India"

ABSTRACT = (
    f"Using eight waves of the U.S. Current Population Survey Annual Social and Economic Supplement (CPS ASEC, {Y0}-{Y1}), we "
    "study who participates in the labour force, what schooling pays, and how much of the gender wage gap is explained by "
    f"observable characteristics. The samples contain {n0(R['n_lfp'])} civilians aged 25-64 and {n0(R['n_wage'])} wage and "
    "salary workers. Survey-weighted probit models with average marginal effects show that women are "
    f"{lp(-R['ame_female_pooled'])} percentage points less likely to participate than comparable men; each child under six "
    f"lowers mothers' participation by {lp(-R['ame_kids_u6_women'])} points but raises fathers' by {lp(R['ame_kids_u6_men'])}. "
    f"A year of schooling raises hourly wages by {pc(R['ret_school_m2'])}. Women earn {lp(R['ob_gap'])} log points less per hour; "
    f"an Oaxaca-Blinder decomposition with hours, occupation and industry leaves {lp(R['ob_unexpl_s3'])} log points "
    f"({pc(R['ob_unexpl_share_s3'], 0)}) unexplained, because women's education advantage offsets job sorting. "
    f"Recentred-influence-function decompositions show the unexplained gap rising from {lp(R['rif_unexpl_q10'])} log points at "
    f"the 10th percentile to {lp(R['rif_unexpl_q90'])} at the 90th, a glass-ceiling pattern. The findings are robust to "
    "weights, imputed earnings, samples and specifications.")
INDEX = ("labour-force participation, probit, marginal effects, Mincer equation, Heckman selection, Oaxaca-Blinder "
         "decomposition, RIF regression, gender wage gap, Current Population Survey")

# I. Introduction
h1("Introduction", "intro")
p("Two numbers summarise much of what economists want to know about a labour market: how many people take part in it and "
  "what they are paid for their skills. In the United States both carry long-standing gender patterns. Women's participation "
  "rose steeply until the late 1990s and then stalled " + c("goldin06", "blaukahn13") + ", and the gender pay gap has narrowed "
  "only slowly since the mid-2000s " + c("blaukahn17", "goldin14") + ". The COVID-19 recession added a new shock: it hit "
  "female-intensive service sectors and closed schools and child care, and was widely expected to push mothers out of work " +
  c("alon", "albanesi", "goldin22") + ".")
p("This paper revisits these questions with secondary microdata from the Current Population Survey (CPS), the survey behind "
  "the official U.S. unemployment rate, pooling the March supplements of " + f"{Y0}-{Y1} " + c("census", "censustech") +
  ". We ask (i) which characteristics determine participation and whether they act differently for men and women; (ii) "
  "whether the participation gap of parents of young children changed around the pandemic; (iii) what the return to "
  "schooling is once selection into work is considered; (iv) how much of the gender wage gap is explained by observables; and "
  "(v) whether the unexplained gap differs across the wage distribution.")
p("The paper makes three contributions at the level of a course project. It builds a reproducible pipeline from the raw "
  "Census files to every estimate, run in Kaggle notebooks with the data stored as notebook output " + c("repo") + "; it "
  "estimates participation, selection-corrected wage and mean and distributional decomposition models on one consistent, "
  "survey-weighted sample; and it reports extensive robustness checks, including the treatment of imputed earnings " +
  c("hirsch") + ". Section {S:lit} reviews the literature, Section {S:data} describes the data, Section {S:method} the methods, Section {S:results} the "
  "results, and Sections {S:disc} and {S:concl} discuss and conclude.")

# II. Literature
h1("Related Literature", "lit")
p("In the neoclassical model a person participates when the market wage exceeds the reservation wage; young children raise "
  "the value of home time, other household income raises the reservation wage, and education raises the market wage " +
  c("killingsworth") + ". Heckman " + c("heckman74", "heckman79") + " showed how participation and wage offers can be "
  "estimated jointly, and Mroz " + c("mroz") + " showed how sensitive labour-supply estimates are to selection assumptions. "
  "Kleven, Landais and Søgaard " + c("kleven") + " document a large and persistent child penalty in women's employment, while "
  "Goldin and Mitchell " + c("goldinmitchell") + " find that the participation dip during child-rearing years has faded for "
  "recent U.S. cohorts.")
p("Mincer's " + c("mincer") + " earnings function, rooted in human-capital theory " + c("becker") + ", remains the workhorse "
  "of wage analysis; Card " + c("card") + " concludes that OLS returns of 7-10% per year are not strongly biased by ability, and "
  "Lemieux " + c("lemieux") + " shows that the equation still fits U.S. data well. Oaxaca " + c("oaxaca") + " and Blinder " +
  c("blinder") + " split mean gaps into explained and unexplained parts; Neumark " + c("neumark") + ", Reimers " + c("reimers") +
  ", Cotton " + c("cotton") + " and Jann " + c("jann") + " address the choice of reference coefficients, and Firpo, Fortin and "
  "Lemieux " + c("ffl09", "flf11") + " extend the decomposition to quantiles with RIF regressions. Blau and Kahn " + c("blaukahn17") +
  " find that by 2010 education no longer explained the U.S. gap, while occupation and industry explained about half; "
  "Albrecht et al. " + c("albrecht") + " found a glass ceiling in Sweden, and Mulligan and Rubinstein " + c("mulligan") +
  " show that changing selection of women into work matters for measured gaps.")

# III. Data
h1("Data", "data")
p("The CPS ASEC adds questions on income, weeks and usual hours worked in the previous year to the March CPS " + c("census") +
  ". We download the person and household public-use files for " + f"{Y0}-{Y1}" + " (income years 2018-2025) directly from "
  "the Census Bureau in a Kaggle notebook, which stores the unchanged files and a processed extract as its versioned output; "
  "nothing is kept on a personal computer. Own children are counted with the parent pointers that link each child to a "
  "parent's line number. Wages are expressed in 2025 dollars with the CPI-U " + c("fred") + "; the 2025 average uses the "
  "eleven months published, because the October 2025 CPI was never released. All estimates use the ASEC supplement weight " +
  c("solon") + ".")
p("The participation sample contains civilians aged 25-64. The wage sample keeps people whose longest job last year was a "
  "private or government wage and salary job with positive wage income, weeks and hours; the hourly wage is annual wage "
  "income divided by weeks times usual hours, trimmed below half the federal minimum and above each year's 99.5th "
  f"percentile. Earnings or hours are imputed by the Census Bureau for {pc(R['imputed_share'], 0)} of the weighted wage sample. "
  "{T:tab_desc} summarises the samples.")
d1, d2 = T["summary_lfp_sample"], T["summary_wage_sample"]
rows = [["", "Men", "Women"],
        ["<b>Participation sample (25-64)</b>", n0(R["n_lfp_men"]), n0(R["n_lfp_women"])]]
for v, lab, pct in [("In labour force (March)", "In labour force", True), ("Unemployed", "Unemployed", True),
                    ("Years of schooling", "Years of schooling", False), ("Bachelor's degree", "Bachelor's degree", True),
                    ("Advanced degree", "Advanced degree", True), ("Married, spouse present", "Married, spouse present", True),
                    ("Own children under 6", "Own children under 6", False), ("Foreign born", "Foreign born", True),
                    ("Has a disability", "Has a disability", True)]:
    f = (lambda x: f"{100 * x:.1f}%") if pct else (lambda x: f"{x:.2f}")
    rows.append([lab, f(desc("summary_lfp_sample", v, "Men mean")), f(desc("summary_lfp_sample", v, "Women mean"))])
rows.append(["<b>Wage sample</b>", n0(R["n_wage_men"]), n0(R["n_wage_women"])])
for v, lab, f in [("Real hourly wage (2025 $)", "Hourly wage (2025 $)", lambda x: f"{x:.2f}"), ("Log real hourly wage", "Log hourly wage", lambda x: f"{x:.3f}"),
                  ("Usual weekly hours", "Usual weekly hours", lambda x: f"{x:.1f}"), ("Part time (<35 h)", "Part time (< 35 h)", lambda x: f"{100 * x:.1f}%"),
                  ("Potential experience (years)", "Potential experience", lambda x: f"{x:.1f}"),
                  ("Earnings or hours imputed", "Earnings or hours imputed", lambda x: f"{100 * x:.1f}%")]:
    rows.append([lab, f(desc("summary_wage_sample", v, "Men mean")), f(desc("summary_wage_sample", v, "Women mean"))])
table(rows, "Sample Size and Weighted Means", "tab_desc", [2.3, 1, 1], note="Weighted with the ASEC supplement weight; first rows of each block give observations.")
p(f"Participation follows the familiar inverted-U over age, with men above women at every age ({{F:fig_age}}). Across survey "
  f"years ({{F:fig_year}}) unemployment peaked in the {int(peak_u.YEAR)} survey at {pc(peak_u.rate)} for "
  f"{'women' if peak_u.female == 1 else 'men'}; women's participation rose from {pc(ly(1, Y0))} in {Y0} to {pc(ly(1, Y1))} in "
  f"{Y1} and men's from {pc(ly(0, Y0))} to {pc(ly(0, Y1))}. Fathers of young children participate more than other men, while "
  "married and never-married mothers participate less the more young children they have ({F:fig_kids}).")
figure("p01_lfp_age", "Labour-force participation by age group and sex (weighted, ASEC 2019-2026 pooled).", "fig_age")
figure("p02_lfp_unemp_year", "Participation (a) and unemployment rate (b) by survey year and sex, ages 25-64.", "fig_year")
figure("p03_lfp_children", "Participation by number of own children under 6 and marital status: (a) men, (b) women.", "fig_kids")

# IV. Methodology
h1("Econometric Methodology", "method")
h2("Participation")
p("Let y<sub>i</sub> = 1 if person i is in the labour force. The probit model specifies")
eq(r"P(y_i=1\mid x_i)=\Phi(x_i'\beta)", "probit")
p("with logit and linear probability models (LPM) as checks. Regressors are age and its square, education, race and "
  "ethnicity, marital status, numbers of own children under 6 and aged 6-17, nativity, disability, metro residence, region and "
  "year. Models are estimated separately by sex with survey weights and household-clustered standard errors " +
  c("wooldridge", "cameron") + ". We report weighted average marginal effects (AMEs) with delta-method standard errors; for a "
  "dummy d the AME is the average discrete change")
eq(r"AME_d=\frac{\sum_i w_i[\Phi(x_i'\beta\mid d=1)-\Phi(x_i'\beta\mid d=0)]}{\sum_i w_i}", "ame")
h2("Wages and selection")
p("The Mincer equation for the log real hourly wage is")
eq(r"\ln w_i=\beta_0+\beta_1 S_i+\beta_2 X_i+\beta_3 X_i^2/100+z_i'\delta+u_i", "mincer")
p("where S is years of schooling and X potential experience. Specifications M1-M4 add demographics, part-time work, "
  "occupation and industry, and state effects; standard errors are clustered by state. Because wages are observed only for "
  "workers, a Heckman " + c("heckman79") + " two-step model adds the inverse Mills ratio from a selection probit:")
eq(r"E[\ln w_i\mid s_i=1]=x_i'\beta+\rho\sigma\,\lambda(z_i'\gamma)", "heck")
p("with children, marital status and other household income as exclusion restrictions (variant B keeps marital status in both "
  "equations), and household-bootstrap standard errors " + c("efron") + ".")
h2("Decompositions")
p("With reference coefficients β*, the mean gender gap decomposes as " + c("oaxaca", "blinder", "jann"))
eq(r"\Delta=(\bar X_m-\bar X_f)'\beta^*+[\bar X_m'(\beta_m-\beta^*)+\bar X_f'(\beta^*-\beta_f)]", "ob")
p("into explained and unexplained parts, with the pooled reference of Neumark " + c("neumark") + " and 200 bootstrap "
  "replications. Specification S1 uses human capital, S2 adds demographics and S3 adds part-time work, occupation and "
  "industry. At quantile τ we decompose the recentred influence function " + c("ffl09"))
eq(r"RIF(\ln w;q_\tau)=q_\tau+\frac{\tau-\mathbf{1}[\ln w\leq q_\tau]}{f(q_\tau)}", "rif")
p("and complement it with conditional quantile regressions " + c("koenker") + ".")

# V. Results
h1("Results", "results")
h2("Participation")
SHOW = [("lt_hs", "Less than high school"), ("some_col", "Some college"), ("assoc", "Associate degree"), ("ba", "Bachelor's degree"),
        ("adv", "Advanced degree"), ("nh_black", "Black"), ("hisp", "Hispanic"), ("nh_asian", "Asian"), ("married", "Married"),
        ("prev_married", "Previously married"), ("kids_u6", "Children under 6 (each)"), ("kids_6_17", "Children 6-17 (each)"),
        ("foreign_born", "Foreign born"), ("disabled", "Disability"), ("metro", "Metro area"), ("age", "Age (years)")]
rows = [["Variable", "Men", "Women"]]
for v, lab in SHOW:
    a, b = ame("Men", v), ame("Women", v)
    rows.append([lab, f"{sgn(a.AME)}{stars(a.p)} ({a.SE:.3f})", f"{sgn(b.AME)}{stars(b.p)} ({b.SE:.3f})"])
rows += [["Observations", n0(fit("Men", "probit", "N")), n0(fit("Women", "probit", "N"))],
         ["McFadden pseudo-R²", f"{fit('Men', 'probit', 'McFadden pseudo R2'):.3f}", f"{fit('Women', 'probit', 'McFadden pseudo R2'):.3f}"],
         ["AUC", f"{fit('Men', 'probit', 'AUC'):.3f}", f"{fit('Women', 'probit', 'AUC'):.3f}"]]
table(rows, "Probit Average Marginal Effects on Participation", "tab_ame", [2.05, 1.25, 1.25],
      note="Weighted; household-clustered delta-method SEs in parentheses; region and year dummies included. *** p<0.01, ** p<0.05, * p<0.1.")
km, kw = ame("Men", "kids_u6"), ame("Women", "kids_u6")
p(f"{{T:tab_ame}} and {{F:fig_ame}} report the probit AMEs. In a pooled model women are {lp(-R['ame_female_pooled'])} points "
  f"less likely to participate than comparable men ({fp(R['ame_female_pooled_p'])}). The gap is concentrated among parents: each "
  f"child under six lowers women's participation by {lp(-kw.AME)} points, whereas men's rises by {lp(km.AME)} points, the "
  "participation counterpart of the child penalty " + c("kleven") + f". Marriage raises men's participation "
  f"({pp(ame('Men', 'married').AME)}) but lowers women's ({pp(ame('Women', 'married').AME)}). A bachelor's degree raises it by "
  f"{lp(R['ame_ba_women'])} points for women and {lp(R['ame_ba_men'])} for men, so education matters about twice as much for "
  f"women; disability is the largest negative factor ({pp(R['ame_disabled_women'])} for women). Logit and LPM estimates are "
  "almost identical, and the models discriminate well (AUC above 0.73).")
figure("p04_lfp_ame", "Probit AMEs on participation for men and women with 95% confidence intervals.", "fig_ame")
h2("Young children across the pandemic")
w19, w21, wl = u6w.loc[Y0, "Effect"], u6w.loc[2021, "Effect"], u6w.loc[Y1, "Effect"]
p(f"{{F:fig_u6}} plots the participation gap of parents with a child under six in each survey year. For mothers it lies between "
  f"{lp(-u6w.Effect.max())} and {lp(-u6w.Effect.min())} points in every year ({lp(-w19)} in {Y0}, {lp(-w21)} in 2021, "
  f"{lp(-wl)} in {Y1}); for fathers it stays between {pp(u6m.Effect.min())} and {pp(u6m.Effect.max())}. "
  + ("The 2021 gap is not larger than before the pandemic, consistent with Goldin's " + c("goldin22") + " finding that the "
     "pandemic's effect on mothers was smaller than feared." if w21 >= w19 else
     "The 2021 gap is larger than before the pandemic, consistent with the child-care shock " + c("alon") + "."))
figure("p05_child_year", "Participation gap of parents with a child under 6 by survey year (LPM, 95% CI).", "fig_u6")
h2("Wages and returns to schooling")
MODS = [("M1 Mincer", "M1"), ("M3 + hours, occupation, industry", "M3"), ("M3 Men", "M3 men"), ("M3 Women", "M3 women")]
rows = [["Variable"] + [m[1] for m in MODS]]
for v, lab in [("yrs_school", "Schooling (years)"), ("pexp", "Experience"), ("pexp2", "Experience²/100"), ("female", "Female"),
               ("part_time", "Part time"), ("married", "Married"), ("kids_u6", "Children under 6")]:
    row = [lab]
    for m, _ in MODS:
        r = wrow(m, v)
        row.append("" if r is None else f"{sgn(r.Coef)}{stars(r.p)}<br/>({r.SE:.3f})")
    rows.append(row)
rows.append(["Occ./ind. FE", "no", "yes", "yes", "yes"])
rows.append(["Observations"] + [n0(wrow(m, "N").Coef) for m, _ in MODS])
rows.append(["R²"] + [f"{wrow(m, 'R2').Coef:.3f}" for m, _ in MODS])
table(rows, "Mincer Wage Equations (Log Real Hourly Wage)", "tab_wage", [1.6, 0.85, 0.85, 0.85, 0.85],
      note="WLS; state-clustered SEs in parentheses; year dummies and, in M3, race, marital, children, nativity, metro and region controls. Full M2 and M4 estimates are in the repository.")
ry_m, ry_w = RY[RY.Group == "Men"], RY[RY.Group == "Women"]
ry_a = RY[RY.Group == "Adjusted gap (M3)"].set_index("Income year").Return
iy0, iy1 = ry_a.index.min(), ry_a.index.max()
p(f"A year of schooling raises the hourly wage by {pc(R['ret_school_m1'])} in M1 and {pc(R['ret_school_m2'])} with demographic "
  f"controls, within the range reported by Card " + c("card") + f", and by {pc(R['ret_school_m3'])} once occupation and industry are "
  f"held fixed ({{T:tab_wage}}). The bachelor's premium is {lp(R['ba_premium'])} log points. Experience profiles are concave and peak "
  f"after about {R['exp_peak_m2']:.0f} years. Conditional on all controls women earn {lp(-R['female_m3'])} log points less than men. "
  f"By income year ({{F:fig_ret}}) the return is stable (men {pc(ry_m.Return.min())}-{pc(ry_m.Return.max())}, women "
  f"{pc(ry_w.Return.min())}-{pc(ry_w.Return.max())}) and the adjusted gap {'narrowed' if ry_a[iy1] < ry_a[iy0] else 'widened'} "
  f"from {lp(ry_a[iy0])} to {lp(ry_a[iy1])} log points between {iy0} and {iy1}.")
figure("p06_returns_gap", "(a) Return to a year of schooling by sex and (b) raw and adjusted gender wage gaps, by income year.", "fig_ret")
h2("Selection into wage work")
rows = [["", "Women OLS", "Women Heckman", "Men OLS", "Men Heckman"]]
for v, lab in [("yrs_school", "Schooling"), ("pexp", "Experience"), ("pexp2", "Experience²/100")]:
    rows.append([lab, f"{sgn(heck('Women', v, 'OLS (selected)'))}", f"{sgn(heck('Women', v))}{stars(heck('Women', v, 'p'))}",
                 f"{sgn(heck('Men', v, 'OLS (selected)'))}", f"{sgn(heck('Men', v))}{stars(heck('Men', v, 'p'))}"])
rows.append(["λ (IMR)", "", f"{sgn(heck('Women', 'imr'))}{stars(heck('Women', 'imr', 'p'))}", "", f"{sgn(heck('Men', 'imr'))}{stars(heck('Men', 'imr', 'p'))}"])
rows.append(["ρ", "", sgn(heck("Women", "rho"), 2), "", sgn(heck("Men", "rho"), 2)])
rows.append(["ρ, variant B", "", sgn(R["heckB_rho_women"], 2), "", sgn(R["heckB_rho_men"], 2)])
rows.append(["Selection rate", "", pc(heck("Women", "selection rate")), "", pc(heck("Men", "selection rate"))])
table(rows, "Heckman Two-Step Estimates and OLS on Workers", "tab_heck", [1.3, 0.8, 0.95, 0.8, 0.95],
      note="Unweighted; year, race, nativity, metro and region controls. Household-bootstrap (100 draws) significance stars. Variant B keeps marital status in both equations.")
p(f"Young children sharply reduce women's probability of wage work, and other household income reduces it for both sexes. For "
  f"women the inverse Mills ratio is positive and significant (ρ = {sgn(R['heck_rho_women'], 2)}; variant B "
  f"{sgn(R['heckB_rho_women'], 2)}), indicating positive selection of women into paid work " + c("mulligan") + "; the "
  f"correction raises women's return to schooling from {pc(R['ols_ret_women'])} to {pc(R['heck_ret_women'])} ({{T:tab_heck}}). "
  f"For men ρ changes sign between specifications ({sgn(R['heck_rho_men'], 2)} and {sgn(R['heckB_rho_men'], 2)}) and the two-step "
  "estimate falls outside [−1, 1], so the men's correction is not robust. Values of ρ near ±1 signal reliance on functional "
  "form; we read these models as a sensitivity check.")
h2("Decomposition of the gender wage gap")
rows = [["Component", "S1", "S2", "S3"]]
for comp, lab in [("gap", "Total gap"), ("explained", "Explained"), ("unexplained", "Unexplained")]:
    rows.append([lab] + [f"{sgn(ob(sp, comp), 4)}{stars(ob(sp, comp, 'p'))}<br/>({ob(sp, comp, 'Bootstrap SE'):.4f})" for sp in (S1, S2, S3)])
rows.append(["Unexplained share"] + [pc(ob(sp, "unexplained", "Share of gap"), 0) for sp in (S1, S2, S3)])
rows.append(["<b>Detailed explained part (S3)</b>", "", "", ""])
for g in ["Education", "Experience", "Part-time work", "Occupation", "Industry", "Family (marriage, children)"]:
    rows.append([g, "", "", sgn(obd(S3, g), 4)])
table(rows, "Oaxaca-Blinder Decomposition of the Gender Gap in Log Hourly Wages", "tab_ob", [1.75, 0.9, 0.9, 0.95],
      note="Pooled (Neumark) reference; bootstrap SEs (200 draws) in parentheses. S1 human capital; S2 adds demographics; S3 adds part-time work, occupation and industry.")
p(f"The total gap is {lp(R['ob_gap'])} log points ({{T:tab_ob}}, {{F:fig_ob}}). With human-capital variables only, the explained "
  f"part is {'negative' if R['ob_expl_s1'] < 0 else 'positive'} ({lp(R['ob_expl_s1'])}): women's education advantage predicts "
  f"higher, not lower, wages, so the unexplained part ({lp(R['ob_unexpl_s1'])}) exceeds the raw gap. Adding hours, occupation and "
  f"industry raises the explained part to {lp(R['ob_expl_s3'])}, mainly through industry ({lp(obd(S3, 'Industry'))}) and part-time "
  f"work ({lp(obd(S3, 'Part-time work'))}), offset by education ({lp(obd(S3, 'Education'))}); {lp(R['ob_unexpl_s3'])} log points "
  f"({pc(R['ob_unexpl_share_s3'], 0)}) remain unexplained. The unexplained share ranges from {pc(alt['Unexplained share'].min(), 0)} "
  f"to {pc(alt['Unexplained share'].max(), 0)} across five reference-coefficient choices and from "
  f"{pc((OBY.Unexplained / OBY.Gap).min(), 0)} to {pc((OBY.Unexplained / OBY.Gap).max(), 0)} across income years. With only 22 broad "
  "occupation groups, occupational sorting explains little; finer detail typically explains more " + c("blaukahn17") + ".")
figure("p07_oaxaca", "Oaxaca-Blinder decomposition: (a) explained and unexplained gap by specification; (b) detailed explained contributions in S3 (95% CI).", "fig_ob")
h2("The gap across the wage distribution")
rows = [["Quantile", "Gap", "Explained", "Unexplained"]]
for r in RIF.itertuples():
    rows.append([f"{r.Quantile:.2f}", f"{sgn(r.Gap, 3)} ({r[3]:.3f})", f"{sgn(r.Explained, 3)} ({r[5]:.3f})", f"{sgn(r.Unexplained, 3)} ({r[7]:.3f})"])
table(rows, "RIF Decomposition of the Gender Gap by Quantile", "tab_rif", [0.8, 1.15, 1.15, 1.15],
      note="S3 controls; male reference coefficients; m-out-of-n bootstrap SEs in parentheses.")
p(f"The raw gap widens from {lp(R['rif_gap_q10'])} log points at the 10th percentile to {lp(R['rif_gap_q90'])} at the 90th, and "
  f"the unexplained part rises faster, from {lp(R['rif_unexpl_q10'])} to {lp(R['rif_unexpl_q90'])} ({{T:tab_rif}}). Conditional "
  f"quantile regressions agree: the female coefficient moves from {sgn(R['qr_female_q10'])} at the 10th percentile to "
  f"{sgn(R['qr_female_q90'])} at the 90th, against {sgn(R['qr_female_ols'])} in OLS ({{F:fig_dist}}). Women's disadvantage relative to "
  "similar men is largest among the highest earners, the glass-ceiling pattern of Albrecht et al. " + c("albrecht") + ".")
figure("p08_distribution", "(a) RIF decomposition of the gender gap across quantiles; (b) female coefficient from conditional quantile regressions (95% CI) and OLS.", "fig_dist")
h2("Robustness")
p(f"The adjusted gap stays negative and highly significant under eleven alternative choices ({{F:fig_rob}}), from "
  f"{sgn(R['rob_female_max'])} to {sgn(R['rob_female_min'])}: unweighted estimation, dropping imputed records "
  f"({sgn(ROB.loc['Drop imputed earnings/hours', 'Female coef'])}), full-time full-year workers, prime age, excluding the pandemic "
  "income years, state effects, and annual earnings with hours and weeks controls. It is smallest for never-married workers "
  f"without children ({sgn(R['rob_never_married'])}). For participation, the mothers' young-children effect ranges from "
  f"{pp(T['robustness_lfp'][T['robustness_lfp'].Sex == 'Women'].kids_u6.max())} to "
  f"{pp(T['robustness_lfp'][T['robustness_lfp'].Sex == 'Women'].kids_u6.min())} across probit, logit, LPM, unweighted, prime-age "
  "and state fixed-effects models.")
figure("p09_robustness", "Adjusted gender wage gap (female coefficient, M3) under alternative specifications and samples (95% CI).", "fig_rob")
h2("Hypothesis tests")
rows = [["", "Hypothesis", "Estimate", "Result"]]
for h, r in HYP.iterrows():
    rows.append([h, r["Statement"], sgn(r.Estimate, 3), "Supported" if r["Supported at 5%"] else "Not supported"])
table(rows, "Summary of Hypothesis Tests (5% Level)", "tab_hyp", [0.42, 2.45, 0.7, 0.85], align=["C", "L", "C", "C"])
p(("All nine hypotheses are" if nsup == 9 else f"{nsup} of the nine hypotheses are") + " supported at the 5% level ({T:tab_hyp}).")

# VI. Discussion
h1("Discussion and Limitations", "disc")
p("Gender differences in U.S. participation are now concentrated among parents of young children, and education raises "
  "women's participation strongly; the pandemic did not permanently change this pattern. In wages, women's education "
  "advantage works against the gap, so human-capital controls enlarge the unexplained part; what explains part of the gap is "
  "where and how much women work, which is itself shaped by family responsibilities, as the small gap among never-married "
  "childless workers suggests. The concentration of the unexplained gap at the top points to the rewards to long and "
  "inflexible hours in high-paying jobs " + c("goldin14") + ". Policies that lower child-care costs target the group with the "
  "largest participation gap.")
p("The estimates are conditional associations, not causal effects; the unexplained part is not a measure of discrimination; "
  "potential experience overstates actual experience for people with career breaks; the Heckman correction relies on "
  "exclusion restrictions; and the ASEC is a repeated cross-section with response rates that fell during the pandemic.")

# VII. Conclusion
h1("Conclusion", "concl")
p(f"With {n0(R['n_lfp'])} working-age adults and {n0(R['n_wage'])} workers from the CPS ASEC {Y0}-{Y1}, we find a "
  f"{lp(-R['ame_female_pooled'])}-point female participation gap driven by young children, a return to schooling of "
  f"{pc(R['ret_school_m2'])}, a gender wage gap of {lp(R['ob_gap'])} log points of which {pc(R['ob_unexpl_share_s3'], 0)} is "
  "unexplained, and a glass-ceiling pattern. Extensions could use detailed occupations, panel data with actual experience, "
  "matched ASEC panels for event studies of the child penalty, and state policy variation for causal estimates. Code, "
  f"notebooks and results are at {REPO_URL}.")

# ================================================================================================ materialise
ACK = ("The authors thank Dr. Prantik Bagchi for guidance throughout the econometrics laboratory, the U.S. Census Bureau and "
       "Bureau of Labor Statistics for the CPS microdata, and Kaggle for the notebooks on which all models were estimated.")
story = []


def eq_flowable(latex, no):
    path = os.path.join(EQDIR, f"eq{no}.png")
    fig = plt.figure(figsize=(0.01, 0.01)); fig.text(0, 0, f"${latex}$", fontsize=10)
    fig.savefig(path, dpi=400, bbox_inches="tight", pad_inches=0.02, transparent=True); plt.close(fig)
    w0, h0 = PILImage.open(path).size
    w, h = w0 / 400 * 72, h0 / 400 * 72
    maxw = COL_W - 26
    if w > maxw:
        h *= maxw / w; w = maxw
    t = EqTable([[Image(path, width=w, height=h), Paragraph(f"({no})", ParagraphStyle("eqn", parent=S["body"], firstLineIndent=0, alignment=2))]],
                colWidths=[COL_W - 26, 26])
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("ALIGN", (0, 0), (0, 0), "CENTER"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                           ("RIGHTPADDING", (0, 0), (-1, -1), 0), ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    return t


def table_flowable(rows, caption, no, widths, align, note, font, header_rows):
    cs = ParagraphStyle("c", parent=S["cell"], fontSize=font, leading=font + 1.3)
    cc = ParagraphStyle("cc", parent=S["cellc"], fontSize=font, leading=font + 1.3)
    ch = ParagraphStyle("ch", parent=S["cellh"], fontSize=font, leading=font + 1.3)
    align = align or (["L"] + ["C"] * (len(rows[0]) - 1))
    data = [[Paragraph(str(x), ch) for x in r] if i < header_rows else
            [Paragraph(str(x), cs if align[j] == "L" else cc) for j, x in enumerate(r)] for i, r in enumerate(rows)]
    tot = sum(widths); cw = [COL_W * w / tot for w in widths]
    t = Table(data, colWidths=cw, repeatRows=header_rows)
    t.setStyle(TableStyle([("LINEABOVE", (0, 0), (-1, 0), 0.8, INK), ("LINEBELOW", (0, header_rows - 1), (-1, header_rows - 1), 0.5, INK),
                           ("LINEBELOW", (0, -1), (-1, -1), 0.8, INK), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                           ("TOPPADDING", (0, 0), (-1, -1), 1.1), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.1),
                           ("LEFTPADDING", (0, 0), (-1, -1), 2), ("RIGHTPADDING", (0, 0), (-1, -1), 2)]))
    parts = [Spacer(1, 2), Paragraph(f"TABLE {no}", S["tabno"]), Paragraph(smallcaps(caption, 8, 6.5), S["tabcap"]), t]
    parts.append(Paragraph(note, S["note"]) if note else Spacer(1, 6))
    return FloatBlock(parts, kind="tab")


def figure_flowable(path, caption, no):
    w0, h0 = PILImage.open(path).size
    w = COL_W; h = w * h0 / w0
    if h > COL_H * 0.55:
        h = COL_H * 0.55; w = h * w0 / h0
    return FloatBlock([Spacer(1, 2), Image(path, width=w, height=h), Paragraph(f"Fig. {no}. {caption}", S["figcap"])], kind="fig")


story.append(Paragraph(f"<b><i>Abstract</i></b>—{ABSTRACT}", S["abs"]))
story.append(Paragraph(f"<b><i>Index Terms</i></b>—{INDEX}.", S["abs"]))
for item in PLAN:
    kind = item[0]
    if kind == "h1":
        story += [CondPageBreak(60), Heading(item[1], S["h1"])]
    elif kind == "h2":
        story += [CondPageBreak(46), Heading(item[1], S["h2"])]
    elif kind == "p":
        story.append(BodyPara(resolve(item[1]), S["body"]))
    elif kind == "b":
        story.append(BodyPara(resolve(item[1]), S["bullet"], bulletText="•"))
    elif kind == "eq":
        story.append(eq_flowable(item[1], item[2]))
    elif kind == "fig":
        story.append(figure_flowable(item[1], resolve(item[2]), item[3]))
    elif kind == "tab":
        story.append(table_flowable(*item[1:]))
story += [CondPageBreak(40), Heading(smallcaps("Acknowledgment"), S["h1"]), BodyPara(ACK, S["body"])]
story += [CondPageBreak(40), Heading(smallcaps("References"), S["h1"])]
for i, k in enumerate(c.order, 1):
    story.append(BodyPara(f"[{i}] {REFS[k]}", S["ref"]))


# ------------------------------------------------------------------------------------------------ document
class PaperDoc(BaseDocTemplate):
    def __init__(self, path, head_h, **kw):
        super().__init__(path, pagesize=A4, leftMargin=ML, rightMargin=MR, topMargin=MT, bottomMargin=MB, **kw)
        top = Frame(ML, PAGE_H - MT - head_h, BODY_W, head_h, id="head", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
        h1_ = COL_H - head_h - 8
        c1 = Frame(ML, MB, COL_W, h1_, id="c1", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
        c2 = Frame(ML + COL_W + GAP, MB, COL_W, h1_, id="c2", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
        d1 = Frame(ML, MB, COL_W, COL_H, id="d1", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
        d2 = Frame(ML + COL_W + GAP, MB, COL_W, COL_H, id="d2", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
        self.addPageTemplates([PageTemplate(id="first", frames=[top, c1, c2], onPage=self._first),
                               PageTemplate(id="later", frames=[d1, d2], onPage=self._later)])
        self.log = []

    def _first(self, canv, doc):
        canv.setFont("TNR", 7.5)
        canv.drawCentredString(PAGE_W / 2, 1.0 * cm, f"Econometrics Laboratory, Department of Humanities and Social Sciences, IIT Kharagpur, December 2026 — page {doc.page}")

    def _later(self, canv, doc):
        canv.setFont("TNR", 7.5)
        canv.drawString(ML, PAGE_H - 1.15 * cm, "LODHI, CHOUDHARY AND BISHT: LABOUR-FORCE PARTICIPATION AND THE GENDER WAGE GAP IN THE U.S.")
        canv.drawRightString(PAGE_W - MR, PAGE_H - 1.15 * cm, str(doc.page))
        canv.setLineWidth(0.4); canv.line(ML, PAGE_H - 1.3 * cm, PAGE_W - MR, PAGE_H - 1.3 * cm)

    def beforeDocument(self):
        self.float_moves = {}
        self.col_log = []

    def handle_frameEnd(self, resume=0):
        fr = self.frame
        self.col_log.append((self.page, fr.id, max(0.0, (fr._y - fr._y1p) / fr._height)))
        super().handle_frameEnd(resume)

    def handle_flowable(self, flowables):
        f = flowables[0] if flowables else None
        if isinstance(f, FloatBlock) and getattr(self, "frame", None) is not None and self.frame.id != "head":
            moves = self.float_moves.get(id(f), 0)
            fr = self.frame; avail = fr._y - fr._y1p
            if moves < 24 and avail > 0.04 * fr._height and _listWrapOn(f._content, fr._aW, self.canv)[1] > avail:
                moved = 0
                if len(flowables) > 1 and isinstance(flowables[1], FloatBlock) and _listWrapOn(flowables[1]._content, fr._aW, self.canv)[1] <= avail:
                    flowables.insert(0, flowables.pop(1)); moved = 1
                if not moved:
                    j, scanned = 1, []
                    while j < len(flowables) and j <= 8 and isinstance(flowables[j], (FloatBlock, CondPageBreak, Heading, EqTable)):
                        scanned.append(j); j += 1
                    if j < len(flowables) and isinstance(flowables[j], BodyPara):
                        k = j + 1
                        while k < len(flowables) and isinstance(flowables[k], EqTable):   # keep an equation with its sentence
                            k += 1
                            if k < len(flowables) and isinstance(flowables[k], BodyPara):
                                k += 1
                        take = [x for x in scanned if not isinstance(flowables[x], FloatBlock)] + list(range(j, k))
                        run = [flowables[x] for x in take]
                        for x in sorted(take, reverse=True):
                            del flowables[x]
                        flowables[0:0] = run; moved = len(run)
                self.float_moves[id(f)] = moves + moved
        super().handle_flowable(flowables)


# title block (full width, first page)
auth = Table([[Paragraph(a, S["author"]) for a in AUTHORS], [Paragraph(AFFIL, S["affil"]), "", ""]],
             colWidths=[BODY_W / 3] * 3)
auth.setStyle(TableStyle([("SPAN", (0, 1), (2, 1)), ("TOPPADDING", (0, 0), (-1, -1), 1), ("BOTTOMPADDING", (0, 0), (-1, -1), 1)]))
head = [Paragraph(TITLE, S["title"]), auth, Spacer(1, 4)]
head_h = sum(x.wrap(BODY_W, PAGE_H)[1] for x in head) + 8
doc = PaperDoc(OUT, head_h, title=TITLE, author=", ".join(AUTHORS), subject="Research paper (IEEE style)", creator="ReportLab")
doc.build(head + [NextPageTemplate("later")] + story)
print("pages:", doc.page, "| figures:", counters["F"], "| tables:", counters["T"], "| equations:", counters["E"], "| refs:", len(c.order))
for pg, fid, blank in doc.col_log:
    if blank > 0.06:
        print(f"  page {pg} {fid}: {blank:.0%} blank at bottom")
