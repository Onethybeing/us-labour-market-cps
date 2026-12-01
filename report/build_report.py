"""Build the report PDF (same format as the BTP report: IIT KGP thesis layout, ReportLab).
python report/build_report.py [results_dir]     (default: ../results)
Every number in the text and tables is read from results/ (results.json and tables/*.csv)."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys

import pandas as pd
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Image, PageBreak, Paragraph, Spacer, Table, TableStyle

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from layout import FRAME_H, FRAME_W, S, Builder, HidePageNumber, ListOf, ReportDoc, SetNumbering  # noqa: E402
from refs import REFS, Citer  # noqa: E402

REPO = os.path.dirname(HERE)
RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO, "results")
TAB, FIG = os.path.join(RES, "tables"), os.path.join(RES, "figures")
OUT = os.path.join(HERE, "CPS_Labour_Market_Report.pdf")
REPO_URL = "https://github.com/Onethybeing/us-labour-market-cps"

TITLE = ("Labour-Force Participation, Returns to Schooling and the Gender Wage Gap in the United States: "
         "Evidence from the Current Population Survey, 2019-2026")
AUTHORS = ["Atharv Lodhi", "Sourav Choudhary", "Piyush Bisht"]
SUP = "Dr. Prantik Bagchi"
DEPT = "Department of Humanities and Social Sciences"
MONTH = "December 2026"

R = json.load(open(os.path.join(RES, "results.json")))
T = {f[:-4]: pd.read_csv(os.path.join(TAB, f)) for f in os.listdir(TAB) if f.endswith(".csv")}
assert not R["quick"] or "quick" in RES, "report must be built from the full run"

c = Citer()
B = Builder(os.path.join(HERE, "build_eq"))
fig = lambda name: os.path.join(FIG, name + ".png")

# ------------------------------------------------------------------------------------------------ formatting helpers
def n0(x):
    return f"{int(round(x)):,}"
def f2(x):
    return f"{x:.2f}"
def f3(x):
    return f"{x:.3f}"
def pp(x, d=1):
    return f"{100 * x:+.{d}f} pp".replace("-", "−")
def lp(x, d=1):
    """log points x 100"""
    return f"{100 * x:.{d}f}".replace("-", "−")
def pc(x, d=1):
    return f"{100 * x:.{d}f}%"
def sgn(x, d=3):
    return f"{x:.{d}f}".replace("-", "−")
def fp(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
def stars(p):
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else ""

LABEL = {"age": "Age (years)", "lt_hs": "Less than high school", "some_col": "Some college", "assoc": "Associate degree",
         "ba": "Bachelor's degree", "adv": "Advanced degree", "nh_black": "Black", "hisp": "Hispanic", "nh_asian": "Asian",
         "nh_other": "Other race", "married": "Married, spouse present", "prev_married": "Previously married",
         "kids_u6": "Own children under 6 (each)", "kids_6_17": "Own children 6-17 (each)", "foreign_born": "Foreign born",
         "disabled": "Has a disability", "metro": "Metro area", "reg_mw": "Midwest", "reg_s": "South", "reg_w": "West",
         "female": "Female", "yrs_school": "Years of schooling", "pexp": "Potential experience", "pexp2": "Experience² / 100",
         "part_time": "Part time (< 35 h)", "imr": "Inverse Mills ratio (λ)"}

def ame(sex, var, model="probit"):
    t = T["lfp_ame_all_models"]
    return t[(t.Sex == sex) & (t.Model == model) & (t.Variable == var)].iloc[0]
def wm(model, var, col="Coef"):
    t = T["wage_models"]
    return t[(t.Model == model) & (t.Variable == var)][col].iloc[0]
def fit(sex, model, col):
    t = T["lfp_model_fit"]
    return t[(t.Sex == sex) & (t.Model == model)][col].iloc[0]
def ob(spec, comp, col="Estimate"):
    t = T["oaxaca_summary"]
    return t[(t.Specification == spec) & (t.Component == comp)][col].iloc[0]
def obd(spec, group, col="Explained contribution"):
    t = T["oaxaca_detailed"]
    return t[(t.Specification == spec) & (t.Group == group)][col].iloc[0]
def heck(sex, var, col="Heckman"):
    t = T["heckman_two_step"]
    return t[(t.Sex == sex) & (t.Variable == var)][col].iloc[0]
def desc(table, var, col):
    t = T[table]
    return t[t.Variable == var][col].iloc[0]

S3, S2, S1 = "S3 + hours, occupation, industry", "S2 + demographics", "S1 Human capital"
HYP = T["hypothesis_tests"].set_index("Hypothesis")
sup = lambda h: bool(HYP.loc[h, "Supported at 5%"])
yrs = T["sample_by_year"]
u6 = T["child_u6_effect_by_year"]
u6w = u6[u6.Sex == "Women"].set_index("Year")
u6m = u6[u6.Sex == "Men"].set_index("Year")
RY = T["returns_and_gap_by_year"]
OBY = T["oaxaca_by_year"]
RIF = T["rif_oaxaca_quantiles"]
QR = T["quantile_regression_female"]
ROB = T["robustness_gender_gap"].set_index("Check")
LY = T["lfp_by_year_sex"]; UY = T["unemp_by_year_sex"]
ly = lambda f, y: LY[(LY.female == f) & (LY.YEAR == y)].rate.iloc[0]
uy = lambda f, y: UY[(UY.female == f) & (UY.YEAR == y)].rate.iloc[0]
YEARS = sorted(LY.YEAR.unique())
Y0, Y1 = YEARS[0], YEARS[-1]
peak_u = UY.loc[UY.rate.idxmax()]

# ================================================================================================ front matter
title_style = ParagraphStyle("t", fontName="TNR-B", fontSize=16, leading=24, alignment=TA_CENTER)
name_style = ParagraphStyle("n", fontName="TNR-BI", fontSize=14, leading=20, alignment=TA_CENTER)
bi12 = ParagraphStyle("bi12", fontName="TNR-BI", fontSize=12, leading=16, alignment=TA_CENTER)
b14 = ParagraphStyle("b14", fontName="TNR-B", fontSize=14, leading=19, alignment=TA_CENTER)
c12 = ParagraphStyle("c12", fontName="TNR", fontSize=12, leading=16, alignment=TA_CENTER)
st = B.story
st += [Spacer(1, FRAME_H * 0.22), Paragraph(TITLE.upper(), title_style), Spacer(1, 60)]
st += [Paragraph(a, name_style) for a in AUTHORS]
st += [Spacer(1, 30), Paragraph(f"Report submitted to {SUP}", c12), Paragraph(DEPT, c12),
       Paragraph("Indian Institute of Technology, Kharagpur", c12)]
st += [PageBreak(), SetNumbering("roman"), HidePageNumber(), Spacer(1, 10), Paragraph(TITLE.upper(), title_style), Spacer(1, 26),
       Paragraph("Report submitted to", bi12), Spacer(1, 4), Paragraph(SUP, b14), Paragraph(DEPT, c12),
       Paragraph("Indian Institute of Technology, Kharagpur", c12), Spacer(1, 14),
       Paragraph("as the secondary-data research project of the econometrics laboratory", c12), Spacer(1, 14),
       Paragraph("by", bi12), Spacer(1, 8)]
st += [Paragraph(a, b14) for a in AUTHORS]
st += [Spacer(1, 26), Image(os.path.join(HERE, "assets", "iitkgp_logo.jpg"), width=3.2 * 28.35, height=3.2 * 28.35 * 535 / 474),
       Spacer(1, 18), Paragraph(DEPT.upper(), b14), Paragraph("INDIAN INSTITUTE OF TECHNOLOGY, KHARAGPUR", b14), Spacer(1, 6),
       Paragraph(MONTH, b14), Spacer(1, 26), Paragraph("© 2026 the authors. All rights reserved.", c12)]


def front_heading(text):
    h = Paragraph(text, S["front_title"])
    nice = {"LIST OF FIGURES": "List of Figures", "LIST OF TABLES": "List of Tables",
            "LIST OF ABBREVIATIONS AND SYMBOLS": "List of Abbreviations and Symbols"}
    h.toc = ("TOCEntry", 0, nice.get(text, text.title()), B._key())
    return h


sigline = lambda label: Table([[Paragraph("_______________________________", c12)], [Paragraph(label, c12)]], colWidths=[FRAME_W * 0.66])
names = ", ".join(AUTHORS[:-1]) + " and " + AUTHORS[-1]
st += [PageBreak(), front_heading("CERTIFICATE"), Spacer(1, 6),
       Paragraph(f"This is to certify that the project report entitled <b>“{TITLE}”</b>, submitted by <b>{names}</b> to the "
                 "Indian Institute of Technology, Kharagpur, India, is a record of bona fide work carried out by them under my "
                 "guidance as the secondary-data research project of the econometrics laboratory of the Department of Humanities "
                 "and Social Sciences during the Autumn Semester 2026-27.", S["single"]),
       Spacer(1, 70),
       Table([[sigline(f"{SUP}<br/>{DEPT}<br/>Indian Institute of Technology, Kharagpur")]], colWidths=[FRAME_W],
             style=TableStyle([("ALIGN", (0, 0), (-1, -1), "RIGHT")])),
       Spacer(1, 30), Paragraph("Date: ____________________", S["single"]), Paragraph("Place: Kharagpur", S["single"])]
decl = ["the work contained in this report is original and has been done by us under the guidance of our instructor.",
        "the work has not been submitted to any other Institute for any degree or diploma.",
        "we have followed the guidelines provided by the Institute in preparing the report.",
        "we have conformed to the norms and guidelines given in the Ethical Code of Conduct of the Institute.",
        "whenever we have used materials (data, theoretical analysis, figures and text) from other sources, we have given due "
        "credit to them by citing them in the text of the report and giving their details in the references. The CPS "
        "microdata are public-use files released by the U.S. Census Bureau."]
st += [PageBreak(), front_heading("DECLARATION"), Paragraph("We certify that", S["single"])]
for i, d_ in enumerate(decl):
    st.append(Paragraph(d_, ParagraphStyle("dl", parent=S["single"], leftIndent=22, bulletIndent=4, bulletFontName="TNR"), bulletText=f"({'abcde'[i]})"))
st += [Spacer(1, 40)]
for a in AUTHORS:
    st += [Table([[sigline(a)]], colWidths=[FRAME_W], style=TableStyle([("ALIGN", (0, 0), (-1, -1), "RIGHT")])), Spacer(1, 14)]
st += [Paragraph("Date: ____________________", S["single"]), Paragraph("Place: Kharagpur", S["single"])]
st += [PageBreak(), front_heading("ACKNOWLEDGEMENT"),
       Paragraph(f"We are grateful to our instructor, <b>{SUP}</b>, {DEPT}, IIT Kharagpur, for his guidance throughout the "
                 "econometrics laboratory, first on a primary survey and now on a large secondary dataset. His emphasis on "
                 "clear hypotheses, careful specification and honest reporting of what the data can and cannot show shaped "
                 "this project.", S["single"]),
       Paragraph("We thank the U.S. Census Bureau and the Bureau of Labor Statistics for collecting the Current Population "
                 "Survey and releasing its public-use microdata, the Federal Reserve Bank of St. Louis for the FRED price "
                 "series, the open-source communities behind Python, pandas, statsmodels, SciPy, scikit-learn, matplotlib and "
                 "ReportLab, and Kaggle for the free notebooks on which every model in this report was estimated.", S["single"]),
       Paragraph("Finally, we thank our families and friends for their constant encouragement and support.", S["single"]),
       Spacer(1, 30), Paragraph("<br/>".join(f"<b>{a}</b>" for a in AUTHORS) + f"<br/>IIT Kharagpur, {MONTH}",
                                ParagraphStyle("r", parent=S["single"], alignment=2))]

WORDS = {i: w for i, w in enumerate(["None", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "All nine"])}
nsup = len(R["hypotheses_supported"])
abstract = (
    "This report studies three linked questions about the U.S. labour market with secondary microdata from the Current "
    f"Population Survey, Annual Social and Economic Supplement (CPS ASEC), survey years {Y0}-{Y1} (income years 2018-2025): who "
    "participates in the labour force, how much an extra year of schooling pays, and how large the gender wage gap is once "
    f"observable differences are accounted for. The analysis sample contains {n0(R['n_lfp'])} civilians aged 25-64 and "
    f"{n0(R['n_wage'])} wage and salary workers. Survey-weighted probit models with average marginal effects (AMEs) show that "
    f"women are {lp(-R['ame_female_pooled'])} percentage points less likely to participate than comparable men; each child "
    f"under six lowers mothers' participation by {lp(-R['ame_kids_u6_women'])} points while fathers' participation "
    f"{'rises' if R['ame_kids_u6_men'] > 0 else 'falls'} slightly ({pp(R['ame_kids_u6_men'])}). A bachelor's degree raises "
    f"participation by {lp(R['ame_ba_women'])} points for women and {lp(R['ame_ba_men'])} for men. In Mincer wage equations "
    f"a year of schooling raises hourly wages by about {pc(R['ret_school_m2'])} and the experience profile is concave. "
    f"Women earn {lp(R['ob_gap'])} log points less per hour than men; an Oaxaca-Blinder decomposition with occupation, industry "
    f"and hours leaves {lp(R['ob_unexpl_s3'])} log points ({pc(R['ob_unexpl_share_s3'], 0)}) unexplained, because women's "
    "higher education offsets the part explained by job sorting. Recentred influence function (RIF) decompositions and "
    f"quantile regressions show that the unexplained gap rises from {lp(R['rif_unexpl_q10'])} log points at the 10th "
    f"percentile to {lp(R['rif_unexpl_q90'])} at the 90th, consistent with a glass ceiling. Heckman selection models indicate "
    f"{'positive' if R['heck_rho_women'] > 0 else 'negative'} selection of women into paid work. The results hold under "
    "alternative weights, standard errors, samples, imputation rules and reference coefficients. "
    + ("All nine hypotheses are supported at the 5% level" if nsup == 9 else
       f"{WORDS[nsup]} of the nine hypotheses {'is' if nsup == 1 else 'are'} supported at the 5% level"))
abstract += "."
st += [PageBreak(), front_heading("ABSTRACT"), Paragraph(abstract, S["single"]), Spacer(1, 4),
       Paragraph(f"<b>Repository:</b> {REPO_URL}", ParagraphStyle("lft", parent=S["single"], alignment=0)), Spacer(1, 4),
       Paragraph("<b>Keywords:</b> labour-force participation; probit; marginal effects; Mincer equation; returns to schooling; "
                 "Heckman selection; Oaxaca-Blinder decomposition; RIF regression; gender wage gap; Current Population Survey.",
                 S["single"])]
toc_styles = [ParagraphStyle("toc0", fontName="TNR-B", fontSize=11, leading=13.2, leftIndent=0, firstLineIndent=0, spaceBefore=0.5),
              ParagraphStyle("toc1", fontName="TNR", fontSize=10.5, leading=11.9, leftIndent=18),
              ParagraphStyle("toc2", fontName="TNR", fontSize=10, leading=11.4, leftIndent=40)]
toc = ListOf("TOCEntry", levelStyles=toc_styles, dotsMinLevel=0)
lof = ListOf("LOFEntry", levelStyles=[ParagraphStyle("lof", fontName="TNR", fontSize=10.5, leading=14, leftIndent=0)], dotsMinLevel=0)
lot = ListOf("LOTEntry", levelStyles=[ParagraphStyle("lot", fontName="TNR", fontSize=10.5, leading=14, leftIndent=0)], dotsMinLevel=0)
st += [PageBreak(), Paragraph("CONTENTS", S["front_title"]), toc]
st += [PageBreak(), front_heading("LIST OF FIGURES"), lof]
st += [PageBreak(), front_heading("LIST OF TABLES"), lot]
abbr = [("AME", "Average marginal effect"), ("ASEC", "Annual Social and Economic Supplement (March CPS)"),
        ("AUC", "Area under the ROC curve"), ("BLS", "U.S. Bureau of Labor Statistics"), ("CI", "Confidence interval"),
        ("CPI-U", "Consumer Price Index for All Urban Consumers"), ("CPS", "Current Population Survey"),
        ("FTFY", "Full time (35+ hours), full year (50+ weeks)"), ("HL", "Hosmer-Lemeshow goodness-of-fit test"),
        ("IMR", "Inverse Mills ratio"), ("LFP", "Labour-force participation"), ("LPM", "Linear probability model"),
        ("OB", "Oaxaca-Blinder decomposition"), ("OLS / WLS", "Ordinary / weighted least squares"),
        ("pp", "Percentage points"), ("QR", "Quantile regression"), ("RIF", "Recentred influence function"),
        ("VIF", "Variance inflation factor")]
sym = [("y<sub>i</sub>", "participation indicator (1 = employed or unemployed in March)"),
       ("ln w<sub>i</sub>", "log real hourly wage (2025 dollars)"), ("S<sub>i</sub>, X<sub>i</sub>", "years of schooling, potential experience"),
       ("Φ(·), φ(·)", "standard normal CDF and density"), ("β, γ", "outcome and selection equation coefficients"),
       ("λ<sub>i</sub>", "inverse Mills ratio φ(z<sub>i</sub>γ)/Φ(z<sub>i</sub>γ)"), ("ρ, σ", "error correlation and outcome error s.d. in the Heckman model"),
       ("β*", "reference (non-discriminatory) coefficient vector in the OB decomposition"),
       ("q<sub>τ</sub>, f(q<sub>τ</sub>)", "τ-th quantile of log wages and its density"), ("w<sub>i</sub>", "ASEC person supplement weight")]
rows = [["Abbreviation / symbol", "Meaning"]] + [[x, y] for x, y in abbr] + [["<b>Symbols</b>", ""]] + [[x, y] for x, y in sym]
st += [PageBreak(), front_heading("LIST OF ABBREVIATIONS AND SYMBOLS")]
t = Table([[Paragraph(x, S["cell"] if i else S["cellh"]), Paragraph(y, S["cell"] if i else S["cellh"])] for i, (x, y) in enumerate(rows)],
          colWidths=[FRAME_W * 0.3, FRAME_W * 0.7])
t.setStyle(TableStyle([("LINEABOVE", (0, 0), (-1, 0), 0.9, "#111111"), ("LINEBELOW", (0, 0), (-1, 0), 0.6, "#111111"),
                       ("LINEBELOW", (0, -1), (-1, -1), 0.9, "#111111"), ("TOPPADDING", (0, 0), (-1, -1), 2.2),
                       ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2)]))
st.append(t)
B.story = st

# ================================================================================================ Chapter 1
B.chapter("Introduction", start_arabic=True)
B.section("Background and motivation")
B.p("Two numbers summarise much of what economists want to know about a labour market: how many people take part in it and "
    "what they are paid for the skills they bring. In the United States both numbers carry long-standing gender patterns. "
    "Women's participation rose steeply from the 1960s to the late 1990s and then stalled " + c("goldin06", "blaukahn13") +
    ", and the gender pay gap, after narrowing for decades, has changed only slowly since the mid-2000s " + c("blaukahn17", "goldin14") +
    ". The COVID-19 recession of 2020 added a new shock. Unlike earlier recessions it hit service sectors with many female "
    "workers and closed schools and child care, so it was widely expected to push mothers out of work " + c("alon", "albanesi", "goldin22") + ".")
B.p("This report uses the Current Population Survey (CPS), the monthly household survey that produces the official U.S. "
    "unemployment rate, to look at these questions with recent data. Its March supplement, the Annual Social and Economic "
    "Supplement (ASEC), adds detailed questions on earnings, weeks and hours worked in the previous year and on family "
    "structure " + c("census", "censustech") + ". We pool eight ASEC waves, " + f"{Y0}-{Y1}" + ", which span the pre-pandemic "
    "labour market, the 2020 shock and the recovery. Unlike our earlier laboratory project, which analysed a primary survey of "
    "a few hundred students, this project works with secondary data: about a million person records, collected and "
    "documented by a statistical agency, which require careful sample construction, survey weights and attention to imputed "
    "values.")
B.section("Problem statement")
B.p("The study links three standard empirical questions of labour economics in one consistent sample. First, which "
    "individual and family characteristics determine whether a working-age adult participates in the labour force, and do "
    "they act differently for men and women? Second, what is the wage return to schooling and experience once selection into "
    "work is taken into account? Third, how much of the gender wage gap can be attributed to differences in measured "
    "characteristics such as education, experience, hours, occupation and industry, how much remains unexplained, and does "
    "the unexplained part differ between low-paid and high-paid workers?")
B.section("Research questions")
B.numbered([
    "<b>RQ1 (participation).</b> How do gender, education, marriage, young children, disability and nativity affect the "
    "probability of labour-force participation, and do these effects differ between men and women?",
    "<b>RQ2 (pandemic).</b> Did the participation gap of parents of young children change across the 2019-2026 surveys, in "
    "particular around the 2020-2021 pandemic years?",
    "<b>RQ3 (returns).</b> What is the return to a year of schooling and to experience, and how sensitive is it to controls "
    "and to selection into wage work?",
    "<b>RQ4 (gender gap).</b> How large is the gender gap in hourly wages, and how much of it is explained by observable "
    "characteristics?",
    "<b>RQ5 (distribution).</b> Is the unexplained gender gap constant across the wage distribution, or larger at the top "
    "(glass ceiling) or bottom (sticky floor)?"])
B.section("Hypotheses")
B.p("Following theory and earlier evidence (Chapter 2), we test nine hypotheses. All are stated in the direction predicted "
    "by the literature and tested at the 5% level.")
rows = [["Hypothesis", "Statement", "Test"]]
for h, r in HYP.iterrows():
    rows.append([h, r["Statement"], r["Test statistic"]])
B.table(rows, "Hypotheses tested in this report.", "tab_hyp", col_widths=[0.7, 3.2, 2.6], align=["C", "L", "L"])
B.section("Contributions and organisation")
B.p("The report makes three contributions at the level of a course project. (i) It builds a reproducible pipeline from the "
    "raw Census files to every table: the data are downloaded and processed in a Kaggle notebook, stored as that notebook's "
    "versioned output and read by a second notebook that runs all models " + c("repo") + ". (ii) It estimates participation, "
    "wage and decomposition models on one consistent sample, using survey weights, clustered or bootstrap standard errors, "
    "and delta-method standard errors for marginal effects. (iii) It reports a broad set of robustness checks, including "
    "the treatment of imputed earnings, which is often ignored in student work but known to bias wage-gap estimates "
    + c("hirsch") + ".")
B.p("Chapter 2 reviews the literature. Chapter 3 describes the data and the construction of the samples. Chapter 4 sets out "
    "the econometric methods. Chapter 5 presents the results, Chapter 6 discusses them and Chapter 7 concludes. Appendix A "
    "contains additional tables and Appendix B the reproducibility details.")

# ================================================================================================ Chapter 2
B.chapter("Literature Review")
B.section("Labour supply and participation")
B.p("The modern analysis of labour-force participation starts from the neoclassical model of time allocation, in which a "
    "person works for pay when the market wage exceeds the reservation wage, the value of time spent at home. Young children "
    "raise the value of home time, other household income raises the reservation wage through an income effect, and "
    "education raises the market wage, so all three shift participation " + c("killingsworth") + ". Heckman " + c("heckman74") +
    " showed how the participation decision and the wage offer can be estimated jointly, and Mroz " + c("mroz") +
    " showed how sensitive estimates of married women's labour supply are to specification and selection assumptions.")
B.p("Historically, women's participation in the United States rose with education, falling fertility and changing norms; "
    "Goldin " + c("goldin06") + " calls this the quiet revolution. Since about 2000, however, U.S. women's participation has "
    "fallen behind that of other rich countries, partly because of weaker family-friendly policies " + c("blaukahn13") +
    ". Goldin and Mitchell " + c("goldinmitchell") + " document that the old dip in participation during child-rearing years "
    "has largely disappeared for recent cohorts, while Kleven, Landais and Søgaard " + c("kleven") + " show for Denmark that "
    "the birth of a first child creates a large and persistent 'child penalty' in women's employment and earnings but "
    "hardly affects men.")
B.section("The pandemic and women's employment")
B.p("Alon et al. " + c("alon") + " predicted early in 2020 that the pandemic recession would hurt women more than men because "
    "of its sectoral pattern and the closure of schools and child care. Albanesi and Kim " + c("albanesi") + " confirm with CPS "
    "data that employment losses were larger for women, and especially for mothers of young children who could not work "
    "from home. Goldin " + c("goldin22") + " finds, however, that the effects on women's participation were smaller and "
    "shorter-lived than feared and that most of the decline reversed by 2022.")
B.section("Human capital and the Mincer equation")
B.p("Human-capital theory treats schooling and on-the-job training as investments that raise productivity and earnings " +
    c("becker") + ". Mincer " + c("mincer") + " derived the log-linear earnings function in which log earnings depend linearly on "
    "years of schooling and quadratically on potential experience; the schooling coefficient is then the private rate of "
    "return to a year of school. The equation remains the workhorse of empirical labour economics; Lemieux " + c("lemieux") +
    " shows that it still fits U.S. data well once the return to schooling is allowed to rise over time, and Heckman, "
    "Lochner and Todd " + c("hlt") + " discuss when its coefficient can be read as an internal rate of return. Card " + c("card") +
    " reviews instrumental-variable estimates and concludes that ordinary least squares returns, typically 7-10% per year, "
    "are not strongly biased upward by ability.")
B.section("Sample selection")
B.p("Wages are observed only for people who work. If the unobserved factors that make a person work also raise the wage, "
    "OLS on workers is biased " + c("gronau") + ". Heckman " + c("heckman79") + " proposed a two-step correction: estimate a "
    "probit for working, compute the inverse Mills ratio and include it as a regressor in the wage equation. Identification "
    "comes from variables that affect participation but not wages (exclusion restrictions), such as young children and other "
    "household income. Mulligan and Rubinstein " + c("mulligan") + " show that changes in the selection of women into work "
    "explain much of the apparent narrowing of the U.S. gender gap since the 1970s.")
B.section("Decomposing the gender wage gap")
B.p("Oaxaca " + c("oaxaca") + " and Blinder " + c("blinder") + " split the mean wage gap between two groups into a part due to "
    "differences in characteristics (explained) and a part due to differences in coefficients (unexplained). The split "
    "depends on the reference wage structure; Reimers " + c("reimers") + ", Cotton " + c("cotton") + " and Neumark " + c("neumark") +
    " proposed weighted or pooled references, and Jann " + c("jann") + " sets out the pooled model with a group indicator "
    "that we use as the main specification. Fortin, Lemieux and Firpo " + c("flf11") + " survey the methods. Blau and Kahn " +
    c("blaukahn17") + " find with PSID data that by 2010 conventional human-capital variables explained little of the U.S. gap "
    "because women had overtaken men in education, while occupation and industry explained about half; roughly 38% "
    "remained unexplained.")
B.section("The gap across the distribution")
B.p("Mean decompositions hide differences across the distribution. Koenker and Bassett's " + c("koenker") + " quantile "
    "regression estimates conditional quantiles, and Firpo, Fortin and Lemieux " + c("ffl09") + " introduced unconditional "
    "quantile (recentred influence function, RIF) regressions, which allow an Oaxaca-Blinder decomposition at any quantile "
    "of the unconditional distribution. Albrecht, Björklund and Vroman " + c("albrecht") + " found that the Swedish gender "
    "gap widens sharply at the top, a 'glass ceiling', and Arulampalam, Booth and Bryan " + c("arulampalam") + " found both "
    "glass ceilings and 'sticky floors' across European countries.")
B.section("Research gap")
B.p("Most published decompositions of the U.S. gap stop before the pandemic or use one survey year. Few course-level studies "
    "combine participation, selection-corrected wage equations and mean and distributional decompositions on the same "
    "recent sample, with the survey weights and imputation issues that the CPS requires. This report fills that gap for the "
    f"ASEC waves {Y0}-{Y1}, including the first post-pandemic years.")

# ================================================================================================ Chapter 3
B.chapter("Data")
B.section("The Current Population Survey and its March supplement")
B.p("The CPS is a monthly survey of about 60,000 U.S. households conducted by the Census Bureau for the Bureau of Labor "
    "Statistics " + c("censustech") + ". Households stay in the sample for four months, leave for eight and return for four. "
    "Labour-force status refers to the survey reference week. In February-April the ASEC adds questions on income in the "
    "previous calendar year, including wage and salary income, weeks worked and usual weekly hours on the longest job, and "
    "the class of worker, occupation and industry of that job " + c("census") + ". The public-use files consist of person, "
    "family and household records and replicate weights. We use the person and household files of the ASEC "
    f"{Y0}-{Y1}, downloaded directly from the Census Bureau website.")
B.p("Real values are expressed in 2025 dollars with the CPI-U annual averages from FRED " + c("fred") + ". The October 2025 CPI "
    "was never published because of the federal government shutdown, so the 2025 average uses the eleven published months.")
B.section("Data storage and processing")
B.p("To keep the data off personal computers and the processing reproducible, the raw files are never stored locally. A "
    "Kaggle notebook (<font face='Mono' size='10'>kaggle/data/cps_data.py</font>) downloads the eight ASEC zip files "
    "(about 1.2 GB), builds a person-level extract for everyone aged 16 and over, and saves the original zips and the "
    "processed extract (Parquet) as its versioned output. The analysis notebook attaches that output as an input, so every "
    "number in this report can be traced back to the unchanged Census files. Own children are counted with the parent "
    "pointers (PEPAR1, PEPAR2) that link each child to the line number of a parent in the same household, which covers "
    "biological, step and adopted children.")
B.section("Sample construction")
flow = T["sample_flow"]
B.p("The participation (LFP) sample contains civilians aged 25-64; members of the armed forces have no labour-force status "
    "in the CPS. The wage sample keeps people whose longest job in the previous year was a private or government wage and "
    "salary job, with positive wage income, weeks and usual hours. The hourly wage is annual wage income divided by weeks "
    "times usual weekly hours. Following common practice, we drop hourly wages below half the federal minimum wage "
    "($3.625) and above the 99.5th percentile of each year, and keep civilian occupations and industries. Table 3.1 shows "
    "the sample flow.")
rows = [["Step", "Observations"]] + [[r.Step, n0(r.Observations)] for r in flow.itertuples()]
B.table(rows, "Construction of the analysis samples (pooled ASEC 2019-2026).", "tab_flow", col_widths=[5, 1.4], align=["L", "C"])
rows = [["ASEC year", "Income year", "LFP sample", "of which women", "Wage sample"]]
for r in yrs.itertuples():
    rows.append([r.YEAR, r.YEAR - 1, n0(r.lfp_sample), n0(r.women), n0(r.wage_sample)])
B.p("The number of observations falls over time (Table 3.2), mirroring the decline in CPS response rates since the "
    f"pandemic. Earnings, hours or weeks are imputed by the Census Bureau for {pc(R['imputed_share'], 0)} of the weighted wage "
    "sample, either by statistical matching for missing items or by full-record imputation for supplement non-respondents. "
    "Because imputation does not condition on all regressors, it can bias wage-gap estimates towards zero " + c("hirsch") +
    "; we therefore repeat the main wage models without imputed records.")
B.table(rows, "Observations by survey year.", "tab_years", col_widths=[1, 1, 1.2, 1.2, 1.2])
B.section("Variables")
B.p("Table 3.3 defines the variables. Education is measured by the highest grade or degree (A_HGA) and converted to years of "
    "schooling for the Mincer equation; potential experience is age minus schooling minus six. Occupation and industry are "
    "the 22 civilian major occupation groups and 13 major industry groups of the longest job. All estimates use the ASEC "
    "person supplement weight unless stated otherwise " + c("solon") + ".")
VD = [["Variable", "Definition", "Source variable(s)"],
      ["LFP", "1 if employed or unemployed in the March reference week", "PEMLR"],
      ["Female", "1 if female", "A_SEX"],
      ["Education", "6 levels: less than high school, high school (base), some college, associate, bachelor's, advanced", "A_HGA"],
      ["Years of schooling", "mapped from education level (0-20)", "A_HGA"],
      ["Potential experience", "age - schooling - 6 (floored at 0)", "A_AGE, A_HGA"],
      ["Race/ethnicity", "Hispanic; non-Hispanic White (base), Black, Asian, other", "PEHSPNON, PRDTRACE"],
      ["Marital status", "married, spouse present; previously married; never married (base)", "A_MARITL"],
      ["Children", "number of own children under 6 and aged 6-17 in the household", "PEPAR1, PEPAR2"],
      ["Foreign born", "1 if naturalised citizen or non-citizen", "PRCITSHP"],
      ["Disability", "1 if any of six functional limitations", "PRDISFLG"],
      ["Metro, region", "metropolitan residence; Census region (Northeast base)", "GTMETSTA, GEREG"],
      ["Hourly wage", "wage and salary income / (weeks x usual hours), 2025 dollars", "WSAL_VAL, WKSWORK, HRSWK"],
      ["Part time", "1 if usual hours < 35", "HRSWK"],
      ["Occupation, industry", "major group of the longest job last year", "WEMOCG, WEMIND"],
      ["Other household income", "household income minus own earnings, $1000 (2025), log(1 + x)", "HTOTVAL, PEARNVAL"],
      ["Imputed", "earnings, hours or weeks allocated or full-record imputed", "I_ERNVAL, I_WSVAL, I_HRSWK, I_WKSWK"],
      ["Weight", "ASEC person supplement weight", "MARSUPWT"]]
B.table(VD, "Variable definitions.", "tab_vars", col_widths=[1.5, 3.5, 1.9], align=["L", "L", "L"], font_size=9)
B.section("Descriptive statistics")
d1 = T["summary_lfp_sample"]; d2 = T["summary_wage_sample"]
rows = [["Variable", "All", "Men", "Women"]]
for r in d1.itertuples():
    fm = (lambda x: f"{x:.2f}") if r.Variable in ("Age (years)", "Years of schooling", "Own children under 6", "Own children 6-17") else (lambda x: f"{100 * x:.1f}%")
    rows.append([r.Variable, fm(r[2]), fm(r[3]), fm(r[4])])
B.p(f"Table 3.4 reports weighted means for the LFP sample. {pc(R['lfp_rate_men'])} of men and {pc(R['lfp_rate_women'])} of "
    "women aged 25-64 are in the labour force. Women are more likely than men to hold a bachelor's or advanced degree, "
    "which matters for the decompositions below.")
B.table(rows, "Weighted means, LFP sample (civilians aged 25-64).", "tab_desc1", col_widths=[3, 1, 1, 1])
rows = [["Variable", "All", "Men", "Women"]]
for r in d2.itertuples():
    if r.Variable.startswith("Real hourly") or r.Variable.startswith("Annual"):
        fm = lambda x: f"{x:,.2f}"
    elif r.Variable in ("Log real hourly wage", "Usual weekly hours", "Weeks worked", "Years of schooling", "Potential experience (years)"):
        fm = lambda x: f"{x:.2f}"
    else:
        fm = lambda x: f"{100 * x:.1f}%"
    rows.append([r.Variable, fm(r[2]), fm(r[3]), fm(r[4])])
B.p(f"In the wage sample (Table 3.5) men earn on average ${R['mean_wage_men']:.2f} per hour and women ${R['mean_wage_women']:.2f} "
    f"(2025 dollars); the raw gap in mean log wages is {lp(R['raw_gap_log'])} log points. Women work fewer hours and are "
    "more often part time.")
B.table(rows, "Weighted means, wage sample (wage and salary workers aged 25-64).", "tab_desc2", col_widths=[3, 1, 1, 1])
B.section("Patterns in the data")
B.p("Figure 3.1 shows the familiar inverted-U profile of participation over age. Men's participation is above women's at "
    "every age, and the gap is widest in the late twenties to early forties, the main child-rearing years.")
B.figure(fig("fig01_lfp_by_age_sex"), "Labour-force participation by five-year age group and sex (weighted, ASEC 2019-2026 pooled).", "fig_age", width=0.82)
B.p(f"Figure 3.2 tracks participation and unemployment across the eight survey years. Unemployment peaked in the {int(peak_u.YEAR)} "
    f"survey at {pc(peak_u.rate)} for {'women' if peak_u.female == 1 else 'men'}, reflecting the pandemic recession in the March "
    f"reference week, while participation dipped and then recovered. Women's participation was {pc(ly(1, Y0))} in {Y0} and "
    f"{pc(ly(1, Y1))} in {Y1}; men's was {pc(ly(0, Y0))} and {pc(ly(0, Y1))}.")
B.figure(fig("fig02_lfp_unemp_by_year"), "Labour-force participation and unemployment rate by survey year and sex, ages 25-64.", "fig_year")
B.p("Participation rises steeply with education for both sexes (Figure 3.3), and the gender gap is far smaller among "
    "graduates than among people without a high-school diploma. Figure 3.4 shows the role of young children: fathers of young "
    "children participate more than other men in every marital group, while married and never-married mothers participate "
    "less the more young children they have, most clearly with two or more.")
B.figure(fig("fig03_lfp_by_educ_sex"), "Labour-force participation by education and sex.", "fig_educ", width=0.86)
B.figure(fig("fig04_lfp_by_children"), "Labour-force participation by number of own children under 6, marital status and sex.", "fig_kids")
B.p("The wage distributions of men and women (Figure 3.5) overlap heavily, but women's is shifted to the left, and the "
    "distance between them is larger in the upper half. Age-earnings profiles (Figure 3.6) are concave for all groups. "
    "The gender gap is already visible at ages 25-29 and widens with age; after about age 40 it is larger among workers "
    "with a bachelor's degree than among those without.")
B.figure(fig("fig05_wage_density"), "Kernel density of log real hourly wages by sex (weighted).", "fig_dens", width=0.82)
B.figure(fig("fig06_age_earnings"), "Age-earnings profiles: geometric mean real hourly wage by age, sex and degree (3-year moving average).", "fig_ae", width=0.82)
B.p(f"The correlation matrix (Figure 3.7) shows no strong linear dependence among the regressors; the largest variance "
    f"inflation factor in the participation model is {R['max_vif']:.2f}, far below the usual threshold of 10.")
B.figure(fig("fig07_correlation"), "Correlation matrix of the main variables, LFP sample.", "fig_corr", width=0.7)

# ================================================================================================ Chapter 4
B.chapter("Methodology")
B.section("Overview")
B.p("The analysis proceeds in five steps: (1) bivariate tests; (2) binary-choice models of participation, estimated "
    "separately for men and women, with average marginal effects; (3) Mincer wage equations, with and without a Heckman "
    "selection correction; (4) Oaxaca-Blinder decompositions of the mean gender wage gap; and (5) distributional "
    "analysis with RIF decompositions and quantile regressions. All models are estimated in Python with statsmodels " +
    c("statsmodels") + " in a Kaggle notebook.")
B.section("Binary-choice models of participation")
B.p("Let y<sub>i</sub> = 1 if person i is in the labour force. The probit model assumes a latent index y<sub>i</sub>* = "
    "x<sub>i</sub>'β + ε<sub>i</sub> with ε<sub>i</sub> ~ N(0, 1) and y<sub>i</sub> = 1 if y<sub>i</sub>* > 0, so that")
B.equation(r"P(y_i=1\mid x_i)=\Phi(x_i'\beta)", "eq_probit")
B.p("where Φ is the standard normal distribution function. The logit model replaces Φ with the logistic function Λ(z) = "
    "e<sup>z</sup>/(1 + e<sup>z</sup>), and the linear probability model (LPM) estimates P(y = 1|x) = x'β by weighted least "
    "squares. Coefficients are estimated by weighted (pseudo) maximum likelihood with the ASEC weights, and standard errors "
    "are clustered by household " + c("wooldridge", "cameron") + ". The regressors are age and its square, education, race and "
    "ethnicity, marital status, the numbers of own children under 6 and aged 6-17, nativity, disability, metro residence, "
    "region and survey-year dummies.")
B.p("Because probit coefficients have no direct quantitative meaning, we report average marginal effects. For a continuous "
    "regressor x<sub>k</sub> the AME is the weighted average of the derivative; for a dummy it is the average discrete "
    "change in the predicted probability:")
B.equation(r"AME_k=\frac{\sum_i w_i\,\phi(x_i'\beta)\,\beta_k}{\sum_i w_i},\qquad AME_d=\frac{\sum_i w_i\,[\Phi(x_{i}'\beta\mid d=1)-\Phi(x_{i}'\beta\mid d=0)]}{\sum_i w_i}", "eq_ame")
B.p("For age, which enters with a square, the derivative includes both terms. Standard errors of AMEs come from the delta "
    "method, using a numerical Jacobian of the AMEs with respect to β and the clustered covariance matrix. Model fit is "
    "assessed with the likelihood-ratio test against a constant-only model, McFadden's pseudo-R², the area under the ROC "
    "curve, classification tables and the Hosmer-Lemeshow test " + c("hosmer") + ". The year-specific participation gap of "
    "parents of young children is estimated with an LPM in which a dummy for having a child under 6 is interacted with every "
    "survey year.")
B.section("Mincer wage equations")
B.p("The basic Mincer equation for the log real hourly wage of worker i is")
B.equation(r"\ln w_i=\beta_0+\beta_1 S_i+\beta_2 X_i+\beta_3 X_i^2+z_i'\delta+u_i", "eq_mincer")
B.p("where S is years of schooling, X potential experience and z further controls. We estimate four nested specifications: "
    "M1 with schooling, experience and year dummies; M2 adding the female dummy and demographic controls (race, marital "
    "status, children, nativity, metro, region); M3 adding part-time work and occupation and industry dummies; and M4 "
    "replacing regions by state fixed effects. Models are estimated by WLS with standard errors clustered by state. A version "
    "with education dummies estimates degree premiums, and M2 is re-estimated by year and sex to trace the return to "
    "schooling over time.")
B.section("Heckman selection correction")
B.p("Wages are observed only for people who worked for wages in the previous year. Following Heckman " + c("heckman79") +
    ", the selection equation is a probit s<sub>i</sub> = 1[z<sub>i</sub>'γ + v<sub>i</sub> > 0] estimated on all civilians "
    "aged 25-64 who were not self-employed, and the outcome equation becomes")
B.equation(r"E[\ln w_i\mid s_i=1]=x_i'\beta+\beta_\lambda\,\lambda(z_i'\gamma),\qquad \lambda(c)=\frac{\phi(c)}{\Phi(c)},\qquad \beta_\lambda=\rho\sigma", "eq_heck")
B.p("The exclusion restrictions are the numbers of young and school-age children, marital status and log other household "
    "income, which shift the reservation wage but are assumed not to affect the wage offer. Because marriage may itself "
    "affect wages, a second variant (B) keeps marital status in both equations. Standard errors come from 100 bootstrap "
    "replications that resample households and repeat both steps " + c("efron") + ".")
B.section("Oaxaca-Blinder decomposition")
B.p("Let A denote men and B women, with wage equations ln w<sub>g</sub> = X<sub>g</sub>'β<sub>g</sub> + u<sub>g</sub>. With a "
    "reference coefficient vector β*, the mean gap decomposes as " + c("oaxaca", "blinder", "jann"))
B.equation(r"\overline{\ln w}_A-\overline{\ln w}_B=(\bar X_A-\bar X_B)'\beta^*+[\bar X_A'(\beta_A-\beta^*)+\bar X_B'(\beta^*-\beta_B)]=E+U", "eq_ob")
B.p("where E is the explained part (differences in characteristics valued at the reference coefficients) and U the "
    "unexplained part (differences in coefficients).")
B.p("Our main reference is the pooled model of Neumark " + c("neumark") + " and Jann " + c("jann") + ", estimated on both groups "
    "with a group dummy; male coefficients (Blinder), female coefficients (Oaxaca), equal weights (Reimers " + c("reimers") +
    ") and employment-share weights (Cotton " + c("cotton") + ") are reported as sensitivity checks. The explained part is "
    "split into groups of variables (education, experience, race, family, location, year, part-time work, occupation, "
    "industry). We report only the aggregate unexplained part, because its detailed split depends on the arbitrary choice of "
    "base categories " + c("flf11") + ". Three specifications are decomposed: S1 human capital, S2 adding demographics and S3 "
    "adding part-time work, occupation and industry. Standard errors come from 200 bootstrap replications stratified by sex.")
B.section("Distributional analysis")
B.p("For the τ-th quantile q<sub>τ</sub> of log wages, the recentred influence function is " + c("ffl09"))
B.equation(r"RIF(\ln w;q_\tau)=q_\tau+\frac{\tau-\mathbf{1}[\ln w\leq q_\tau]}{f(q_\tau)}", "eq_rif")
B.p("where f is the density, estimated with a weighted Gaussian kernel. Because the mean of the RIF equals q<sub>τ</sub>, a "
    "regression of the RIF on X can be decomposed exactly like a mean regression, giving explained and unexplained parts of "
    "the gender gap at τ = 0.10, 0.25, 0.50, 0.75 and 0.90 (male coefficients as reference). Standard errors use an "
    "m-out-of-n bootstrap. We also estimate conditional quantile regressions " + c("koenker") + " of log wages on the female "
    f"dummy and the S3 controls on a random subsample of {n0(R['qr_n'])} workers.")
B.section("Robustness")
B.p("The robustness checks vary (i) weights (unweighted estimates), (ii) samples (prime-age 25-54, full-time full-year "
    "workers, excluding income years 2020-2021, never-married childless workers, graduates and non-graduates), (iii) the "
    "treatment of imputed earnings, (iv) the dependent variable (log annual earnings with log hours and weeks as controls), "
    "(v) fixed effects (state) and (vi) the participation model (probit, logit, LPM, unweighted, prime age, state fixed "
    "effects with state-clustered errors).")

# ================================================================================================ Chapter 5
B.chapter("Results")
B.section("Bivariate tests")
chi = T["chi_square_tests"]
rows = [["Sex", "Variable", "χ²", "df", "p-value", "Cramér's V"]]
for r in chi.itertuples():
    rows.append([r.Sex, r.Variable, f"{r.chi2:,.1f}", int(r.df), fp(r.p).replace("p ", "").replace("= ", ""), f3(r[6])])
cv = chi.set_index(["Sex", "Variable"])["Cramers V"]
top = {sx: chi[chi.Sex == sx].sort_values("Cramers V", ascending=False).Variable.iloc[:2].str.lower().tolist() for sx in ("Men", "Women")}
B.p("Chi-square tests (Table 5.1) reject independence between participation and every grouping variable for both sexes. "
    "With samples this large even small differences are significant, so Cramér's V is the more useful measure of strength. "
    f"The strongest associations are with {top['Men'][0]} and {top['Men'][1]} for men and with {top['Women'][0]} and "
    f"{top['Women'][1]} for women. Young children are more clearly associated with men's participation (V = "
    f"{cv[('Men', 'Children under 6')]:.3f}) than with women's (V = {cv[('Women', 'Children under 6')]:.3f}) in the raw data, "
    "where the comparison is confounded by age, education and marital status, which differ between parents of young "
    "children and other adults; the multivariate models below separate these influences.")
B.table(rows, "Chi-square tests of independence between participation and group variables.", "tab_chi", col_widths=[0.8, 1.6, 1.1, 0.5, 1, 1])
wt = T["wage_tests"]
B.p(f"A Welch t-test confirms that mean log wages differ between men and women (t = {wt.Statistic.iloc[0]:.1f}, "
    f"{fp(wt.p.iloc[0])}), and a Mann-Whitney test on random subsamples of 50,000 per group gives the same conclusion for "
    f"the whole distribution ({fp(wt.p.iloc[1])}).")
B.section("Determinants of labour-force participation")
B.p("Table 5.2 reports the probit AMEs for men and women; Table 5.3 summarises model fit. Logit and LPM estimates are almost "
    "identical and are given in Appendix A.")
SHOW = ["age", "lt_hs", "some_col", "assoc", "ba", "adv", "nh_black", "hisp", "nh_asian", "married", "prev_married", "kids_u6",
        "kids_6_17", "foreign_born", "disabled", "metro"]
rows = [["Variable", "Men AME", "(SE)", "Women AME", "(SE)"]]
for v in SHOW:
    a, b = ame("Men", v), ame("Women", v)
    rows.append([LABEL[v], f"{sgn(a.AME)}{stars(a.p)}", f"({a.SE:.3f})", f"{sgn(b.AME)}{stars(b.p)}", f"({b.SE:.3f})"])
rows.append(["Observations", n0(fit("Men", "probit", "N")), "", n0(fit("Women", "probit", "N")), ""])
B.table(rows, "Probit average marginal effects on labour-force participation (weighted; household-clustered delta-method SEs; region and year dummies included). *** p<0.01, ** p<0.05, * p<0.1.",
        "tab_ame", col_widths=[2.6, 1, 0.9, 1, 0.9])
km, kw = ame("Men", "kids_u6"), ame("Women", "kids_u6")
B.p(f"<b>Gender and children.</b> In the pooled probit, women are {lp(-R['ame_female_pooled'])} percentage points less likely "
    f"to participate than men with the same characteristics ({fp(R['ame_female_pooled_p'])}). The difference is concentrated "
    f"among parents of young children: each child under six lowers a woman's participation probability by {lp(-kw.AME)} "
    f"points ({fp(kw.p)}), whereas for men the effect is {pp(km.AME)} ({fp(km.p)}). School-age children have smaller effects "
    f"({pp(ame('Women', 'kids_6_17').AME)} for women, {pp(ame('Men', 'kids_6_17').AME)} for men). The pooled LPM with "
    f"interactions gives a female-by-young-children interaction of {pp(R['lpm_fem_ku6'])} ({fp(R['lpm_fem_ku6_p'])}). This is "
    "the participation counterpart of the 'child penalty' of Kleven et al. " + c("kleven") + ".")
B.p(f"<b>Marriage.</b> Marriage raises men's participation ({pp(ame('Men', 'married').AME)}) but "
    f"{'lowers' if ame('Women', 'married').AME < 0 else 'raises'} women's ({pp(ame('Women', 'married').AME)}), the classic "
    "specialisation pattern: a spouse's earnings raise the reservation wage of the partner who specialises in home "
    "production, more often the wife, while married men face stronger incentives to stay in paid work.")
B.p(f"<b>Education.</b> Relative to high-school graduates, a bachelor's degree raises participation by {lp(R['ame_ba_women'])} "
    f"points for women and {lp(R['ame_ba_men'])} for men, and an advanced degree by {lp(R['ame_adv_women'])} and "
    f"{lp(R['ame_adv_men'])}. Not finishing high school lowers it by {lp(-R['ame_lt_hs_women'])} and {lp(-R['ame_lt_hs_men'])} "
    "points. Education matters about twice as much for women, in line with its larger effect on women's market wage "
    "relative to their value of home time.")
B.p(f"<b>Other factors.</b> Disability is the single largest negative factor ({pp(R['ame_disabled_men'])} for men, "
    f"{pp(R['ame_disabled_women'])} for women). Foreign-born women participate less than native-born women "
    f"({pp(R['ame_foreign_born_women'])}), while foreign-born men participate "
    f"{'about as much as' if R['ame_foreign_born_men_p'] > 0.05 else ('more than' if R['ame_foreign_born_men'] > 0 else 'less than')} "
    f"native men ({pp(R['ame_foreign_born_men'])}).")
rows = [["Statistic", "Men probit", "Men logit", "Women probit", "Women logit"]]
for col, lab, fm in [("N", "Observations", n0), ("Weighted LR chi2", "LR χ² (weighted)", lambda x: f"{x:,.0f}"),
                     ("McFadden pseudo R2", "McFadden pseudo-R²", f3), ("AUC", "AUC", f3),
                     ("Correctly classified (0.5)", "Correctly classified (cut-off 0.5)", pc), ("Sensitivity", "Sensitivity", pc),
                     ("Specificity", "Specificity", pc), ("Hosmer-Lemeshow", "Hosmer-Lemeshow χ²(8)", lambda x: f"{x:,.1f}"),
                     ("HL p", "Hosmer-Lemeshow p-value", lambda x: fp(x).replace("p ", "").replace("= ", ""))]:
    rows.append([lab] + [fm(fit(s, m, col)) for s in ("Men", "Women") for m in ("probit", "logit")])
B.table(rows, "Goodness of fit of the participation models.", "tab_fit", col_widths=[2.4, 1, 1, 1, 1])
B.p(f"All models are jointly highly significant. The AUC of {f3(fit('Women', 'probit', 'AUC'))} for women and "
    f"{f3(fit('Men', 'probit', 'AUC'))} for men indicates good discrimination (Figure 5.2). The Hosmer-Lemeshow test rejects "
    "perfect calibration, which is expected with tens of thousands of observations where even tiny deviations are "
    "significant. Specificity is low because most people participate, so a 0.5 cut-off classifies almost everyone as "
    "participating.")
B.figure(fig("fig08_lfp_ame"), "Probit average marginal effects on participation for men and women with 95% confidence intervals.", "fig_ame", width=0.82)
B.figure(fig("fig09_roc"), "ROC curves of the probit participation models.", "fig_roc", width=0.52)
B.section("Young children and participation across the pandemic")
w19, w21, wl = u6w.loc[Y0, "Effect"], u6w.loc[2021, "Effect"], u6w.loc[Y1, "Effect"]
wmin_y, wmax_y = u6w.Effect.idxmin(), u6w.Effect.idxmax()
B.p(f"Figure 5.3 plots, for each survey year, the participation gap between parents with and without a child under six, "
    f"holding the other characteristics constant. For mothers the gap is large in every year, between {lp(-u6w.Effect.max())} "
    f"({wmax_y}) and {lp(-u6w.Effect.min())} percentage points ({wmin_y}); it was {lp(-w19)} points in {Y0}, {lp(-w21)} in 2021 "
    f"and {lp(-wl)} in {Y1}. For fathers it is close to zero or positive throughout (between {pp(u6m.Effect.min())} and "
    f"{pp(u6m.Effect.max())}). "
    + ("The mothers' gap in 2021 is larger than before the pandemic, consistent with the child-care shock emphasised by Alon et al. "
       + c("alon") + ", " if w21 < w19 else "The 2021 gap is not larger than before the pandemic, in line with Goldin's " + c("goldin22") +
       " finding that the pandemic's effect on mothers' participation was smaller than feared, ")
    + ("and the gap in the latest survey is wider than in 2019." if wl < w19 else "and by the latest survey the gap is no wider than in 2019."))
B.figure(fig("fig10_child_effect_by_year"), "Participation gap of parents with a child under 6 by survey year (LPM coefficients with 95% CI).", "fig_u6", width=0.82)
B.section("Wage equations and returns to schooling")
MODS = ["M1 Mincer", "M2 + female, demographics", "M3 + hours, occupation, industry", "M4 M3 + state FE", "M3 Men", "M3 Women"]
VARS = ["yrs_school", "pexp", "pexp2", "female", "part_time", "married", "kids_u6", "nh_black", "hisp", "foreign_born"]
rows = [["Variable", "M1", "M2", "M3", "M4", "M3 men", "M3 women"]]
for v in VARS:
    row = [LABEL[v]]
    for m in MODS:
        t_ = T["wage_models"]; r = t_[(t_.Model == m) & (t_.Variable == v)]
        row.append("" if r.empty else f"{sgn(r.Coef.iloc[0])}{stars(r.p.iloc[0])}<br/>({r.SE.iloc[0]:.3f})")
    rows.append(row)
rows.append(["Occupation and industry FE", "no", "no", "yes", "yes", "yes", "yes"])
rows.append(["State FE", "no", "no", "no", "yes", "no", "no"])
rows.append(["Observations"] + [n0(wm(m, "N")) for m in MODS])
rows.append(["R²"] + [f3(wm(m, "R2")) for m in MODS])
B.p("Table 5.4 reports the Mincer equations. The dependent variable is the log real hourly wage, so coefficients times 100 "
    "are approximately percentage effects.")
B.table(rows, "Mincer wage equations (WLS; state-clustered SEs in parentheses; year dummies, and in M2-M4 race, marital, children, nativity, metro and region controls, included).",
        "tab_wage", col_widths=[2.2, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9], font_size=8.6)
B.p(f"<b>Schooling.</b> A year of schooling raises the hourly wage by {pc(R['ret_school_m1'])} in M1 and {pc(R['ret_school_m2'])} "
    f"with demographic controls (M2), within the 7-10% range reported by Card " + c("card") + ". Adding occupation and "
    f"industry lowers it to {pc(R['ret_school_m3'])} (M3), because part of the return to schooling works through access to "
    f"better-paid occupations. The degree specification gives a bachelor's premium of {lp(R['ba_premium'])} log points and an "
    f"advanced-degree premium of {lp(R['adv_premium'])} log points over high-school graduates (Appendix Table A.3).")
B.p(f"<b>Experience.</b> The experience coefficients (M2: {sgn(R['pexp_m2'], 4)} and {sgn(R['pexp2_m2'], 4)} on X²/100) imply a "
    f"concave profile that peaks after about {R['exp_peak_m2']:.0f} years of potential experience, so wages rise steeply early "
    "in a career and flatten later, as human-capital theory predicts.")
B.p(f"<b>Gender.</b> Conditional on schooling, experience and demographics, women earn {lp(-R['female_m2'])} log points less "
    f"than men (M2). Adding hours, occupation and industry reduces this to {lp(-R['female_m3'])} log points (M3), and state "
    f"fixed effects leave it at {lp(-R['female_m4'])} (M4). Separate equations show a higher return to schooling for women than "
    "for men, and a larger negative effect of part-time work for men.")
ry_m = RY[RY.Group == "Men"]; ry_w = RY[RY.Group == "Women"]; ry_a = RY[RY.Group == "Adjusted gap (M3)"]; ry_r = RY[RY.Group == "Raw gap"]
iy0, iy1 = ry_a["Income year"].min(), ry_a["Income year"].max()
a0, a1 = ry_a.set_index("Income year").Return[iy0], ry_a.set_index("Income year").Return[iy1]
r0, r1 = ry_r.set_index("Income year").Return[iy0], ry_r.set_index("Income year").Return[iy1]
rmin_y = int(ry_r.set_index("Income year").Return.idxmin())
B.p(f"Figure 5.4 shows the estimates by income year. The return to schooling is stable, between {pc(ry_m.Return.min())} and "
    f"{pc(ry_m.Return.max())} for men and between {pc(ry_w.Return.min())} and {pc(ry_w.Return.max())} for women. The adjusted "
    f"(M3) gender gap {'narrowed' if a1 < a0 else 'widened'} from {lp(a0)} log points in {iy0} to {lp(a1)} in {iy1}. The raw gap "
    f"was {lp(r0)} in {iy0}, reached its lowest value ({lp(ry_r.Return.min())}) in {rmin_y} and was {lp(r1)} in {iy1}; part of "
    "the dip in 2020-2021 reflects the composition of employment, as low-wage workers, disproportionately women, lost jobs "
    "during the pandemic " + c("albanesi") + ".")
B.figure(fig("fig11_returns_gap_by_year"), "Return to schooling by sex, and raw and adjusted gender wage gaps, by income year.", "fig_ret")
B.section("Selection into wage work")
rows = [["", "Men OLS", "Men Heckman", "Women OLS", "Women Heckman"]]
for v in ["yrs_school", "pexp", "pexp2", "nh_black", "hisp", "foreign_born"]:
    row = [LABEL[v]]
    for sx in ("Men", "Women"):
        row += [f"{sgn(heck(sx, v, 'OLS (selected)'))}<br/>({heck(sx, v, 'OLS SE'):.3f})",
                f"{sgn(heck(sx, v))}{stars(heck(sx, v, 'p'))}<br/>({heck(sx, v, 'Bootstrap SE'):.3f})"]
    rows.append(row)
rows.append(["Inverse Mills ratio (λ)", "", f"{sgn(heck('Men', 'imr'))}{stars(heck('Men', 'imr', 'p'))}<br/>({heck('Men', 'imr', 'Bootstrap SE'):.3f})",
             "", f"{sgn(heck('Women', 'imr'))}{stars(heck('Women', 'imr', 'p'))}<br/>({heck('Women', 'imr', 'Bootstrap SE'):.3f})"])
rows.append(["ρ", "", sgn(heck("Men", "rho")), "", sgn(heck("Women", "rho"))])
rows.append(["Selection rate", "", pc(heck("Men", "selection rate")), "", pc(heck("Women", "selection rate"))])
for v, lab in [("kids_u6", "Selection: children under 6"), ("kids_6_17", "Selection: children 6-17"), ("married", "Selection: married"),
               ("ln_othinc", "Selection: log other income")]:
    rows.append([lab, "", f"{sgn(heck('Men', 'selection: ' + v))}{stars(heck('Men', 'selection: ' + v, 'p'))}", "",
                 f"{sgn(heck('Women', 'selection: ' + v))}{stars(heck('Women', 'selection: ' + v, 'p'))}"])
rows.append(["Variant B (marital status in both equations): return", "", sgn(R["heckB_ret_men"]), "", sgn(R["heckB_ret_women"])])
rows.append(["Variant B: ρ", "", sgn(R["heckB_rho_men"]), "", sgn(R["heckB_rho_women"])])
B.p("Table 5.5 compares OLS on the selected sample with the Heckman two-step estimates (unweighted, with year, region and "
    "metro controls).")
B.table(rows, "Heckman two-step selection model (household-bootstrap SEs, 100 replications) and OLS on workers.", "tab_heck",
        col_widths=[2.4, 1, 1.1, 1, 1.1], font_size=8.8)
B.p(f"The exclusion restrictions are strong in the selection equation: young children lower women's probability of wage "
    f"work sharply ({sgn(heck('Women', 'selection: kids_u6'))} on the probit index) and other household income lowers it for "
    f"both sexes. For women the inverse Mills ratio is {'positive' if R['heck_imr_women'] > 0 else 'negative'} and significant "
    f"({sgn(R['heck_imr_women'])}, ρ = {sgn(R['heck_rho_women'], 2)}), and it stays {'positive' if R['heckB_rho_women'] > 0 else 'negative'} "
    f"in variant B (ρ = {sgn(R['heckB_rho_women'], 2)}). "
    + ("Women who work for pay therefore have higher unobserved wage potential than women who do not, the positive selection "
       "described by Mulligan and Rubinstein " + c("mulligan") + ". " if R["heck_rho_women"] > 0 and R["heckB_rho_women"] > 0 else "")
    + f"Correcting for it changes women's return to schooling from {pc(R['ols_ret_women'])} (OLS) to {pc(R['heck_ret_women'])}. "
    + (f"For men the sign of ρ depends on the exclusion restrictions ({sgn(R['heck_rho_men'], 2)} in the main specification, "
       f"{sgn(R['heckB_rho_men'], 2)} in variant B), so the men's correction is not robust; with a selection rate of "
       f"{pc(R['heck_selrate_men'], 0)} it matters less in any case. "
       if (R["heck_rho_men"] > 0) != (R["heckB_rho_men"] > 0) else
       f"For men ρ is {sgn(R['heck_rho_men'], 2)} (variant B: {sgn(R['heckB_rho_men'], 2)}). ")
    + ("The men's two-step estimate of ρ even falls outside the admissible range [−1, 1], which can happen because ρ is "
       "computed from separately estimated quantities. " if abs(R["heck_rho_men"]) > 1 else "")
    + "Values of ρ close to ±1 indicate that the correction leans heavily on functional form, so these estimates are best "
      "read as a sensitivity check rather than precise causal parameters.")
B.section("Oaxaca-Blinder decomposition of the gender wage gap")
rows = [["Component", "S1 human capital", "S2 + demographics", "S3 + hours, occupation, industry"]]
for comp, lab in [("gap", "Total gap (men − women)"), ("explained", "Explained"), ("unexplained", "Unexplained")]:
    row = [lab]
    for sp in (S1, S2, S3):
        row.append(f"{sgn(ob(sp, comp), 4)}{stars(ob(sp, comp, 'p'))}<br/>({ob(sp, comp, 'Bootstrap SE'):.4f}) [{pc(ob(sp, comp, 'Share of gap'), 0)}]")
    rows.append(row)
B.p("Table 5.6 reports the decomposition of the mean gap in log hourly wages for the three specifications, and Figure 5.5 "
    "shows the components and the detailed explained part of S3.")
B.table(rows, "Oaxaca-Blinder decomposition of the gender gap in log hourly wages (pooled reference; bootstrap SEs in parentheses, share of the gap in brackets).",
        "tab_ob", col_widths=[1.7, 1.5, 1.5, 1.9])
B.p(f"The total gap is {lp(R['ob_gap'])} log points. With human-capital variables only (S1), the explained part is "
    f"{'negative' if R['ob_expl_s1'] < 0 else 'positive'} ({lp(R['ob_expl_s1'])} log points): because women are now better "
    f"educated than men, their characteristics predict higher, not lower, wages, and the unexplained part ({lp(R['ob_unexpl_s1'])}) "
    f"exceeds the raw gap. Demographic controls change little (S2). Adding hours, occupation and industry (S3) raises the "
    f"explained part to {lp(R['ob_expl_s3'])} log points; the unexplained part falls to {lp(R['ob_unexpl_s3'])} log points "
    f"({pc(R['ob_unexpl_share_s3'], 0)} of the gap), still large and highly significant.")
d3 = T["oaxaca_detailed"]; d3 = d3[d3.Specification == S3].sort_values("Explained contribution", ascending=False)
rows = [["Group of variables", "Contribution (log points)", "Bootstrap SE", "Share of gap"]]
for r in d3.itertuples():
    rows.append([r.Group, sgn(r[3], 4), f"{r[4]:.4f}", pc(r[5])])
B.table(rows, "Detailed explained part of the gap, specification S3.", "tab_obd", col_widths=[2.6, 1.5, 1.2, 1.2])
B.p(f"In the detailed split (Table 5.7), industry ({lp(obd(S3, 'Industry'))} log points) and part-time work "
    f"({lp(obd(S3, 'Part-time work'))}) widen the gap, because women work more often in lower-paying industries and part time, "
    f"while education narrows it ({lp(obd(S3, 'Education'))}). With 22 broad groups, occupation adds only "
    f"{lp(obd(S3, 'Occupation'))} log points; finer occupational detail, which the public files do not allow us to use "
    "consistently across years, typically explains more " + c("blaukahn17") + ".")
B.figure(fig("fig12_oaxaca"), "Oaxaca-Blinder decomposition: explained and unexplained gap by specification, and detailed explained contributions in S3 (95% CI).", "fig_ob")
alt = T["oaxaca_reference_sensitivity"]
rows = [["Reference coefficients", "Explained", "Unexplained", "Unexplained share"]]
for r in alt.itertuples():
    rows.append([r.Reference, sgn(r.Explained, 4), sgn(r.Unexplained, 4), pc(r[5])])
B.p(f"The unexplained share is not sensitive to the choice of reference coefficients (Table 5.8): it ranges from "
    f"{pc(alt['Unexplained share'].min(), 0)} to {pc(alt['Unexplained share'].max(), 0)}. Decomposing each income year "
    f"separately (Figure 5.6), the total gap ranges from {lp(OBY.Gap.min())} to {lp(OBY.Gap.max())} log points and the "
    f"unexplained part from {lp(OBY.Unexplained.min())} to {lp(OBY.Unexplained.max())}.")
B.table(rows, "Sensitivity of the S3 decomposition to the reference coefficients.", "tab_obref", col_widths=[2.6, 1.2, 1.2, 1.3])
B.figure(fig("fig13_oaxaca_by_year"), "Oaxaca-Blinder decomposition (S3) by income year.", "fig_oby", width=0.8)
B.section("The gap across the wage distribution")
rows = [["Quantile", "Gap", "Explained", "Unexplained"]]
for r in RIF.itertuples():
    rows.append([f"{r.Quantile:.2f}", f"{sgn(r.Gap, 4)} ({r[3]:.4f})", f"{sgn(r.Explained, 4)} ({r[5]:.4f})", f"{sgn(r.Unexplained, 4)} ({r[7]:.4f})"])
B.p("Table 5.9 and the left panel of Figure 5.7 report the RIF decompositions at five quantiles; the right panel shows the "
    "female coefficient from conditional quantile regressions with the S3 controls.")
B.table(rows, "RIF-Oaxaca decomposition of the gender gap at quantiles of log hourly wages (S3; male reference; bootstrap SEs).",
        "tab_rif", col_widths=[1, 1.7, 1.7, 1.7])
B.p(f"The raw gap widens from {lp(R['rif_gap_q10'])} log points at the 10th percentile to {lp(R['rif_gap_q50'])} at the "
    f"median and {lp(R['rif_gap_q90'])} at the 90th. The unexplained part rises even faster, from {lp(R['rif_unexpl_q10'])} to "
    f"{lp(R['rif_unexpl_q90'])} log points, while the explained part is largest at the bottom, where differences in "
    "part-time work and industry matter most. The conditional quantile regressions tell the same story: the female "
    f"coefficient grows in magnitude from {sgn(R['qr_female_q10'])} at the 10th percentile to {sgn(R['qr_female_q50'])} at the "
    f"median and {sgn(R['qr_female_q90'])} at the 90th (OLS: {sgn(R['qr_female_ols'])}). This is the glass-ceiling pattern "
    "found by Albrecht et al. " + c("albrecht") + ": women's pay disadvantage relative to similar men is largest among the "
    "highest earners.")
B.figure(fig("fig14_distribution"), "Left: RIF decomposition of the gender gap across quantiles. Right: female coefficient from conditional quantile regressions with 95% CI, and OLS.", "fig_dist")
B.section("Robustness checks")
rows = [["Check", "Female coefficient", "SE", "N"]]
for chk, r in ROB.iterrows():
    rows.append([chk, f"{sgn(r['Female coef'], 4)}", f"{r.SE:.4f}", n0(r.N)])
B.p("Table 5.10 and Figure 5.8 show the adjusted gender gap (the female coefficient of M3) under eleven alternative "
    "choices.")
B.table(rows, "Robustness of the adjusted gender wage gap (female coefficient in M3).", "tab_rob", col_widths=[3.4, 1.3, 1, 1.1])
B.p(f"The adjusted gap is negative and highly significant in every case, ranging from {sgn(R['rob_female_max'])} to "
    f"{sgn(R['rob_female_min'])}. Dropping imputed records "
    f"{'widens' if ROB.loc['Drop imputed earnings/hours', 'Female coef'] < ROB.iloc[0]['Female coef'] else 'narrows'} the gap "
    f"to {sgn(ROB.loc['Drop imputed earnings/hours', 'Female coef'])}, "
    + ("consistent with the attenuation from imputation described by Hirsch and Schumacher " + c("hirsch") + ". "
       if ROB.loc["Drop imputed earnings/hours", "Female coef"] < ROB.iloc[0]["Female coef"] else "so imputation does not attenuate the estimate here. ")
    + f"The gap is smallest among never-married workers without children ({sgn(R['rob_never_married'])}), which points to the "
      f"role of family responsibilities, and {'smaller' if R['rob_ba'] > R['rob_noba'] else 'larger'} among graduates "
      f"({sgn(R['rob_ba'])}) than among non-graduates ({sgn(R['rob_noba'])}) at the mean.")
B.figure(fig("fig15_robustness_gap"), "Adjusted gender wage gap under alternative specifications and samples (95% CI); dashed line = baseline.", "fig_rob", width=0.86)
rl = T["robustness_lfp"]
B.p(f"For participation, Appendix Table A.2 compares the AMEs of the key variables across probit, logit, LPM, unweighted, "
    f"prime-age and state fixed-effects models. The mothers' young-children effect ranges from {pp(rl[rl.Sex == 'Women'].kids_u6.max())} "
    f"to {pp(rl[rl.Sex == 'Women'].kids_u6.min())} and the women's bachelor's effect from {pp(rl[rl.Sex == 'Women'].ba.min())} to "
    f"{pp(rl[rl.Sex == 'Women'].ba.max())}, so the conclusions do not depend on the model.")
B.section("Summary of hypothesis tests")
rows = [["Hypothesis", "Estimate", "p-value", "Result"]]
for h, r in HYP.iterrows():
    rows.append([f"{h}: {r['Statement']}", sgn(r.Estimate, 4), fp(r.p).replace("p ", "").replace("= ", ""), "Supported" if r["Supported at 5%"] else "Not supported"])
B.table(rows, "Summary of hypothesis tests (5% level).", "tab_hypres", col_widths=[3.6, 1, 1, 1.1], align=["L", "C", "C", "C"])
B.p(("All nine hypotheses are" if nsup == 9 else f"{WORDS[nsup]} of the nine hypotheses are") + " supported at the 5% level (Table 5.11)."
    + ("" if nsup == 9 else " Hypotheses " + ", ".join(h for h in HYP.index if not sup(h)) + " are not supported."))

# ================================================================================================ Chapter 6
B.chapter("Discussion", newpage=False)
B.section("Interpretation")
B.p("The participation results describe a labour market in which gender differences are now concentrated in one group: "
    "parents of young children. Without young children, the participation gap between comparable men and women is modest, "
    "and education raises women's participation strongly. With young children, mothers' participation falls by "
    f"{lp(-R['ame_kids_u6_women'])} points per child while fathers' {'rises' if R['ame_kids_u6_men'] > 0 else 'falls'} slightly. This is consistent with the household specialisation model and with "
    "the child-penalty literature " + c("kleven", "goldinmitchell") + ". The year-by-year estimates show that the pandemic "
    "did not permanently change this pattern, in line with Goldin's " + c("goldin22") + " reading of the evidence.")
B.p(f"The wage results reproduce the core facts of human-capital theory: a return to schooling of about {pc(R['ret_school_m2'], 0)} per year, "
    "large degree premiums and concave experience profiles. The decomposition shows why the gender gap has become hard to "
    "explain with human-capital variables: women's education advantage now works against the gap, so conventional controls "
    "make the unexplained part larger, not smaller. What explains part of the gap is where and how much women work: part "
    "time, and in lower-paying industries. These are themselves partly choices shaped by family responsibilities, which is "
    "why the gap is smallest among never-married workers without children. The glass-ceiling pattern indicates that the "
    "remaining disadvantage is largest in high-wage jobs, where long hours and continuous careers are most rewarded " +
    c("goldin14") + ".")
B.section("Policy implications")
B.bullets([
    "Policies that lower the cost of child care or extend paid parental leave target the group with the largest participation "
    "gap, mothers of children under six.",
    "Because education raises women's participation more than men's, education policy also works as labour-supply policy.",
    "The concentration of the unexplained gap at the top suggests attention to promotion, pay-setting and the rewards to "
    "long and inflexible hours in high-paying occupations " + c("goldin14") + ".",
    "Statistical agencies' rising imputation rates affect wage-gap estimates; analysts should report results with and without "
    "imputed records " + c("hirsch") + "."])
B.section("Limitations")
B.bullets([
    "The estimates are associations conditional on observables, not causal effects. In particular, the number of children "
    "and marital status are themselves choices.",
    "The unexplained part of the decomposition is not a measure of discrimination: it also captures unmeasured skills, "
    "preferences, actual (rather than potential) experience and detailed occupation.",
    "Potential experience overstates actual experience for people with career interruptions, more often women, which "
    "biases the experience returns and inflates the unexplained gap.",
    "The Heckman correction relies on exclusion restrictions that may be violated and on normality; ρ close to ±1 indicates "
    "weak identification.",
    "The ASEC is a repeated cross-section, so the same people cannot be followed over time, and response rates fell sharply "
    "during the pandemic."])

# ================================================================================================ Chapter 7
B.chapter("Conclusion and Future Scope", newpage=False)
B.p(f"Using {n0(R['n_lfp'])} working-age adults and {n0(R['n_wage'])} wage and salary workers from eight waves of the CPS ASEC, "
    f"this report finds that (i) women are {lp(-R['ame_female_pooled'])} points less likely to participate than comparable men, "
    f"a gap driven by young children ({pp(R['ame_kids_u6_women'])} per child for mothers, {pp(R['ame_kids_u6_men'])} for "
    f"fathers); (ii) education raises participation, especially for women; (iii) a year of schooling raises hourly wages by "
    f"about {pc(R['ret_school_m2'])} and experience profiles are concave; (iv) women earn {lp(R['ob_gap'])} log points less "
    f"than men per hour, and {pc(R['ob_unexpl_share_s3'], 0)} of this gap is not explained by education, experience, "
    f"demographics, hours, occupation or industry; and (v) the unexplained gap rises from {lp(R['rif_unexpl_q10'])} log points "
    f"at the 10th percentile to {lp(R['rif_unexpl_q90'])} at the 90th. These findings are robust to a wide range of "
    "specifications.")
B.p("The study can be extended in several directions:")
B.numbered([
    "<b>Detailed occupations.</b> Using the detailed occupation codes with a consistent crosswalk across years would show how "
    "much finer occupational sorting explains.",
    "<b>Actual experience.</b> Linking to panel data such as the PSID or NLSY would replace potential with actual experience.",
    "<b>Panel structure of the CPS.</b> Matching ASEC respondents across consecutive years would allow event-study estimates "
    "of the child penalty in the United States.",
    "<b>Policy variation.</b> State differences in paid-leave and child-care policies could be exploited to estimate causal "
    "effects on mothers' participation.",
    "<b>Machine-learning decompositions.</b> Flexible methods (e.g. reweighting or double machine learning) could relax the "
    "linearity of the Oaxaca-Blinder framework."])

# ================================================================================================ References
B.chapter("References", numbered=False)
for i, k in enumerate(c.order, 1):
    B.story.append(Paragraph(f"[{i}] {REFS[k]}", S["ref"]))
unused = sorted(set(REFS) - set(c.order))

# ================================================================================================ Appendix A
B.appendix = "A"
B.chapter("Appendix A: Additional Tables", numbered=False, newpage=False)
B.p("Table A.1 gives the logit and LPM marginal effects that complement the probit results of Table 5.2. Table A.2 compares "
    "key participation effects across models and samples, Table A.3 the education-dummy wage equation, and Table A.4 the "
    "variance inflation factors. Tables A.5-A.9 give the year-by-year participation and unemployment rates, the child effect "
    "by year, the quantile regressions, the decomposition by income year and the returns to schooling and gender gaps by "
    "income year that underlie Figures 3.2, 5.3, 5.7, 5.6 and 5.4. Full model summaries are in results/model_output of the "
    "repository " + c("repo") + ".")
rows = [["Variable", "Men logit", "Men LPM", "Women logit", "Women LPM"]]
for v in SHOW:
    row = [LABEL[v]]
    for sx in ("Men", "Women"):
        for m in ("logit", "lpm"):
            a = ame(sx, v, m); row.append(f"{sgn(a.AME)}{stars(a.p)}")
    rows.append(row)
B.table(rows, "Logit AMEs and LPM coefficients for participation.", "tab_a1", col_widths=[2.6, 1, 1, 1, 1], font_size=8)
rows = [["Sex", "Model / sample", "Children <6", "Children 6-17", "Married", "Bachelor's", "Advanced", "< High school", "Disability"]]
for r in rl.itertuples():
    rows.append([r.Sex, r.Check] + [sgn(x) for x in (r.kids_u6, r.kids_6_17, r.married, r.ba, r.adv, r.lt_hs, r.disabled)])
B.table(rows, "Participation effects of key variables across models and samples.", "tab_a2",
        col_widths=[0.7, 2.1, 0.8, 0.8, 0.75, 0.8, 0.8, 0.8, 0.8], font_size=8.4)
ed = T["wage_educ_dummies"]
rows = [["Variable", "Coefficient", "SE", "p-value"]]
for r in ed.itertuples():
    rows.append([{"const": "Constant"}.get(r.Variable, LABEL.get(r.Variable, r.Variable)), sgn(r.Coef, 4), f"{r.SE:.4f}", fp(r.p).replace("p ", "").replace("= ", "")])
B.table(rows, "Wage equation with education dummies (base: high-school graduate; demographic and year controls included).", "tab_a3", col_widths=[2.6, 1.2, 1, 1])
vif = T["vif_lfp"]
rows = [["Variable", "VIF"]] + [[LABEL.get(r.Variable, r.Variable), f2(r.VIF)] for r in vif.itertuples()]
B.table(rows, "Variance inflation factors, women's participation model.", "tab_a4", col_widths=[3, 1])
rows = [["Survey year", "LFP men", "LFP women", "Unemployment men", "Unemployment women"]]
for y in YEARS:
    rows.append([y, pc(ly(0, y)), pc(ly(1, y)), pc(uy(0, y)), pc(uy(1, y))])
B.table(rows, "Labour-force participation and unemployment rate by survey year and sex, ages 25-64 (weighted).", "tab_a5", col_widths=[1, 1.1, 1.1, 1.4, 1.4])
rows = [["Survey year", "Mothers: effect (pp)", "SE", "p-value", "Fathers: effect (pp)", "SE", "p-value"]]
for y in YEARS:
    a_, b_ = u6w.loc[y], u6m.loc[y]
    rows.append([y, lp(a_.Effect), f"{a_.SE * 100:.2f}", fp(a_.p).replace("p ", "").replace("= ", ""), lp(b_.Effect), f"{b_.SE * 100:.2f}", fp(b_.p).replace("p ", "").replace("= ", "")])
B.table(rows, "Participation gap of parents with a child under 6 by survey year (LPM coefficients, percentage points).", "tab_a6", col_widths=[0.9, 1.2, 0.7, 0.9, 1.2, 0.7, 0.9], font_size=9)
rows = [["Quantile", "Female coefficient (QR)", "SE", "Implied gap (%)"]]
for r in QR.itertuples():
    rows.append([f"{r.Quantile:.1f}", sgn(r.Female, 4), f"{r.SE:.4f}", f"{100 * (1 - 2.718281828 ** r.Female):.1f}"])
B.table(rows, "Conditional quantile regressions: female coefficient on log hourly wage (S3 controls; 120,000-worker subsample).", "tab_a7", col_widths=[1, 1.8, 1, 1.4])
rows = [["Income year", "Total gap", "Explained", "Unexplained", "Unexplained share"]]
for r in OBY.itertuples():
    rows.append([r[1], sgn(r.Gap, 4), sgn(r.Explained, 4), sgn(r.Unexplained, 4), pc(r.Unexplained / r.Gap, 0)])
B.table(rows, "Oaxaca-Blinder decomposition (S3) by income year.", "tab_a8", col_widths=[1.1, 1.1, 1.1, 1.2, 1.4])
rows = [["Income year", "Return, men", "Return, women", "Raw gap", "Adjusted gap (M3)"]]
for iy in sorted(RY["Income year"].unique()):
    g = RY[RY["Income year"] == iy].set_index("Group").Return
    rows.append([iy, pc(g["Men"]), pc(g["Women"]), sgn(g["Raw gap"], 4), sgn(g["Adjusted gap (M3)"], 4)])
B.table(rows, "Return to a year of schooling and gender wage gaps by income year.", "tab_a9", col_widths=[1.1, 1.1, 1.2, 1.1, 1.5])

# ================================================================================================ Appendix B
B.appendix = "B"
B.chapter("Appendix B: Data Storage and Reproducibility", numbered=False, newpage=False)
B.p(f"All code, notebooks and results are in the repository <font color='#1f5fbf'>{REPO_URL}</font> " + c("repo") + ". The raw data "
    "are not stored in the repository or on any personal computer: they live as the versioned output of the Kaggle notebook "
    "that downloads them from the Census Bureau (Table B.1).")
B.table([["Path / resource", "Content"],
         ["kaggle/data/cps_data.py", "downloads ASEC 2019-2026 from census.gov, builds the person extract and CPI table (Kaggle notebook cps-asec-data-build)"],
         ["Kaggle output of cps-asec-data-build", "raw/ (original Census zips, 1.2 GB) and processed/ (Parquet extract, CPI, record counts)"],
         ["kaggle/main/cps_main.py", "the analysis notebook source (Kaggle notebook cps-labour-market-full); produces every table and figure"],
         ["notebooks/", "the executed analysis notebook with all outputs"],
         ["results/", "tables (CSV), figures (PNG), model summaries, results.json and an Excel workbook"],
         ["report/", "this report and its builder (build_report.py, layout.py, refs.py)"]],
        "Repository structure and data storage.", "tab_repo", col_widths=[2.2, 4.4], align=["L", "L"])
B.p("To reproduce: <font face='Mono' size='10'>python kaggle/data/make_data.py; kaggle kernels push -p kaggle/data</font>, then "
    "<font face='Mono' size='10'>python kaggle/main/make_main.py full; kaggle kernels push -p kaggle/main</font>, download the "
    "output into results/ and run <font face='Mono' size='10'>python report/build_report.py</font>.")

# ================================================================================================ build
_cmap = __import__("reportlab.pdfbase.pdfmetrics", fromlist=["x"]).getFont("TNR").face.charToGlyph
_bad = set()
def _scan(fl):
    for x in getattr(fl, "_content", []) or []:
        _scan(x)
    txt = getattr(fl, "text", None)
    if isinstance(txt, str):
        _bad.update(ch for ch in re.sub("<[^>]+>", "", txt) if ord(ch) > 126 and ord(ch) not in _cmap)
for _fl in B.story:
    _scan(_fl)
print("GLYPHS MISSING FROM TIMES NEW ROMAN:", sorted(_bad) if _bad else "none")
import layout as _lay  # noqa: E402
doc = ReportDoc(OUT, title=TITLE, author=", ".join(AUTHORS), subject="Econometrics laboratory report, IIT Kharagpur", creator="ReportLab")
LABELS_FILE = os.path.join(HERE, "build_eq", "page_labels.json")
seeded = {}
if os.path.exists(LABELS_FILE):
    seeded = {int(k): v for k, v in json.load(open(LABELS_FILE)).items()}
    _lay.PAGE_LABELS.update(seeded)
doc.multiBuild(B.story)
final = dict(_lay.PAGE_LABELS)
json.dump(final, open(LABELS_FILE, "w"))
if final != seeded and os.environ.get("REPORT_RERUN") != "1":
    print("page labels changed; rebuilding once with the final labels")
    sys.exit(subprocess.call([sys.executable, __file__] + sys.argv[1:], env={**os.environ, "REPORT_RERUN": "1"}))
print("labels:", B.labels)
print("pages:", doc.page, "| references:", len(c.order), "| uncited:", unused)
starts = sorted(doc.chapter_pages)
for page, lab, blank, kind in doc.page_log:
    if blank > 0.08 and (page + 1) not in starts and page != doc.page and page > 1:
        print(f"  page {page} (label {lab}): {blank:.0%} blank, last={kind}")
