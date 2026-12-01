# Labour-Force Participation, Returns to Schooling and the Gender Wage Gap in the United States

Econometric analysis of **secondary microdata from the U.S. Current Population Survey, Annual Social and Economic
Supplement (CPS ASEC), survey years 2019-2026** (income years 2018-2025): who participates in the labour force, what
schooling pays, and how much of the gender wage gap is explained by observable characteristics.

**Team:** Atharv Lodhi, Sourav Choudhary, Piyush Bisht. Report submitted to Dr. Prantik Bagchi, Department of Humanities
and Social Sciences, IIT Kharagpur.

| Deliverable | File |
|---|---|
| Report (IIT KGP thesis format, 32 pages) | [report/CPS_Labour_Market_Report.pdf](report/CPS_Labour_Market_Report.pdf) |
| Research paper (IEEE two-column, 6 pages) | [report/CPS_Labour_Market_Paper.pdf](report/CPS_Labour_Market_Paper.pdf) |
| Executed analysis notebook (source of every number) | [notebooks/cps_labour_market_analysis.ipynb](notebooks/cps_labour_market_analysis.ipynb) |
| Data-build notebook source | [kaggle/data/cps_data.py](kaggle/data/cps_data.py) |
| Excel workbook with every result table | [results/CPS_Labour_Market_Results.xlsx](results/CPS_Labour_Market_Results.xlsx) |
| Result tables (CSV), figures, model summaries, key numbers | [results/](results/) |

## Data

* Source: U.S. Census Bureau CPS ASEC public-use files (person and household records), downloaded from census.gov.
* Storage: the raw files are **not stored locally or in this repo**. The Kaggle notebook `onethybeing/cps-asec-data-build`
  (source: `kaggle/data/cps_data.py`) downloads the eight ASEC zips (1.2 GB) and saves them unchanged, together with the
  processed person extract (Parquet) and a CPI-U table, as its versioned output. The analysis notebook attaches that output.
* Samples: 612,667 civilians aged 25-64 (participation) and 437,720 wage and salary workers (wages).
* Real wages in 2025 dollars (CPI-U, FRED CPIAUCSL; the 2025 mean uses the 11 published months, Oct 2025 was never released).
* Survey weights (MARSUPWT) throughout; 41.7% of the weighted wage sample has imputed earnings/hours
  (robustness checks drop them).

## Key findings

| Question | Result |
|---|---|
| Female participation gap (pooled probit AME) | **-12.2 pp** |
| Each child under 6: mothers / fathers | **-8.2 pp** / +1.8 pp |
| Bachelor's degree (vs high school): women / men | +11.3 pp / +5.7 pp |
| Return to a year of schooling (Mincer, demographics) | **10.0%** (7.3% with occupation and industry) |
| Raw gender gap in log hourly wages | 17.0 log points |
| Unexplained gap (Oaxaca-Blinder, full controls) | **16.3 log points (95.8% of the gap)** |
| Unexplained gap at 10th / 50th / 90th percentile (RIF) | 10.8 / 13.5 / 22.4 log points (glass ceiling) |
| Heckman selection, women (rho) | 0.90 (positive selection into work) |
| Hypotheses supported at 5% | H1, H2a, H2b, H3, H4, H5, H6, H7, H8 |

## Selected results

| | |
|---|---|
| ![Participation by age and sex](results/figures/fig01_lfp_by_age_sex.png) | ![Participation by children and marital status](results/figures/fig04_lfp_by_children.png) |
| ![Participation AMEs](results/figures/fig08_lfp_ame.png) | ![Child effect by year](results/figures/fig10_child_effect_by_year.png) |

![Oaxaca-Blinder decomposition](results/figures/fig12_oaxaca.png)

![Distribution of the gap (RIF and quantile regression)](results/figures/fig14_distribution.png)

![Robustness of the adjusted gap](results/figures/fig15_robustness_gap.png)

All 15 figures are in [results/figures](results/figures).

## Methods

1. Sample construction from the raw Census files; own children from the PEPAR1/PEPAR2 parent pointers
2. Descriptive statistics, chi-square tests (Cramer's V), Welch t and Mann-Whitney tests
3. Participation: weighted probit (main), logit and LPM by sex; AMEs with delta-method SEs (household-clustered);
   LR test, pseudo-R2, AUC/ROC, classification tables, Hosmer-Lemeshow; VIF; child-under-6 effect by survey year
4. Wages: Mincer equations M1-M4 (WLS, state-clustered SEs, occupation/industry/state FE), degree premiums, returns by year
5. Heckman two-step selection model with household-bootstrap SEs (two sets of exclusion restrictions)
6. Oaxaca-Blinder decomposition (pooled reference; Blinder, Oaxaca, Reimers, Cotton checks), detailed explained part,
   bootstrap SEs, by income year
7. RIF (unconditional quantile) decompositions and conditional quantile regressions
8. Robustness: weights, imputed earnings, FTFY, prime age, excluding 2020-2021, state FE, annual earnings, subgroups;
   probit/logit/LPM/unweighted/prime-age/state-FE participation models

## Repository layout

```
kaggle/
  data/cps_data.py      data-build notebook (census.gov -> Kaggle output: raw zips + Parquet extract + CPI)
  main/cps_main.py      analysis notebook (every table and figure); make_main.py builds the .ipynb (quick|full)
  probe/                first run: schema of all ASEC files
  nbtools.py, fetch_run.sh
notebooks/              executed analysis notebook (full run)
results/
  tables/               all result tables (CSV)
  figures/              15 charts used in the report
  model_output/         full model summaries
  results.json          key scalars used in the report text
  CPS_Labour_Market_Results.xlsx
report/                 thesis-format report (build_report.py, layout.py) and IEEE-style paper (build_paper.py,
                        paper_figures.py -> results/figures_paper), refs.py, check_refs.py, qa_check.py
scripts/make_readme.py  writes this README from results.json
```

## Reproduce

```bash
pip install -r requirements.txt
python kaggle/data/make_data.py && kaggle kernels push -p kaggle/data        # data -> Kaggle output
python kaggle/main/make_main.py full && kaggle kernels push -p kaggle/main    # analysis (about 52 min)
bash kaggle/fetch_run.sh cps-labour-market-full                               # download results
python report/build_report.py && python report/paper_figures.py && python report/build_paper.py
python report/qa_check.py && python scripts/make_readme.py
```
