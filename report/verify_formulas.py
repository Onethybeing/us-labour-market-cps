"""Independent check that the formula implementations in kaggle/main/cps_main.py match the equations printed in the report.
The functions are extracted from the notebook source unchanged and tested on synthetic data against independent references.
python report/verify_formulas.py"""
import ast
import os

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "kaggle", "main", "cps_main.py")
tree = ast.parse(open(SRC, encoding="utf-8").read())
want = {"ame", "oaxaca", "wlsq", "rif", "wquant", "wdens", "heckman", "fit_glm"}
code = "\n\n".join(ast.get_source_segment(open(SRC, encoding="utf-8").read(), n) for n in tree.body
                   if isinstance(n, ast.FunctionDef) and n.name in want)
from statsmodels.genmod.families import Binomial
from statsmodels.genmod.families.links import Probit as ProbitLink, Logit as LogitLink
rng = np.random.default_rng(1)
G = {"np": np, "pd": pd, "sm": sm, "norm": norm, "Binomial": Binomial, "ProbitLink": ProbitLink, "LogitLink": LogitLink,
     "QUAD": {"age": "age2"}, "HX": ["x1"], "ZX": ["x1", "z1"]}
exec(code, G)
ok = []


def report(name, cond, detail):
    ok.append(cond)
    print(f"{'PASS' if cond else 'FAIL'}  {name}: {detail}")


# 1-2. Probit P = Phi(x'b) and the AME formulas (4.1-4.2) vs statsmodels' own marginal effects
n = 40000
df = pd.DataFrame({"age": rng.uniform(25, 64, n), "d": rng.integers(0, 2, n), "x": rng.normal(size=n)})
df["age2"] = df.age ** 2 / 100
xb = -1 + 0.08 * df.age - 0.09 * df.age2 + 0.5 * df.d + 0.3 * df.x
df["y"] = (xb + rng.normal(size=n) > 0).astype(int)
df["w"] = 1.0; df["hh"] = np.arange(n)
res, Xm, wt = G["fit_glm"](df, "y", ["age", "age2", "d", "x"], "probit", w="w", cluster="hh")
mine = G["ame"](res, Xm, wt, "probit").set_index("Variable").AME
ref = sm.Probit(df.y, sm.add_constant(df[["age", "age2", "d", "x"]])).fit(disp=0)
me = ref.get_margeff(at="overall", dummy=True).summary_frame()["dy/dx"]
b = ref.params
age_ref = np.mean(norm.pdf(ref.fittedvalues) * (b["age"] + 2 * b["age2"] * df.age / 100))   # d Phi / d age incl. square
report("Probit fit (eq. 4.1)", np.allclose(res.params.values, ref.params.values, atol=1e-6), "GLM probit = statsmodels Probit coefficients")
report("AME, continuous (eq. 4.2 left)", abs(mine["x"] - me["x"]) < 1e-6, f"{mine['x']:.6f} vs statsmodels {me['x']:.6f}")
report("AME, dummy discrete change (eq. 4.2 right)", abs(mine["d"] - me["d"]) < 1e-6, f"{mine['d']:.6f} vs statsmodels {me['d']:.6f}")
report("AME of age with its square", abs(mine["age"] - age_ref) < 1e-6, f"{mine['age']:.6f} vs direct derivative {age_ref:.6f}")

# 3. Mincer experience peak: -b2 / (2 b3/100) where the square is stored as X^2/100 (eq. 4.3)
X = rng.uniform(0, 45, n); lw = 2 + 0.03 * X - 0.05 * X ** 2 / 100 + rng.normal(0, .3, n)
fit = sm.OLS(lw, sm.add_constant(np.column_stack([X, X ** 2 / 100]))).fit()
peak = -fit.params[1] / (2 * fit.params[2] / 100)
report("Mincer peak with X^2/100 (eq. 4.3)", abs(peak - 30) < 2, f"estimated peak {peak:.1f} years (true 30)")

# 4. Heckman two-step (eq. 4.4): recover beta and rho = beta_lambda / sigma on data with known rho = 0.6
m = 60000; x1, z1 = rng.normal(size=m), rng.normal(size=m)
e = rng.multivariate_normal([0, 0], [[1, 0.6 * 0.5], [0.6 * 0.5, 0.25]], m)
s = (0.3 + 0.5 * x1 + 1.0 * z1 + e[:, 0] > 0).astype(int)
hd = pd.DataFrame({"x1": x1, "z1": z1, "s": s, "lnw": np.where(s == 1, 1 + 0.1 * x1 + e[:, 1], np.nan)})
bh, _, rho, _ = G["heckman"](hd)
report("Heckman two-step (eq. 4.4)", abs(bh[1] - 0.1) < 0.02 and abs(rho - 0.6) < 0.1, f"beta {bh[1]:.3f} (true 0.100), rho {rho:.2f} (true 0.60)")

# 5. Oaxaca-Blinder (eq. 4.5): gap = E + U for every reference; with male reference E = (xbar_m - xbar_f)' b_m
k = 30000
od = pd.DataFrame({"female": np.r_[np.zeros(k), np.ones(k)], "x": np.r_[rng.normal(1, 1, k), rng.normal(.6, 1, k)], "w": 1.0})
od["lnw"] = np.where(od.female == 0, 1 + 0.5 * od.x, 0.8 + 0.4 * od.x) + rng.normal(0, .2, 2 * k)
for refc in ["pooled", "male", "female", "reimers", "cotton"]:
    o = G["oaxaca"](od, ["x"], refc)
    report(f"OB identity, {refc} reference", abs(o["gap"] - o["explained"] - o["unexplained"]) < 1e-12, f"gap {o['gap']:.4f} = E {o['explained']:.4f} + U {o['unexplained']:.4f}")
A, Bf = od[od.female == 0], od[od.female == 1]
bm = np.polyfit(A.x, A.lnw, 1)[0]
report("OB explained part, male reference", abs(G["oaxaca"](od, ["x"], "male")["explained"] - (A.x.mean() - Bf.x.mean()) * bm) < 1e-9,
       "E equals (xbar_m - xbar_f) b_m computed independently")

# 6. RIF (eq. 4.6): the mean of the recentred influence function equals the quantile
y = rng.normal(3, .6, 200000); w = np.ones_like(y)
for tau in (0.1, 0.5, 0.9):
    r = G["rif"](y, w, tau); q = np.quantile(y, tau)
    report(f"RIF mean = quantile, tau={tau}", abs(r.mean() - q) < 0.01, f"mean RIF {r.mean():.4f} vs quantile {q:.4f}")

print("\nALL FORMULA CHECKS PASSED" if all(ok) else f"\n{ok.count(False)} FORMULA CHECK(S) FAILED")
