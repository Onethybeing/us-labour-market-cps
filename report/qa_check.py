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
