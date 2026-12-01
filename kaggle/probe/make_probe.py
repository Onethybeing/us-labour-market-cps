"""Probe notebook: download every CPS ASEC public-use file and print the schema. python make_probe.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nbtools import write_nb, write_meta

here = os.path.dirname(os.path.abspath(__file__))
cells = [r'''
import os, zipfile, subprocess, pandas as pd
os.makedirs("/kaggle/tmp", exist_ok=True)
KEY = ["A_AGE","A_SEX","PRDTRACE","PEHSPNON","A_HGA","A_MARITL","PRCITSHP","PEMLR","A_CLSWKR","WSAL_VAL","ERN_VAL",
       "HRSWK","WKSWORK","A_HRS1","A_FNLWGT","MARSUPWT","GESTFIPS","A_MJIND","A_MJOCC","PH_SEQ","PF_SEQ","P_SEQ",
       "A_FAMREL","PRCOW1","PEIO1COCD","PEIOOCC","PEARNVAL","PTOTVAL","H_SEQ","FOWNU6","FOWNU18","FH_SEQ","FFPOS",
       "PECOHAB","A_EXPRRP","PRPERTYP","PEDISEYE","PRDISFLG","WEMIND","A_WKSTAT","PRWKSTAT","PEMOMTYP","PERIDNUM",
       "GTMETSTA","GTCBSA","A_UNMEM","A_UNCOV","PEINUSYR","PENATVTY","NOW_COV","COV","WKSWORK","WEXP","LKWEEKS"]
for y in range(2019, 2027):
    yy = str(y)[2:]
    url = f"https://www2.census.gov/programs-surveys/cps/datasets/{y}/march/asecpub{yy}csv.zip"
    z = f"/kaggle/tmp/asec{y}.zip"
    subprocess.run(["wget", "-q", "-O", z, url], check=True)
    zf = zipfile.ZipFile(z)
    print("=====", y, [ (i.filename, i.file_size) for i in zf.infolist()], flush=True)
    for name in zf.namelist():
        if name.lower().endswith(".csv"):
            df = pd.read_csv(zf.open(name), nrows=5)
            cols = list(df.columns)
            print("--", name, len(cols), "cols")
            print("   KEY present:", [k for k in KEY if k in cols])
            if y in (2019, 2026):
                print("   ALL:", cols)
    os.remove(z)
''']
write_nb(cells, os.path.join(here, "probe.ipynb"))
write_meta(here, "cps-asec-probe", "probe.ipynb")
print("ok")
