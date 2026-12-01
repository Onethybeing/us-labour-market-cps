"""Build the main analysis notebook. python make_main.py [quick|full]"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nbtools import write_nb, write_meta, split_cells
here = os.path.dirname(os.path.abspath(__file__))
mode = sys.argv[1] if len(sys.argv) > 1 else "quick"
code = open(os.path.join(here, "cps_main.py"), encoding="utf-8").read().replace("QUICK = False", f"QUICK = {mode == 'quick'}", 1)
write_nb(split_cells(code), os.path.join(here, "cps_main.ipynb"))
slug = f"cps-labour-market-{mode}"
write_meta(here, slug, "cps_main.ipynb", kernels=["onethybeing/cps-asec-data-build"])
print("ok", slug)
