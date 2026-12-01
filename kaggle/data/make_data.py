"""Build the data notebook. python make_data.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nbtools import write_nb, write_meta, split_cells
here = os.path.dirname(os.path.abspath(__file__))
write_nb(split_cells(open(os.path.join(here, "cps_data.py"), encoding="utf-8").read()), os.path.join(here, "cps_data.ipynb"))
write_meta(here, "cps-asec-data-build", "cps_data.ipynb", datasets=[])
print("ok")
