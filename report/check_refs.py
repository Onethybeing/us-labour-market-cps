"""Check every DOI in refs.py against the Crossref API and print title/year for comparison. python report/check_refs.py"""
import json, re, sys, urllib.request, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from refs import REFS
bad = 0
for k, v in REFS.items():
    m = re.search(r"doi: (10\.[^\s,]+?)\.?$", v) or re.search(r"doi: (10\.\S+?)[.,]?(\s|$)", v)
    if not m:
        continue
    doi = m.group(1).rstrip(".")
    try:
        req = urllib.request.Request(f"https://api.crossref.org/works/{doi}", headers={"User-Agent": "ref-check/1.0"})
        msg = json.load(urllib.request.urlopen(req, timeout=30))["message"]
        yr = (msg.get("issued", {}).get("date-parts") or [[None]])[0][0]
        print(f"OK  {k:14s} {yr} {msg.get('title', [''])[0][:90]}")
    except Exception as e:
        bad += 1; print(f"BAD {k:14s} {doi} {e}")
print("bad:", bad)
