# -*- coding: utf-8 -*-
"""Regenerate report.ipynb from report.md (split on '## ') + fixed code cells.
Run: python notebooks/make_report.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
md_text = (HERE / "report.md").read_text(encoding="utf-8")

# Split into sections on lines starting with '## ' (keep '## ...' attached)
sections = []
cur = []
for line in md_text.splitlines(keepends=True):
    if line.startswith("## ") and cur:
        sections.append("".join(cur))
        cur = [line]
    else:
        cur.append(line)
if cur:
    sections.append("".join(cur))
# sections[0] = intro (starts with '# Bayes...'), rest are '## ...' sections
assert len(sections) == 12, f"expected 12 sections, got {len(sections)}"

CODE = [
    # C0: imports (after intro)
    "import sys\n"
    "from pathlib import Path\n"
    "ROOT_DIR = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd(); sys.path.insert(0, str(ROOT_DIR / 'src'))\n"
    "from common import ROOT, PROC, FIGS, TABS, SNAP, DAYS\n"
    "import numpy as np, pandas as pd\n"
    "import matplotlib.pyplot as plt\n"
    "from IPython.display import Image, display\n"
    "print(f'ROOT = {ROOT}')\n"
    "print(f'SNAP = {SNAP}')\n"
    "print(f'DAYS = {DAYS}')\n",
    # C1: EDA figs (after EDA section)
    "for name in ['01_maps_covariates.png', '04_survival.png', '05_moran_lisa.png']:\n"
    "    f = FIGS / name\n"
    "    if f.exists():\n"
    "        display(Image(filename=str(f)))\n",
    # C2: posterior summary (after posterior section)
    "import pickle, arviz as az\n"
    "with open(TABS / 'full_fit.pkl', 'rb') as f:\n"
    "    idata = pickle.load(f)\n"
    "az.summary(idata).head(25)\n",
    # C3: hypothesis figs (after hypotheses section)
    "for name in ['16_theta.png', '17_phi.png', '18_age.png', '20_tornado.png']:\n"
    "    f = FIGS / name\n"
    "    if f.exists():\n"
    "        display(Image(filename=str(f)))\n",
    # C4: NPV table (after NPV section)
    "pd.read_csv(TABS / 'npv_by_hex.csv').head()\n",
    # C5: power table (after power section)
    "pd.read_csv(TABS / 'synthetic_power.csv')\n",
]

# Layout: section index -> code cell index to append after it (or None)
layout = {0: 0, 4: 1, 6: 2, 7: 3, 8: 4, 9: 5}  # intro, eda, posterior, hyp, npv, power

cells = []
for i, sec in enumerate(sections):
    cells.append({"cell_type": "markdown", "metadata": {},
                  "source": sec.splitlines(keepends=True)})
    ci = layout.get(i)
    if ci is not None:
        cells.append({"cell_type": "code", "execution_count": None,
                      "metadata": {}, "outputs": [],
                      "source": CODE[ci].splitlines(keepends=True)})

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3",
                       "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    },
    "cells": cells,
}

out = HERE / "report.ipynb"
with open(out, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

# Verify
nb2 = json.load(open(out, encoding="utf-8"))
n_md = sum(1 for c in nb2["cells"] if c["cell_type"] == "markdown")
n_code = sum(1 for c in nb2["cells"] if c["cell_type"] == "code")
print(f"OK: {len(nb2['cells'])} cells ({n_md} md, {n_code} code)")
data = out.read_bytes()
assert b"ipynb" in data
# Cyrillic check via known word from section 1 (model)
word = "model".encode("ascii")  # placeholder
cyr = bytes([0xD0, 0xA3])  # first 2 bytes of Cyrillic '' in UTF-8
assert cyr in data, "no Cyrillic UTF-8 bytes found"
print("Cyrillic UTF-8 OK")
