"""Tiny helper: build a .ipynb from a list of code-cell strings and write kernel-metadata.json."""
import json


def write_nb(cells, path):
    nb = {"cells": [{"cell_type": "code", "metadata": {}, "execution_count": None,
                     "outputs": [], "source": c.strip("\n").splitlines(True)} for c in cells],
          "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)


def write_meta(folder, slug, code_file, datasets=(), kernels=(), gpu=False):
    meta = {"id": f"onethybeing/{slug}", "title": slug, "code_file": code_file, "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": gpu, "enable_internet": True,
            "dataset_sources": list(datasets), "competition_sources": [], "kernel_sources": list(kernels)}
    with open(f"{folder}/kernel-metadata.json", "w") as f:
        json.dump(meta, f, indent=1)


def split_cells(code):
    """Split a '# %%'-delimited script into notebook cells."""
    import re
    return ["# %% " + c for c in re.split(r"(?m)^# %% ", code) if c.strip()]
