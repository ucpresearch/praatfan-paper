"""Compare runs of machine_identity.py bit for bit, against the first one.

    python machine_compare.py OUT.csv BASE.npz OTHER.npz ...

One row per run, program and analysis: how many recordings (for libm: values)
have any value that differs, how many single values do, the largest relative
difference, how many differ by more than 1 (Hz or dB), and how many frames
have a value in only one run.
"""
import os
import sys

import numpy as np
import pandas as pd

base = np.load(sys.argv[2])
rows = []
for path in sys.argv[3:]:
    other = np.load(path)
    run = os.path.basename(path)[:-4]
    for key in base.files:
        if key not in other.files:
            continue
        a, b = base[key], other[key]
        program, analysis = key.split("/")[:2]
        if a.shape != b.shape:
            rows.append((run, program, analysis, a.size, a.size, np.nan, 0, 0.0, 0, 1))
            continue
        both = np.isfinite(a) & np.isfinite(b)
        ## nan equals nan and -inf equals -inf; everything else by its bits
        differs = ~((a == b) | (np.isnan(a) & np.isnan(b)))
        gap = np.abs(a - b)[both]
        scale = np.maximum(np.abs(a), np.abs(b))[both]
        relative = np.divide(gap, scale, out=np.zeros_like(gap), where=scale > 0)
        rows.append((run, program, analysis, a.size, int(differs.sum()),
                     relative.max(initial=0), int((np.isfinite(a) != np.isfinite(b)).sum()),
                     gap.max(initial=0), int((gap > 1).sum()), 0))
table = pd.DataFrame(rows, columns=["run", "program", "analysis", "values", "differ", "max_relative",
                                    "finite_in_one", "max_absolute", "over_1", "shape_differs"])
table["files"] = 1
table["files_differ"] = ((table.differ > 0) | (table.shape_differs > 0)).astype(int)
table = table.groupby(["run", "program", "analysis"], sort=False).agg(
    files=("files", "sum"), files_differ=("files_differ", "sum"), values=("values", "sum"),
    differ=("differ", "sum"), max_relative=("max_relative", "max"), max_absolute=("max_absolute", "max"),
    over_1=("over_1", "sum"), finite_in_one=("finite_in_one", "sum"), shape_differs=("shape_differs", "sum")).reset_index()
table.insert(0, "base", os.path.basename(sys.argv[2])[:-4])
table.to_csv(sys.argv[1], index=False)
print(table.to_string())
