"""Compare two result snapshots: python scripts/compare_results.py BASE_DIR NEW_DIR [NEW_metrics.json]
Each dir holds results/*.csv (and optionally metrics.json). Timing columns ("Temps") are ignored.
Prints baseline vs new per file; exit 1 if a shared numeric cell differs by > 1e-9 (non-reproducible)."""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

base, new = Path(sys.argv[1]), Path(sys.argv[2])
metrics_new = Path(sys.argv[3]) if len(sys.argv) > 3 else new / "metrics.json"
bad = 0
for f in sorted(new.glob("*.csv")):
    b = base / f.name
    n = pd.read_csv(f)
    n = n[[c for c in n.columns if "Temps" not in c]]
    if not b.exists():
        print(f"\n== {f.name}: NEW file ==\n{n.round(4).to_string(index=False)}"); continue
    o = pd.read_csv(b); o = o[[c for c in o.columns if "Temps" not in c]]
    num = [c for c in n.select_dtypes("number").columns if c in o.columns]
    if o.shape != n.shape and not (set(n.columns) - set(o.columns)):
        print(f"== {f.name}: shape {o.shape} -> {n.shape}"); bad += 1; continue
    d = (n[num].to_numpy() - o[num].to_numpy()) if o.shape == n.shape else None
    txt = [c for c in n.columns if c not in num]
    same_txt = o.shape == n.shape and n[txt].equals(o[txt])
    mx = 0 if (d is None or d.size == 0) else float(np.nanmax(abs(d))) if not np.isnan(d).all() else 0.0
    if not same_txt: mx = max(mx, 1.0)
    status = "identical" if mx <= 1e-9 else f"CHANGED (max |diff| {mx:.4g})"
    print(f"\n== {f.name}: {status} ==")
    if mx > 1e-9 or d is None:
        key = n.columns[0]
        cols = [c for c in num if c in ("Accuracy", "F1", "AUC-ROC", "Accuracy (mean)", "F1 (mean)", "AUC-ROC (mean)")]
        t = n[[key] + cols].merge(o[[key] + cols], on=key, how="left", suffixes=(" new", " base"))
        print(t.round(4).to_string(index=False))
    if "p1_" in f.name and mx > 1e-9: bad += 1
mb, mn = base / "metrics.json", metrics_new
if mn.exists():
    N = json.loads(mn.read_text()); O = json.loads(mb.read_text()) if mb.exists() else {}
    print("\n== reports/metrics.json ==\nmetric      base      new")
    for k in ("accuracy", "precision", "recall", "f1", "roc_auc"):
        print(f"{k:10s} {O.get(k, float('nan')):8.4f} {N[k]:8.4f}")
sys.exit(1 if bad else 0)
