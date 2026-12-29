#!/usr/bin/env bash
# Fast project sanity checks (target < 30 s). Exit 1 with a short summary on failure.
# Run from anywhere: ./scripts/check.sh
cd "$(dirname "$0")/.." || exit 2

PY="${PYTHON:-$( [ -x .venv/bin/python ] && echo .venv/bin/python || echo python3)}"
FAILS=()
fail() { FAILS+=("$1"); }

# ---- 1. Syntax (py files + notebook code cells), ruff / pytest if configured ----
out=$("$PY" - <<'PYEOF' 2>&1
import ast, json, pathlib, sys
errs = []
skip = {".venv", "venv", ".git", ".ipynb_checkpoints", "__pycache__"}
for p in pathlib.Path(".").rglob("*.py"):
    if skip & set(p.parts): continue
    try: ast.parse(p.read_text(encoding="utf-8"), str(p))
    except SyntaxError as e: errs.append(f"{p}:{e.lineno}: {e.msg}")
for p in pathlib.Path(".").rglob("*.ipynb"):
    if skip & set(p.parts): continue
    try: nb = json.loads(p.read_text(encoding="utf-8"))
    except Exception as e: errs.append(f"{p}: invalid JSON ({e})"); continue
    for i, c in enumerate(nb.get("cells", [])):
        if c.get("cell_type") != "code": continue
        src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        src = "\n".join("pass" if l.lstrip().startswith(("%", "!")) else l for l in src.splitlines())
        try: ast.parse(src)
        except SyntaxError as e: errs.append(f"{p} cell {i}:{e.lineno}: {e.msg}")
if errs: print("\n".join(errs)); sys.exit(1)
PYEOF
) || fail "syntax: $(echo "$out" | head -5 | tr '\n' ';')"

if [ -f ruff.toml ] || [ -f .ruff.toml ] || grep -qs '^\[tool\.ruff' pyproject.toml; then
  if command -v ruff >/dev/null; then
    out=$(ruff check . 2>&1) || fail "ruff: $(echo "$out" | tail -5 | tr '\n' ';')"
  fi
fi
if [ -d tests ] || [ -f pytest.ini ] || grep -qs '^\[tool\.pytest' pyproject.toml; then
  out=$("$PY" -m pytest -q -x 2>&1) || fail "pytest: $(echo "$out" | tail -5 | tr '\n' ';')"
fi

# ---- 2. Data leakage ----
out=$("$PY" - <<'PYEOF' 2>&1
import json, pathlib, re, sys
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
errs = []

# (a) static scan: preprocessing / selection fitted on the full matrix outside a Pipeline
pat = re.compile(r"\b\w*(scaler|selector|select\w*|pca|imputer|smote|sampler)\w*\s*\.\s*(fit|fit_transform)\(\s*(X|X_all|X_full|X_scaled|df\b[^)]*)\s*[,)]", re.I)
for p in pathlib.Path(".").rglob("*.ipynb"):
    if ".ipynb_checkpoints" in p.parts: continue
    for i, c in enumerate(json.loads(p.read_text(encoding="utf-8")).get("cells", [])):
        if c["cell_type"] != "code": continue
        for line in "".join(c["source"]).splitlines():
            if line.strip().startswith("#"): continue
            if pat.search(line): errs.append(f"{p.name} cell {i}: fit on full data -> {line.strip()[:80]}")
for p in pathlib.Path(".").rglob("*.py"):
    if {".venv", "venv"} & set(p.parts): continue
    for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip().startswith("#") and pat.search(line):
            errs.append(f"{p}:{n}: fit on full data -> {line.strip()[:80]}")

# (b) dynamic: splits disjoint, scaler statistics come from train only
data = next((q for q in (pathlib.Path("dataset/wdbc.data"), pathlib.Path("wdbc.data")) if q.exists()), None)
if data is None:
    errs.append("dataset/wdbc.data not found")
else:
    df = pd.read_csv(data, header=None)
    ids, y = df[0].to_numpy(), (df[1] == "M").astype(int).to_numpy()
    X = df.iloc[:, 2:].to_numpy(float)
    idx = np.arange(len(X))
    for seed in (0, 42):
        tr, te = train_test_split(idx, test_size=.2, stratify=y, random_state=seed)
        if set(tr) & set(te): errs.append(f"80/20 split seed {seed}: train/test overlap")
        pipe = Pipeline([("s", StandardScaler()), ("c", SVC())]).fit(X[tr], y[tr])
        if not np.allclose(pipe[0].mean_, X[tr].mean(0)): errs.append("scaler not fit on train only")
        if np.allclose(pipe[0].mean_, X.mean(0)): errs.append("scaler statistics equal full-data statistics")
    for tr, te in StratifiedKFold(10, shuffle=True, random_state=42).split(X, y):
        if set(tr) & set(te): errs.append("CV fold train/test overlap"); break
    if len(set(ids)) != len(ids): errs.append("duplicate sample ids (possible cross-split duplicates)")
if errs: print("\n".join(errs)); sys.exit(1)
PYEOF
) || fail "leakage: $(echo "$out" | head -5 | tr '\n' ';')"

# ---- 3. reports/metrics.json ----
out=$("$PY" - <<'PYEOF' 2>&1
import json, math, pathlib, sys
p = pathlib.Path("reports/metrics.json")
if not p.exists(): print("reports/metrics.json missing"); sys.exit(1)
try: m = json.loads(p.read_text())
except Exception as e: print(f"invalid JSON: {e}"); sys.exit(1)
errs = []
for k in ("accuracy", "precision", "recall", "f1", "roc_auc"):
    v = m.get(k) if isinstance(m, dict) else None
    if isinstance(v, bool) or not isinstance(v, (int, float)): errs.append(f"{k}: missing or not a number ({v!r})")
    elif not math.isfinite(v): errs.append(f"{k}: not finite ({v})")
    elif not 0 <= v <= 1: errs.append(f"{k}: outside [0,1] ({v})")
if errs: print("; ".join(errs)); sys.exit(1)
PYEOF
) || fail "metrics: $out"

# ---- 4. reports/curves plots ----
out=$("$PY" - <<'PYEOF' 2>&1
import pathlib, re, sys
d = pathlib.Path("reports/curves")
if not d.is_dir(): print("reports/curves/ missing"); sys.exit(1)
files = [f for f in d.iterdir() if f.suffix.lower() in (".png", ".svg", ".jpg", ".jpeg", ".pdf")]
need = {"ROC": r"roc", "precision-recall": r"precision[-_ ]?recall|(^|[^a-z])pr[-_ .]?curve|(^|[_-])pr([_.-]|$)", "confusion matrix": r"confusion|(^|[_-])cm([_.-]|$)"}
errs = []
for name, rx in need.items():
    hits = [f for f in files if re.search(rx, f.name.lower())]
    if not hits: errs.append(f"no {name} plot")
    elif not any(f.stat().st_size > 0 for f in hits): errs.append(f"{name} plot is empty")
if errs: print("; ".join(errs)); sys.exit(1)
PYEOF
) || fail "curves: $out"

# ---- summary ----
if [ ${#FAILS[@]} -gt 0 ]; then
  echo "check.sh FAILED (${#FAILS[@]}):"
  printf '  - %s\n' "${FAILS[@]}"
  exit 1
fi
echo "check.sh OK"
