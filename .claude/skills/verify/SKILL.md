---
name: verify
description: Verify a change to the WDBC breast-cancer project by really running it end-to-end (clean venv, headless notebook, reports/metrics.json + reports/curves/, a deliberate failure case, baseline vs new table). Use after any change to the notebook, scripts/, dataset handling or models, before saying it works.
---

# Verify a change end-to-end

All commands run from `Breast-Cancer-Detection-/` (the nested repo, not the wrapper). Whole loop ≈ 30 s.
`S` = a scratch dir outside the repo for snapshots and executed notebook copies.

## 1. Set up (once; skip if `.venv` exists)

```bash
python3 -m venv .venv
.venv/bin/pip install -q -r requirements.txt nbconvert nbformat
.venv/bin/python -m ipykernel install --user --name wdbc-venv
```

Use `.venv/bin/python`, not system python (anaconda's scikit-learn is older than `requirements.txt`).

## 2. Snapshot the baseline BEFORE running anything

The notebook overwrites the tracked `results/*.csv` and `article/figures/*.png` in place, so copy them first.

```bash
S=${TMPDIR:-/tmp}/wdbc-verify; rm -rf $S; mkdir -p $S/base
cp results/*.csv $S/base/
cp reports/metrics.json $S/base/ 2>/dev/null || true     # absent on a first run
```

## 3. Run the part that changed, headless

```bash
export MPLBACKEND=Agg PYTHONHASHSEED=42
# full notebook, from scratch, on a copy (source notebook untouched, ~8 s)
.venv/bin/jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=600 \
  --ExecutePreprocessor.kernel_name=wdbc-venv --output-dir $S --output run.ipynb notebooks/breast_cancer_ml.ipynb
# reports/metrics.json + reports/curves/{roc,precision_recall,confusion_matrix}.png (~4 s)
.venv/bin/python scripts/export_reports.py
```

If only one section changed, still run the full notebook (it is fast) — cells depend on earlier ones.
A non-zero `nbconvert` exit means a cell raised; the traceback is printed.

**Check the data source** (belt and braces; the notebook now raises `FileNotFoundError` if `wdbc.data` is missing). Confirm:

```bash
.venv/bin/python - <<E
import json; nb=json.load(open("$S/run.ipynb"))
t="".join("".join(o.get("text","")) for c in nb["cells"] if c["cell_type"]=="code" for o in c.get("outputs",[]))
assert "Source : dataset/wdbc.data" in t, "notebook did not use dataset/wdbc.data"
print("data source OK")
E
```

## 4. Metrics finite and reproducible

```bash
./scripts/check.sh            # syntax, leakage, metrics.json finite in [0,1], curves non-empty
cp -R results $S/run1; .venv/bin/python scripts/export_reports.py --out $S/rep1
# run again from scratch and diff: everything except timing columns must be identical
.venv/bin/jupyter nbconvert --to notebook --execute --ExecutePreprocessor.kernel_name=wdbc-venv --output-dir $S --output run2.ipynb notebooks/breast_cancer_ml.ipynb
.venv/bin/python scripts/export_reports.py --out $S/rep2
.venv/bin/python scripts/compare_results.py $S/run1 results; echo "exit=$?"   # 0 = reproducible
diff $S/rep1/metrics.json $S/rep2/metrics.json && echo "metrics.json reproducible"
```

Timing columns (`Temps fit …`) legitimately vary; the compare script ignores them. Any other drift = unseeded randomness → fix it.

## 5. A case that must fail, cleanly

`export_reports.py` must exit 1 with a one-line `ERROR:` message, no traceback and no files written:

```bash
for bad in /nonexistent; do .venv/bin/python scripts/export_reports.py --data $bad --out $S/x; echo "exit=$?"; done
head -50 dataset/wdbc.data > $S/trunc.data;  .venv/bin/python scripts/export_reports.py --data $S/trunc.data --out $S/x; echo "exit=$?"
sed 's/,M,/,Z,/' dataset/wdbc.data > $S/badlabel.data; .venv/bin/python scripts/export_reports.py --data $S/badlabel.data --out $S/x; echo "exit=$?"
ls $S/x 2>&1 | head -1        # must say "No such file"
```

Also corrupt the output and confirm the gate catches it (restore afterwards):

```bash
cp reports/metrics.json $S/m.bak; sed -i '' 's/"accuracy": [0-9.]*/"accuracy": NaN/' reports/metrics.json
./scripts/check.sh; echo "exit=$? (must be 1)"; cp $S/m.bak reports/metrics.json
```

(On Linux use `sed -i` without `''`.) Notebook with data hidden must fail too: `mv dataset dataset_h; <nbconvert cmd>; echo $?; mv dataset_h dataset` → non-zero exit with `FileNotFoundError: wdbc.data introuvable`.

## 6. Report: baseline vs new, and artifact paths

```bash
.venv/bin/python scripts/compare_results.py $S/base results reports/metrics.json      # table; "identical" if nothing changed
ls -l reports/metrics.json reports/curves/ article/figures/ results/
```

Show the user: the comparison table from the last command, the paths printed by `ls`, the five `metrics.json` values, and the results of steps 4 and 5. State plainly anything skipped or failing. A Part 2/3 change should add new `p2_*`/`p3_*` files (reported as NEW) and leave `p1_*` identical.

## Known slow/flaky spots

- Nothing slow: notebook ≈ 8 s, export ≈ 4 s, `check.sh` ≈ 4 s.
- `nbconvert` prints a harmless "Kernel is running over TCP without encryption" warning.
- Running the notebook modifies tracked files (`results/`, `article/figures/`); timing columns always show in `git diff`. Revert with `git checkout -- results article` if the change wasn't meant to touch them.
