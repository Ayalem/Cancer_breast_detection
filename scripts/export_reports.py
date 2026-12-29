"""Write reports/metrics.json and reports/curves/*.png (seed-42 stratified 80/20 split).

Usage: python scripts/export_reports.py [--data dataset/wdbc.data] [--out reports] [--model SVM]
Same four pipelines as the notebook (StandardScaler -> classifier). Fails with exit 1
and a one-line message on missing or malformed data (no silent fallback).
"""
import argparse, json, math, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay,
                             accuracy_score, f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

SEED = 42


def models(seed=SEED):
    mk = lambda clf: Pipeline([("scaler", StandardScaler()), ("clf", clf)])
    return {"SVM": mk(SVC(random_state=seed)), "Arbre de décision": mk(DecisionTreeClassifier(random_state=seed)),
            "Naive Bayes": mk(GaussianNB()), "KNN": mk(KNeighborsClassifier())}


def load(path):
    p = Path(path)
    if not p.is_file():
        sys.exit(f"ERROR: data file not found: {p}")
    try:
        df = pd.read_csv(p, header=None)
        assert df.shape[1] == 32 and df.shape[0] > 100, f"unexpected shape {df.shape}"
        assert set(df[1].unique()) <= {"B", "M"}, "diagnosis column must be B/M"
        X = df.iloc[:, 2:].to_numpy(float)
        assert np.isfinite(X).all(), "non-finite feature values"
    except Exception as e:
        sys.exit(f"ERROR: malformed data file {p}: {e}")
    return X, (df[1] == "M").astype(int).to_numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset/wdbc.data")
    ap.add_argument("--out", default="reports")
    ap.add_argument("--model", default="SVM")
    a = ap.parse_args()
    X, y = load(a.data)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    fitted, allm = {}, {}
    for name, m in models().items():
        m.fit(Xtr, ytr)
        s = m.decision_function(Xte) if name == "SVM" else m.predict_proba(Xte)[:, 1]
        p = m.predict(Xte)
        fitted[name] = (m, p)
        allm[name] = dict(accuracy=accuracy_score(yte, p), precision=precision_score(yte, p, zero_division=0),
                          recall=recall_score(yte, p), f1=f1_score(yte, p), roc_auc=roc_auc_score(yte, s))
    if a.model not in allm:
        sys.exit(f"ERROR: unknown model {a.model!r}; choose from {list(allm)}")
    bad = [(n, k) for n, d in allm.items() for k, v in d.items() if not math.isfinite(v)]
    if bad:
        sys.exit(f"ERROR: non-finite metrics: {bad}")
    out = Path(a.out); cur = out / "curves"; cur.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(
        {**allm[a.model], "model": a.model, "seed": SEED, "protocol": "stratified 80/20",
         "all_models": allm}, indent=2, ensure_ascii=False))
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for n, (m, _) in fitted.items():
        RocCurveDisplay.from_estimator(m, Xte, yte, ax=ax, name=n)
    ax.plot([0, 1], [0, 1], "k--", lw=.8); ax.set_title("Courbes ROC (test 20 %)")
    fig.savefig(cur / "roc.png", dpi=150, bbox_inches="tight"); plt.close(fig)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for n, (m, _) in fitted.items():
        PrecisionRecallDisplay.from_estimator(m, Xte, yte, ax=ax, name=n)
    ax.set_title("Précision-rappel (test 20 %)")
    fig.savefig(cur / "precision_recall.png", dpi=150, bbox_inches="tight"); plt.close(fig)
    fig, ax = plt.subplots(figsize=(4, 3.6))
    ConfusionMatrixDisplay.from_predictions(yte, fitted[a.model][1], display_labels=["Bénin", "Malin"],
                                            cmap="Blues", colorbar=False, ax=ax)
    ax.set_title(f"Matrice de confusion — {a.model}")
    fig.savefig(cur / "confusion_matrix.png", dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"wrote {out/'metrics.json'} and {len(list(cur.glob('*.png')))} plots in {cur}/")


if __name__ == "__main__":
    main()
