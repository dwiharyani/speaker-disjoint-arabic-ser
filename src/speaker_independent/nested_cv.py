#!/usr/bin/env python3
"""Step 3 (robustness) - speaker-level 5-fold CV with hyperparameters re-selected inside every fold.

Same speaker-level folds as fixed_cv.py. Inside each outer training part, the frozen 24-configuration
CatBoost grid of the manuscript (results/external_saudi/within_corpus_v1/catboost/tuning/
saudi_catboost_grid_summary_v1.csv) is evaluated with grouped inner 5-fold CV and early stopping (100);
selection follows the manuscript rules:
  single corpus  : mean fold Macro-F1, then mean fold UAR, Macro-F1 SD, depth, learning rate
  several corpora: equal-corpus mean of out-of-fold Macro-F1, then the same for UAR, SD, depth, learning rate
The final model is refit on the whole outer training part with the median best tree count.
The test fold is never used for selection.

Array index = (repeat * 5 + fold) * 11 + task  ->  repeat 0: 0-54, repeat 1: 55-109, repeat 2: 110-164
  task 0-3 within_{SAUDI,YSED,ERDMA,KEDAS} (+ Cross), 4 pooled, 5-8 lodo_{...}, 9-10 KEDAS sentence-disjoint
Output: results/nested_cv/rep<r>/fold<k>/<task>/{predictions.csv, inner_grid.csv, selection.json}
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from common import (CORPORA, N_FOLDS, SEED, assign_folds, f1_codes, fit_catboost, load_data,
                    prediction_frame)

GRID_FILE = "results/external_saudi/within_corpus_v1/catboost/tuning/saudi_catboost_grid_summary_v1.csv"
GRID_COLUMNS = ["config_id", "depth", "learning_rate", "l2_leaf_reg", "random_strength"]
TASKS = ([f"within_{c}" for c in CORPORA] + ["pooled"] + [f"lodo_{c}" for c in CORPORA]
         + ["within_KEDAS_sent1to2", "within_KEDAS_sent2to1"])
N_REPEATS = 3
MAX_ITER, EARLY_STOP = 2000, 100
OUT_DIR = "results/nested_cv"


def decode(idx):
    rep, rest = divmod(idx, N_FOLDS * len(TASKS))
    fold, t = divmod(rest, len(TASKS))
    if rep >= N_REPEATS or idx < 0:
        raise ValueError(f"index {idx} outside 0-{N_REPEATS * N_FOLDS * len(TASKS) - 1}")
    return rep, fold, TASKS[t]


def load_grid(root):
    g = pd.read_csv(root / GRID_FILE)[GRID_COLUMNS].drop_duplicates().sort_values("config_id").reset_index(drop=True)
    if len(g) != 24:
        raise RuntimeError(f"expected the 24-configuration frozen grid, found {len(g)}")
    return g


def task_rows(dev, test, task):
    if task.startswith("within_KEDAS_sent"):
        s_tr, s_te = (1, 2) if task.endswith("1to2") else (2, 1)
        return (f"Within_KEDAS_sent{s_tr}to{s_te}", "KEDAS",
                dev[(dev.corpus == "KEDAS") & (dev.kedas_sentence == s_tr)],
                [("KEDAS", test[(test.corpus == "KEDAS") & (test.kedas_sentence == s_te)])])
    if task.startswith("within_"):
        c = task.split("_", 1)[1]
        return "Within", c, dev[dev.corpus == c], [(c, test[test.corpus == c])]
    if task == "pooled":
        return "Pooled", "ALL_4", dev, [(c, test[test.corpus == c]) for c in CORPORA]
    c = task.split("_", 1)[1]
    return "LODO", "OTHER_3", dev[dev.corpus != c], [(c, test[test.corpus == c])]


def inner_folds(tr, rep, k):
    """Grouped inner 5-fold split of the outer training part, per corpus."""
    f = pd.Series(-1, index=tr.index)
    for c in tr.corpus.unique():
        sub = tr[tr.corpus == c]
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED + 100 * rep + k)
        for i, (_, va) in enumerate(sgkf.split(sub, sub.emotion, sub.group_id)):
            f.loc[sub.index[va]] = i
    return f


def uar(y, p):
    return float(np.mean([(p[y == c] == c).mean() for c in range(4) if (y == c).any()]))


def evaluate_config(tr, feats, params, folds):
    oof = pd.Series(-1, index=tr.index)
    fold_f1, fold_uar, trees = [], [], []
    for f in range(5):
        fit_part, val = tr[folds != f], tr[folds == f]
        m = fit_catboost(fit_part, feats, {**params, "iterations": MAX_ITER}, eval_set=val,
                         early_stopping_rounds=EARLY_STOP)
        p = np.asarray(m.predict(val[feats])).reshape(-1).astype(int)
        oof.loc[val.index] = p
        fold_f1.append(f1_codes(val.y.to_numpy(), p))
        fold_uar.append(uar(val.y.to_numpy(), p))
        trees.append(m.get_best_iteration() + 1)
    corpora = tr.corpus.unique()
    if len(corpora) == 1:
        score, score_uar = np.mean(fold_f1), np.mean(fold_uar)
    else:
        per_f1 = [f1_codes(tr.y[tr.corpus == c].to_numpy(), oof[tr.corpus == c].to_numpy().astype(int)) for c in corpora]
        per_uar = [uar(tr.y[tr.corpus == c].to_numpy(), oof[tr.corpus == c].to_numpy().astype(int)) for c in corpora]
        score, score_uar = np.mean(per_f1), np.mean(per_uar)
    return dict(score_macro_f1=float(score), score_uar=float(score_uar), fold_macro_f1_sd=float(np.std(fold_f1)),
                final_trees=int(np.median(trees)), fold_trees=trees)


def run(idx, root):
    t0 = time.time()
    rep, k, task = decode(idx)
    data, feats = load_data(root)
    data["fold"] = assign_folds(data, "speaker", rep)
    dev, test = data[data.fold != k], data[data.fold == k]
    regime, source, tr, tests = task_rows(dev, test, task)
    for c, te in tests:
        assert not set(tr.group_id) & set(te.group_id), f"speaker overlap with test {c}"
    folds = inner_folds(tr, rep, k)
    print(f"rep{rep} fold{k} {task}: training n={len(tr)}, speakers/groups={tr.group_id.nunique()}", flush=True)

    rows = []
    for _, g in load_grid(root).iterrows():
        params = dict(depth=int(g.depth), learning_rate=float(g.learning_rate), l2_leaf_reg=float(g.l2_leaf_reg),
                      random_strength=float(g.random_strength))
        rows.append(dict(config_id=g.config_id, **params, **evaluate_config(tr, feats, params, folds)))
        print(f"  {g.config_id}: {rows[-1]['score_macro_f1']:.4f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    grid = pd.DataFrame(rows).sort_values(
        ["score_macro_f1", "score_uar", "fold_macro_f1_sd", "depth", "learning_rate", "config_id"],
        ascending=[False, False, True, True, True, True]).reset_index(drop=True)
    best = grid.iloc[0]
    params = dict(depth=int(best.depth), learning_rate=float(best.learning_rate), l2_leaf_reg=float(best.l2_leaf_reg),
                  random_strength=float(best.random_strength), iterations=int(best.final_trees))
    model = fit_catboost(tr, feats, params)

    preds = [prediction_frame(model.predict_proba(te[feats]), te, regime, source, c) for c, te in tests]
    if regime == "Within":
        preds += [prediction_frame(model.predict_proba(test[test.corpus == t][feats]), test[test.corpus == t],
                                   "Cross", source, t) for t in CORPORA if t != source]
    out = root / OUT_DIR / f"rep{rep}" / f"fold{k}" / task
    out.mkdir(parents=True, exist_ok=True)
    pred = pd.concat(preds, ignore_index=True)
    pred.insert(0, "fold", k)
    pred.insert(0, "rep", rep)
    pred.to_csv(out / "predictions.csv", index=False)
    grid.to_csv(out / "inner_grid.csv", index=False)
    (out / "selection.json").write_text(json.dumps(dict(rep=rep, fold=k, task=task, selected=str(best.config_id),
                                                        params=params), indent=2))
    print(f"DONE rep{rep} fold{k} {task}: {best.config_id} in {(time.time() - t0) / 60:.1f} min", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--index", type=int, help="0-164; defaults to SLURM_ARRAY_TASK_ID")
    args = ap.parse_args()
    idx = args.index if args.index is not None else os.environ.get("SLURM_ARRAY_TASK_ID")
    if idx is None:
        raise SystemExit("Give --index or run as a Slurm array")
    run(int(idx), Path(args.root).resolve())


if __name__ == "__main__":
    main()
