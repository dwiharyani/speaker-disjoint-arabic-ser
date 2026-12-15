#!/usr/bin/env python3
"""Step 8 - out-of-fold acoustic geometry and CatBoost leaf affinity (speaker-level folds, repeat 0).

For one outer fold, the Pooled and LODO models of fixed_cv.py are refit on the same training part
(identical folds, configuration and seed 42). KEDAS test recordings are scored with the sentence-disjoint
Pooled models of the main protocol (training: the other three corpora + the other KEDAS sentence).
For every held-out recording the script records:

  confidence margin   m_conf = p(1) - p(2), the two highest predicted class probabilities
  geometry margin     m_geo  = min_{k != y} ||z - mu_k|| - ||z - mu_y||, with z the recording scaled by the
                      mean and SD of the model's training recordings (missing values: training median)
                      and mu_c the training centroid of emotion c (all training corpora together)
  leaf affinity       every training recording of the model is passed through the fitted trees
                      (CatBoost calc_leaf_indexes); n_{t,l,c} counts training recordings of emotion c in
                      leaf l of tree t.  pi_{t,l,c} = (n_{t,l,c} + 1) / (sum_k n_{t,l,k} + 4) and
                      A_c(x) = (1/T) sum_t pi_{t,l_t(x),c}: every tree has the same weight 1/T.
                      leaf margin = A_y(x) - max_{k != y} A_k(x)

Checks written to results/geometry_leaf/fold<k>/audit.json:
  reconstruction   per model, the raw scores rebuilt from the leaves reached by each test recording
                   (sum over trees of the leaf values, times CatBoost scale, plus bias) against
                   CatBoost's own RawFormulaVal output; maximum absolute difference
  prediction match per model, maximum absolute difference between the class probabilities here and those
                   of step 1 (results/fixed_cv/speaker/rep0/fold<k>/predictions.csv), i.e. the refit
                   models are the evaluated ones

recordings.csv also keeps the class probabilities and the full affinity vector (aff_<emotion>) for the
label-free failure-detection analysis of step 10.

Array index = outer fold 0-4.  Output: results/geometry_leaf/fold<k>/{recordings.csv, audit.json}
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from common import CORPORA, EMOTIONS, PROB_COLUMNS, assign_folds, fit_catboost, load_data

REPEAT = 0
OUT_DIR = "results/geometry_leaf"
N_CLASSES = len(EMOTIONS)


def geometry_margin(tr, te, feats):
    med = tr[feats].median()
    xtr, xte = tr[feats].fillna(med), te[feats].fillna(med)
    mu, sd = xtr.mean(), xtr.std(ddof=0).replace(0, 1.0)
    ztr, zte = ((xtr - mu) / sd).to_numpy(), ((xte - mu) / sd).to_numpy()
    cent = np.stack([ztr[tr.y.to_numpy() == c].mean(axis=0) for c in range(N_CLASSES)])
    dist = np.linalg.norm(zte[:, None, :] - cent[None, :, :], axis=2)
    y = te.y.to_numpy()
    own = dist[np.arange(len(te)), y]
    other = dist.copy()
    other[np.arange(len(te)), y] = np.inf
    return other.min(axis=1) - own, other.argmin(axis=1)


def leaf_affinity(model, tr, te, feats):
    leaves_tr = np.asarray(model.calc_leaf_indexes(tr[feats]), dtype=np.int64)
    leaves_te = np.asarray(model.calc_leaf_indexes(te[feats]), dtype=np.int64)
    n_trees = leaves_tr.shape[1]
    max_leaf = int(max(leaves_tr.max(), leaves_te.max())) + 1
    counts = np.zeros((n_trees, max_leaf, N_CLASSES))
    trees = np.broadcast_to(np.arange(n_trees), leaves_tr.shape)
    np.add.at(counts, (trees, leaves_tr, tr.y.to_numpy()[:, None]), 1.0)
    pi = (counts + 1.0) / (counts.sum(axis=2, keepdims=True) + N_CLASSES)
    aff = pi[np.arange(n_trees)[None, :], leaves_te].mean(axis=1)   # (n_test, classes), equal tree weights
    y = te.y.to_numpy()
    own = aff[np.arange(len(te)), y]
    other = aff.copy()
    other[np.arange(len(te)), y] = -np.inf
    return aff, own - other.max(axis=1), leaves_te, n_trees


def reconstruction_error(model, te, feats, leaves_te):
    """Rebuild raw scores from leaf values; returns (max |diff|, layout) for the layout that matches."""
    values = np.asarray(model.get_leaf_values(), dtype=float)
    leaf_counts = np.asarray(model.get_tree_leaf_counts(), dtype=np.int64)
    try:
        scale, bias = model.get_scale_and_bias()
    except AttributeError:          # older CatBoost: no scale/bias (scale 1, bias 0)
        scale, bias = 1.0, 0.0
    bias = np.broadcast_to(np.asarray(bias, dtype=float), (N_CLASSES,))
    native = np.asarray(model.predict(te[feats], prediction_type="RawFormulaVal"), dtype=float)
    starts = np.concatenate([[0], np.cumsum(leaf_counts * N_CLASSES)[:-1]])
    best = (np.inf, None)
    for layout in ["leaf-major", "class-major"]:
        raw = np.zeros((len(te), N_CLASSES))
        for t in range(len(leaf_counts)):
            l = leaves_te[:, t]
            for c in range(N_CLASSES):
                pos = starts[t] + (l * N_CLASSES + c if layout == "leaf-major" else c * leaf_counts[t] + l)
                raw[:, c] += values[pos]
        err = float(np.abs(scale * raw + bias - native).max())
        if err < best[0]:
            best = (err, layout)
    return best


def describe(model, tr, te, feats, regime):
    P = np.asarray(model.predict_proba(te[feats]))
    srt = np.sort(P, axis=1)
    gm, nearest = geometry_margin(tr, te, feats)
    aff, lm, leaves_te, n_trees = leaf_affinity(model, tr, te, feats)
    rec_err, layout = reconstruction_error(model, te, feats, leaves_te)
    y = te.y.to_numpy()
    out = pd.DataFrame(dict(
        regime=regime, corpus=te.corpus.to_numpy(), sample_key=te.sample_key.to_numpy(),
        group_id=te.group_id.to_numpy(), emotion=te.emotion.to_numpy(), y=y,
        predicted=[EMOTIONS[i] for i in P.argmax(axis=1)], correct=P.argmax(axis=1) == y,
        p_top1=srt[:, -1], p_top2=srt[:, -2], confidence_margin=srt[:, -1] - srt[:, -2],
        geometry_margin=gm, nearest_competing_centroid=[EMOTIONS[i] for i in nearest],
        leaf_affinity_true=aff[np.arange(len(te)), y], leaf_margin=lm,
        leaf_argmax=[EMOTIONS[i] for i in aff.argmax(axis=1)]))
    for j, c in enumerate(PROB_COLUMNS):
        out[c] = P[:, j]
    for j, e in enumerate(EMOTIONS):          # full leaf-affinity vector (label-free analyses, step 10)
        out[f"aff_{e}"] = aff[:, j]
    audit = dict(regime=regime, train_n=int(len(tr)), test_n=int(len(te)), trees=int(n_trees),
                 tree_weight="equal (1/T)", reconstruction_max_abs_diff=rec_err, leaf_value_layout=layout)
    return out, audit


def prediction_match(root, k, frames):
    p = root / "results/fixed_cv/speaker" / f"rep{REPEAT}" / f"fold{k}" / "predictions.csv"
    if not p.exists():
        return {}
    ref = pd.read_csv(p)
    if "model_seed" in ref.columns:
        ref = ref[ref.model_seed == 42]
    out = {}
    for regime, fr in frames.groupby("regime"):
        base, target = (regime.split("@") + [None])[:2]
        r = ref[(ref.regime == base) & ((ref.target_corpus == target) if target else True)]
        m = fr.merge(r[["sample_key"] + PROB_COLUMNS], on="sample_key", suffixes=("", "_ref"))
        if m.empty:
            continue
        diff = max(float(np.abs(m[c] - m[c + "_ref"]).max()) for c in PROB_COLUMNS)
        out[regime] = dict(matched=int(len(m)), of=int(len(fr)), max_abs_prob_diff=diff)
    return out


def run(k, root, cfg):
    t0 = time.time()
    data, feats = load_data(root)
    data["fold"] = assign_folds(data, "speaker", REPEAT)
    dev, test = data[data.fold != k], data[data.fold == k]
    assert not set(dev.group_id) & set(test.group_id), "speaker overlap between training and test"
    frames, audits = [], []

    m = fit_catboost(dev, feats, cfg["pooled"])
    fr, au = describe(m, dev, test[test.corpus != "KEDAS"], feats, "Pooled")
    frames.append(fr); audits.append(au)
    for a, b in [(1, 2), (2, 1)]:
        tr = pd.concat([dev[dev.corpus != "KEDAS"], dev[(dev.corpus == "KEDAS") & (dev.kedas_sentence == a)]])
        te = test[(test.corpus == "KEDAS") & (test.kedas_sentence == b)]
        m = fit_catboost(tr, feats, cfg["pooled"])
        fr, au = describe(m, tr, te, feats, f"Pooled_KEDAS_sent{a}to{b}")
        frames.append(fr); audits.append(au)
    print(f"  Pooled ({(time.time() - t0) / 60:.1f} min)", flush=True)
    for t in CORPORA:
        tr = dev[dev.corpus != t]
        m = fit_catboost(tr, feats, cfg["lodo"][t])
        fr, au = describe(m, tr, test[test.corpus == t], feats, f"LODO@{t}")
        frames.append(fr); audits.append(au)
    print(f"  LODO ({(time.time() - t0) / 60:.1f} min)", flush=True)

    frames = pd.concat(frames, ignore_index=True)
    frames["fold"] = k
    match = prediction_match(root, k, frames)
    out = root / OUT_DIR / f"fold{k}"
    out.mkdir(parents=True, exist_ok=True)
    frames.to_csv(out / "recordings.csv", index=False)
    (out / "audit.json").write_text(json.dumps(dict(models=audits, prediction_match=match), indent=2))
    for au in audits:
        print(f"  {au['regime']}: trees={au['trees']} reconstruction max|diff|={au['reconstruction_max_abs_diff']:.2e}"
              f" ({au['leaf_value_layout']})")
    for r, v in match.items():
        print(f"  {r}: probabilities vs step 1 max|diff|={v['max_abs_prob_diff']:.2e} ({v['matched']}/{v['of']})")
    print(f"DONE fold{k} in {(time.time() - t0) / 60:.1f} min", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".", help="project data root (contains features/ and results/)")
    ap.add_argument("--config", required=True, help="locked_hyperparameters.json")
    ap.add_argument("--index", type=int, help="outer fold 0-4; defaults to SLURM_ARRAY_TASK_ID")
    args = ap.parse_args()
    idx = args.index if args.index is not None else os.environ.get("SLURM_ARRAY_TASK_ID")
    if idx is None:
        raise SystemExit("Give --index or run as a Slurm array 0-4")
    run(int(idx), Path(args.root).resolve(), json.loads(Path(args.config).read_text()))


if __name__ == "__main__":
    main()
