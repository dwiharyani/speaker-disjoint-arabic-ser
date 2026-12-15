#!/usr/bin/env python3
"""Step 1 - 5-fold cross-validation with the LOCKED CatBoost configurations of the manuscript.

Nothing is tuned: every model uses configs/speaker_independent/locked_hyperparameters.json
(depth, learning rate, l2, random strength, final tree budget). Two fold protocols are run with
identical models, so they differ only in how recordings are assigned to folds:

  recording : recordings split at random (a speaker can appear in training and test)
  speaker   : speakers/groups split (never in training and test together)

Per fold:
  Within x4 (+ Cross: the frozen Within model on the other three corpora, + a 1-NN baseline)
  Pooled, LODO x4
  speaker protocol only:
  - KEDAS speaker- AND sentence-disjoint: train on one of the two sentences per emotion, test on the
    other, for Within-KEDAS and for Pooled (KEDAS part of training restricted to the training
    sentence; the other three corpora unchanged)
  - model seeds 43 and 44 for Pooled, Pooled-KEDAS-sentence-disjoint and LODO (seed 42 is the main run)
  - size-matched control: Pooled trained on a random subset of its training data with exactly as
    many recordings as the LODO training set of that target (3 draws, seeds 42/43/44); for KEDAS the
    pool is the sentence-disjoint one

Array index = (protocol_id * 3 + repeat) * 5 + fold  ->  0-14 recording, 15-29 speaker.
Output: results/fixed_cv/<protocol>/rep<r>/fold<k>/predictions.csv
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from common import CORPORA, N_FOLDS, SEED, assign_folds, fit_catboost, load_data, prediction_frame

PROTOCOLS = ["recording", "speaker"]
N_REPEATS = 3
OUT_DIR = "results/fixed_cv"
N_TASKS = len(PROTOCOLS) * N_REPEATS * N_FOLDS
MODEL_SEEDS = [SEED, SEED + 1, SEED + 2]


def decode(idx):
    if not 0 <= idx < N_TASKS:
        raise ValueError(f"index {idx} outside 0-{N_TASKS - 1}")
    rest, fold = divmod(idx, N_FOLDS)
    proto, rep = divmod(rest, N_REPEATS)
    return PROTOCOLS[proto], rep, fold


def one_nn(tr, te, feats):
    med = tr[feats].median()
    sc = StandardScaler().fit(tr[feats].fillna(med))
    knn = KNeighborsClassifier(1).fit(sc.transform(tr[feats].fillna(med)), tr.y)
    return np.eye(4)[knn.predict(sc.transform(te[feats].fillna(med)))]


def run(idx, root, cfg):
    t0 = time.time()
    protocol, rep, k = decode(idx)
    data, feats = load_data(root)
    data["fold"] = assign_folds(data, protocol, rep)
    dev, test = data[data.fold != k], data[data.fold == k]
    if protocol == "speaker":
        assert not set(dev.group_id) & set(test.group_id), "speaker overlap between training and test"
    print(f"{protocol} rep{rep} fold{k}: training n={len(dev)}, test n={len(test)}", flush=True)

    def tick(msg):
        print(f"  {msg} ({(time.time() - t0) / 60:.1f} min)", flush=True)

    preds = []
    for c in CORPORA:
        tr = dev[dev.corpus == c]
        m = fit_catboost(tr, feats, cfg["within"][c])
        for t in CORPORA:
            te = test[test.corpus == t]
            preds.append(prediction_frame(m.predict_proba(te[feats]), te, "Within" if t == c else "Cross", c, t))
        te = test[test.corpus == c]
        preds.append(prediction_frame(one_nn(tr, te, feats), te, "Within_1NN", c, c))
        tick(f"Within {c} + Cross + 1-NN")
    m = fit_catboost(dev, feats, cfg["pooled"])
    for t in CORPORA:
        te = test[test.corpus == t]
        preds.append(prediction_frame(m.predict_proba(te[feats]), te, "Pooled", "ALL_4", t))
    tick("Pooled")
    for t in CORPORA:
        m = fit_catboost(dev[dev.corpus != t], feats, cfg["lodo"][t])
        te = test[test.corpus == t]
        preds.append(prediction_frame(m.predict_proba(te[feats]), te, "LODO", "OTHER_3", t))
    tick("LODO")
    if protocol == "speaker":
        for s_tr, s_te in [(1, 2), (2, 1)]:
            kedas_tr = dev[(dev.corpus == "KEDAS") & (dev.kedas_sentence == s_tr)]
            te = test[(test.corpus == "KEDAS") & (test.kedas_sentence == s_te)]
            m = fit_catboost(kedas_tr, feats, cfg["within"]["KEDAS"])
            preds.append(prediction_frame(m.predict_proba(te[feats]), te, f"Within_KEDAS_sent{s_tr}to{s_te}",
                                          "KEDAS", "KEDAS"))
            m = fit_catboost(pd.concat([dev[dev.corpus != "KEDAS"], kedas_tr]), feats, cfg["pooled"])
            preds.append(prediction_frame(m.predict_proba(te[feats]), te, f"Pooled_KEDAS_sent{s_tr}to{s_te}",
                                          "ALL_4", "KEDAS"))
        tick("KEDAS sentence-disjoint Within + Pooled")

        for seed in MODEL_SEEDS[1:]:
            m = fit_catboost(dev, feats, cfg["pooled"], seed=seed)
            for t in CORPORA:
                te = test[test.corpus == t]
                preds.append(prediction_frame(m.predict_proba(te[feats]), te, "Pooled", "ALL_4", t, seed))
            for s_tr, s_te in [(1, 2), (2, 1)]:
                kedas_tr = dev[(dev.corpus == "KEDAS") & (dev.kedas_sentence == s_tr)]
                te = test[(test.corpus == "KEDAS") & (test.kedas_sentence == s_te)]
                m = fit_catboost(pd.concat([dev[dev.corpus != "KEDAS"], kedas_tr]), feats, cfg["pooled"], seed=seed)
                preds.append(prediction_frame(m.predict_proba(te[feats]), te, f"Pooled_KEDAS_sent{s_tr}to{s_te}",
                                              "ALL_4", "KEDAS", seed))
            for t in CORPORA:
                m = fit_catboost(dev[dev.corpus != t], feats, cfg["lodo"][t], seed=seed)
                te = test[test.corpus == t]
                preds.append(prediction_frame(m.predict_proba(te[feats]), te, "LODO", "OTHER_3", t, seed))
        tick("model seeds 43/44 for Pooled and LODO")

        for t in CORPORA:
            n_lodo = int((dev.corpus != t).sum())
            if t == "KEDAS":
                pools = [(f"_KEDAS_sent{a}to{b}",
                          pd.concat([dev[dev.corpus != "KEDAS"], dev[(dev.corpus == "KEDAS") & (dev.kedas_sentence == a)]]),
                          test[(test.corpus == "KEDAS") & (test.kedas_sentence == b)]) for a, b in [(1, 2), (2, 1)]]
            else:
                pools = [("", dev, test[test.corpus == t])]
            for seed in MODEL_SEEDS:
                for suffix, pool, te in pools:
                    sub = pool.sample(n=min(n_lodo, len(pool)), random_state=seed)
                    m = fit_catboost(sub, feats, cfg["pooled"], seed=seed)
                    fr = prediction_frame(m.predict_proba(te[feats]), te, f"Pooled_size_matched{suffix}",
                                          "SIZE_MATCHED", t, seed)
                    fr["train_n"] = len(sub)
                    fr["lodo_train_n"] = n_lodo
                    fr["pooled_train_n"] = len(pool)
                    preds.append(fr)
        tick("size-matched Pooled control")

    pred = pd.concat(preds, ignore_index=True)
    pred.insert(0, "fold", k)
    pred.insert(0, "rep", rep)
    pred.insert(0, "protocol", protocol)
    out = root / OUT_DIR / protocol / f"rep{rep}" / f"fold{k}"
    out.mkdir(parents=True, exist_ok=True)
    pred.to_csv(out / "predictions.csv", index=False)
    (out / "hyperparameters_used.json").write_text(json.dumps(cfg, indent=2))
    print(f"DONE {protocol} rep{rep} fold{k} in {(time.time() - t0) / 60:.1f} min", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".", help="project data root (contains features/ and results/)")
    ap.add_argument("--config", required=True, help="locked_hyperparameters.json")
    ap.add_argument("--index", type=int, help="0-29; defaults to SLURM_ARRAY_TASK_ID")
    args = ap.parse_args()
    idx = args.index if args.index is not None else os.environ.get("SLURM_ARRAY_TASK_ID")
    if idx is None:
        raise SystemExit("Give --index or run as a Slurm array 0-29")
    cfg = json.loads(Path(args.config).read_text())
    for part in ["within", "pooled", "lodo"]:
        if part not in cfg:
            raise SystemExit(f"config is missing '{part}'")
    run(int(idx), Path(args.root).resolve(), cfg)


if __name__ == "__main__":
    main()
