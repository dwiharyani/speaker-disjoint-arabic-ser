#!/usr/bin/env python3
"""Step 12 - how many target-corpus speakers close the LODO gap? (speaker-level folds, repeat 0)

Starting from the LODO model of a target corpus t (training: the other corpora of the training folds), k
speaker groups of t are added to the training data, drawn at random from the target speakers of the
training folds; the test speakers of t (the outer test fold) are never added. k = 0 is LODO; k = "all" adds
every target speaker of the training folds. Each k > 0 is drawn three times (draw seeds 0-2). The LODO
configuration of t and model seed 42 are used throughout.

Targets: SAUDI, YSED, ERD-MA and KEDAS. KEDAS follows its sentence-disjoint main evaluation: an added KEDAS
speaker contributes only its sentence-a recordings and the test speakers are scored on sentence b, in both
directions (a -> b = 1 -> 2 and 2 -> 1), exactly as the sentence-disjoint Pooled KEDAS models. SAUDI groups
are emotion-specific clips, so an added SAUDI group contributes recordings of one emotion.

Array index = fold * 4 + target (targets SAUDI, YSED, ERDMA, KEDAS): 20 tasks.
Output: results/target_speakers/fold<k>_<target>/predictions.csv
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from common import SEED, assign_folds, fit_catboost, load_data, prediction_frame

REPEAT = 0
OUT_DIR = "results/target_speakers"
TARGETS = ["SAUDI", "YSED", "ERDMA", "KEDAS"]
K_GRID = [1, 2, 5, 10, 20]
DRAWS = 3


def run(index, root, cfg):
    t0 = time.time()
    k_fold, t = divmod(index, len(TARGETS))
    t = TARGETS[t]
    data, feats = load_data(root)
    data["fold"] = assign_folds(data, "speaker", REPEAT)
    dev, test = data[data.fold != k_fold], data[data.fold == k_fold]
    base = dev[dev.corpus != t]
    pool_all = dev[dev.corpus == t]
    groups = np.array(sorted(pool_all.group_id.unique()))
    assert not set(groups) & set(test[test.corpus == t].group_id)
    # (sentence added from the target pool, sentence tested); None = whole recordings
    splits = [(1, 2), (2, 1)] if t == "KEDAS" else [(None, None)]
    plan = [(0, 0)] + [(k, d) for k in K_GRID if k < len(groups) for d in range(DRAWS)] + [(len(groups), 0)]
    frames = []
    for k, draw in plan:
        rng = np.random.default_rng(SEED + 1000 * draw + k)
        add = rng.choice(groups, size=k, replace=False) if 0 < k < len(groups) else (groups if k else [])
        for a, b in splits:
            pool = pool_all if a is None else pool_all[pool_all.kedas_sentence == a]
            te = test[test.corpus == t] if b is None else test[(test.corpus == t) & (test.kedas_sentence == b)]
            tr = pd.concat([base, pool[pool.group_id.isin(add)]])
            m = fit_catboost(tr, feats, cfg["lodo"][t])
            frames.append(prediction_frame(m.predict_proba(te[feats]), te, "LODO+target", f"not {t} + {k}", t)
                          .assign(k=k, k_label="all" if k == len(groups) else str(k), draw=draw,
                                  sentences="all" if a is None else f"{a}to{b}",
                                  added_recordings=int(pool.group_id.isin(add).sum()),
                                  available_groups=len(groups), train_n=len(tr), corpus=t))
        print(f"  k={k} draw={draw} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    out = root / OUT_DIR / f"fold{k_fold}_{t}"
    out.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).assign(fold=k_fold).to_csv(out / "predictions.csv", index=False)
    print(f"DONE fold{k_fold} {t} in {(time.time() - t0) / 60:.1f} min", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".", help="project data root (contains features/ and results/)")
    ap.add_argument("--config", required=True, help="locked_hyperparameters.json")
    ap.add_argument("--index", type=int, help="0-19 = fold * 4 + target; defaults to SLURM_ARRAY_TASK_ID")
    args = ap.parse_args()
    idx = args.index if args.index is not None else os.environ.get("SLURM_ARRAY_TASK_ID")
    if idx is None:
        raise SystemExit("Give --index or run as a Slurm array 0-19")
    run(int(idx), Path(args.root).resolve(), json.loads(Path(args.config).read_text()))


if __name__ == "__main__":
    main()
