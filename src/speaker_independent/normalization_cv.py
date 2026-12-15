#!/usr/bin/env python3
"""Step 11 - does simple feature normalization close the Pooled-LODO gap? (speaker-level folds, repeat 0)

The Pooled and LODO models of fixed_cv.py are refit (same folds, locked configurations, seed 42) on normalized
descriptors. Two label-free normalizations, both standard in speech emotion recognition:

  corpus   every descriptor is z-scored within its corpus, using all recordings of that corpus (for a LODO
           target this uses the unlabeled target recordings: transductive, no labels)
  speaker  every descriptor is z-scored within each speaker group (group_id), using all recordings of that
           speaker (unlabeled); SAUDI groups are clips

Missing values are filled with the corpus median before scaling; constant descriptors become 0.
The raw (unnormalized) predictions of the same folds, configuration and seed come from step 8.

Array index = outer fold 0-4.  Output: results/normalization/fold<k>/predictions.csv
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from common import CORPORA, assign_folds, fit_catboost, load_data, prediction_frame

REPEAT = 0
OUT_DIR = "results/normalization"
VARIANTS = ["corpus", "speaker"]


def normalize(data, feats, by):
    x = data[feats].copy()
    x = x.fillna(x.groupby(data.corpus).transform("median")).fillna(0.0)
    g = x.groupby(data[by])
    mu, sd = g.transform("mean"), g.transform("std", ddof=0)
    out = data.copy()
    out[feats] = ((x - mu) / sd.where(sd > 0, 1.0)).where(sd > 0, 0.0)
    return out


def run(k, root, cfg):
    t0 = time.time()
    raw, feats = load_data(root)
    raw["fold"] = assign_folds(raw, "speaker", REPEAT)
    frames = []
    for variant in VARIANTS:
        data = normalize(raw, feats, "corpus" if variant == "corpus" else "group_id")
        dev, test = data[data.fold != k], data[data.fold == k]
        assert not set(dev.group_id) & set(test.group_id)
        m = fit_catboost(dev, feats, cfg["pooled"])
        te = test[test.corpus != "KEDAS"]
        frames.append(prediction_frame(m.predict_proba(te[feats]), te, "Pooled", "ALL", te.corpus.values)
                      .assign(variant=variant, corpus=te.corpus.values))
        for a, b in [(1, 2), (2, 1)]:
            tr = pd.concat([dev[dev.corpus != "KEDAS"], dev[(dev.corpus == "KEDAS") & (dev.kedas_sentence == a)]])
            te = test[(test.corpus == "KEDAS") & (test.kedas_sentence == b)]
            m = fit_catboost(tr, feats, cfg["pooled"])
            frames.append(prediction_frame(m.predict_proba(te[feats]), te, f"Pooled_KEDAS_sent{a}to{b}", "ALL",
                                           "KEDAS").assign(variant=variant, corpus="KEDAS"))
        for t in CORPORA:
            tr, te = dev[dev.corpus != t], test[test.corpus == t]
            m = fit_catboost(tr, feats, cfg["lodo"][t])
            frames.append(prediction_frame(m.predict_proba(te[feats]), te, "LODO", f"not {t}", t)
                          .assign(variant=variant, corpus=t))
        print(f"  {variant} done ({(time.time() - t0) / 60:.1f} min)", flush=True)
    out = root / OUT_DIR / f"fold{k}"
    out.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).assign(fold=k).to_csv(out / "predictions.csv", index=False)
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
