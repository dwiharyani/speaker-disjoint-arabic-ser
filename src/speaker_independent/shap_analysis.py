#!/usr/bin/env python3
"""Step 5 - out-of-fold TreeSHAP for the locked models (speaker-level folds, repeat 0).

For one outer fold, the locked models of fixed_cv.py are refit on the same training part (identical
folds, configurations and seed, hence identical models) and exact TreeSHAP values are computed on the
held-out recordings:

  Within_<s>          the Within model of source s, on the test recordings of all four corpora
                      (own corpus = Within; other corpora = frozen source model, as in Cross)
  Pooled              on the test recordings of SAUDI, YSED and ERD-MA
  Pooled_KEDAS_sent   on KEDAS test recordings of the sentence not used in training (main protocol)
  LODO_<t>            on the test recordings of the held-out corpus t

For each recording only the absolute SHAP value of its TRUE class is kept (88 values), which is what
I_{j,c} = mean_{i: y_i = c} |phi_{j,c}(x_i)| (Eq. 5 of the manuscript) needs.

Array index = outer fold 0-4.  Output: results/shap/fold<k>/true_class_abs_shap.csv.gz
"""
import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from common import CORPORA, assign_folds, fit_catboost, load_data

REPEAT = 0
OUT_DIR = "results/shap"


def true_class_abs_shap(model, df, feats):
    from catboost import Pool
    sv = np.asarray(model.get_feature_importance(Pool(df[feats], label=df.y), type="ShapValues"))
    if sv.ndim != 3 or sv.shape[2] != len(feats) + 1:
        raise RuntimeError(f"unexpected SHAP shape {sv.shape}")
    phi = sv[np.arange(len(df)), df.y.to_numpy(), :len(feats)]
    return np.abs(phi)


def block(model, df, feats, model_name, regime):
    vals = true_class_abs_shap(model, df, feats)
    out = pd.DataFrame(vals, columns=feats)
    out.insert(0, "emotion", df.emotion.values)
    out.insert(0, "group_id", df.group_id.values)
    out.insert(0, "sample_key", df.sample_key.values)
    out.insert(0, "target_corpus", df.corpus.values)
    out.insert(0, "regime", regime)
    out.insert(0, "model", model_name)
    return out


def run(k, root, cfg):
    t0 = time.time()
    data, feats = load_data(root)
    data["fold"] = assign_folds(data, "speaker", REPEAT)
    dev, test = data[data.fold != k], data[data.fold == k]
    assert not set(dev.group_id) & set(test.group_id)
    print(f"fold{k}: training n={len(dev)}, test n={len(test)}", flush=True)
    parts = []
    for s in CORPORA:
        m = fit_catboost(dev[dev.corpus == s], feats, cfg["within"][s])
        parts.append(block(m, test, feats, f"Within_{s}", "Within/frozen"))
        print(f"  Within {s} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    m = fit_catboost(dev, feats, cfg["pooled"])
    parts.append(block(m, test[test.corpus != "KEDAS"], feats, "Pooled", "Pooled"))
    print(f"  Pooled ({(time.time() - t0) / 60:.1f} min)", flush=True)
    for s_tr, s_te in [(1, 2), (2, 1)]:
        kedas_tr = dev[(dev.corpus == "KEDAS") & (dev.kedas_sentence == s_tr)]
        te = test[(test.corpus == "KEDAS") & (test.kedas_sentence == s_te)]
        m = fit_catboost(pd.concat([dev[dev.corpus != "KEDAS"], kedas_tr]), feats, cfg["pooled"])
        parts.append(block(m, te, feats, f"Pooled_KEDAS_sent{s_tr}to{s_te}", "Pooled"))
    print(f"  Pooled KEDAS sentence-disjoint ({(time.time() - t0) / 60:.1f} min)", flush=True)
    for t in CORPORA:
        m = fit_catboost(dev[dev.corpus != t], feats, cfg["lodo"][t])
        parts.append(block(m, test[test.corpus == t], feats, f"LODO_{t}", "LODO"))
    print(f"  LODO ({(time.time() - t0) / 60:.1f} min)", flush=True)
    out = root / OUT_DIR / f"fold{k}"
    out.mkdir(parents=True, exist_ok=True)
    res = pd.concat(parts, ignore_index=True)
    res.insert(0, "fold", k)
    res.to_csv(out / "true_class_abs_shap.csv.gz", index=False, float_format="%.6g")
    print(f"DONE fold{k}: {len(res)} rows in {(time.time() - t0) / 60:.1f} min", flush=True)


def main():
    import json
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--config", required=True)
    ap.add_argument("--index", type=int, help="outer fold 0-4; defaults to SLURM_ARRAY_TASK_ID")
    args = ap.parse_args()
    idx = args.index if args.index is not None else os.environ.get("SLURM_ARRAY_TASK_ID")
    if idx is None or not 0 <= int(idx) <= 4:
        raise SystemExit("Give --index 0-4 or run as a Slurm array 0-4")
    run(int(idx), Path(args.root).resolve(), json.loads(Path(args.config).read_text()))


if __name__ == "__main__":
    main()
