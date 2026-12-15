"""Shared definitions for the speaker-independent evaluation of the four Arabic SER corpora.

Every script in this folder takes --root, the project data root that contains
  features/final_v1/{ysed,erdma,kedas}_egemaps88_v1.csv
  features/external_v1/saudi_egemaps88_v1.csv
and writes its outputs under <root>/results/. Speech, features and results are not part of
the repository (see docs/DATA_ACCESS.md).
"""
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

SEED = 42
EMOTIONS = ["Angry", "Happy", "Neutral", "Sad"]
LABEL = {e: i for i, e in enumerate(EMOTIONS)}
CORPORA = ["SAUDI", "YSED", "ERDMA", "KEDAS"]
FEATURE_FILES = {
    "SAUDI": "features/external_v1/saudi_egemaps88_v1.csv",
    "YSED": "features/final_v1/ysed_egemaps88_v1.csv",
    "ERDMA": "features/final_v1/erdma_egemaps88_v1.csv",
    "KEDAS": "features/final_v1/kedas_egemaps88_v1.csv",
}
ID_COLUMNS = {"corpus", "sample_key", "sample_id", "original_id", "emotion", "canonical_path", "outer_split",
              "acoustic_cv_fold", "xlsr_inner_split", "cite_sp7_role", "label_id"}
GROUP_DIR = "results/speaker_groups"
GROUP_MANIFEST = f"{GROUP_DIR}/group_manifest.csv"
EXCLUDED = f"{GROUP_DIR}/excluded_recordings.csv"
N_FOLDS = 5
PROB_COLUMNS = [f"prob_{e}" for e in EMOTIONS]


# ------------------------------------------------------------------ data
def feature_names(root):
    cols = pd.read_csv(root / FEATURE_FILES["KEDAS"], nrows=0).columns.tolist()
    names = [c for c in cols if c not in ID_COLUMNS]
    if len(names) != 88 or len(set(names)) != 88:
        raise RuntimeError(f"Expected 88 eGeMAPS feature columns, found {len(names)}")
    return names


def load_data(root):
    """All recordings except the exact duplicates listed by step 0: 88 features + group_id, kedas_sentence,
    original split, integer label y."""
    man = pd.read_csv(root / GROUP_MANIFEST, dtype={"sample_key": str})
    if (root / EXCLUDED).exists():
        ex = pd.read_csv(root / EXCLUDED, dtype={"sample_key": str})
        drop = set(zip(ex.corpus, ex.sample_key))
        man = man[[(c, k) not in drop for c, k in zip(man.corpus, man.sample_key)]].reset_index(drop=True)
    feats = feature_names(root)
    parts = []
    for corpus in CORPORA:
        df = pd.read_csv(root / FEATURE_FILES[corpus])
        key = "sample_key" if "sample_key" in df.columns else "sample_id"
        missing = [f for f in feats if f not in df.columns]
        if missing:
            raise RuntimeError(f"{corpus}: missing features {missing[:5]}")
        df = df[[key] + feats].rename(columns={key: "sample_key"})
        df["sample_key"] = df["sample_key"].astype(str)
        merged = man[man.corpus == corpus].merge(df, on="sample_key", how="left", validate="one_to_one")
        if merged[feats].isna().all(axis=1).any():
            raise RuntimeError(f"{corpus}: manifest rows without features")
        parts.append(merged)
    data = pd.concat(parts, ignore_index=True)
    data["y"] = data["emotion"].map(LABEL)
    return data, feats


# ------------------------------------------------------------------ folds
def assign_folds(data, protocol, rep):
    """5 folds per corpus.

    recording : StratifiedKFold over recordings (one speaker can be in train and test)
    speaker   : StratifiedGroupKFold over speakers/groups (never in train and test together).
                Group labels are randomly re-coded per repeat so that repeats differ even when all
                groups have the same label composition (KEDAS: 2 recordings x 4 emotions each).
    """
    rng = np.random.default_rng(SEED + rep)
    fold = pd.Series(-1, index=data.index)
    for c in CORPORA:
        sub = data[data.corpus == c]
        if protocol == "recording":
            parts = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED + rep).split(sub, sub.emotion)
        elif protocol == "speaker":
            uniq = sub.group_id.unique()
            code = dict(zip(uniq, rng.permutation(len(uniq))))
            parts = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=SEED + rep).split(
                sub, sub.emotion, sub.group_id.map(code).to_numpy())
        else:
            raise ValueError(protocol)
        for k, (_, te) in enumerate(parts):
            fold.loc[sub.index[te]] = k
    assert (fold >= 0).all()
    return fold


# ------------------------------------------------------------------ models
def threads():
    return int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))


def fit_catboost(tr, feats, params, eval_set=None, early_stopping_rounds=None, seed=SEED):
    from catboost import CatBoostClassifier
    model = CatBoostClassifier(loss_function="MultiClass", random_seed=seed, allow_writing_files=False, verbose=0,
                               thread_count=threads(), depth=int(params["depth"]),
                               learning_rate=float(params["learning_rate"]),
                               l2_leaf_reg=float(params["l2_leaf_reg"]),
                               random_strength=float(params["random_strength"]),
                               iterations=int(params["iterations"]))
    if eval_set is None:
        model.fit(tr[feats], tr.y)
    else:
        model.fit(tr[feats], tr.y, eval_set=(eval_set[feats], eval_set.y), early_stopping_rounds=early_stopping_rounds)
    return model


def prediction_frame(P, df, regime, source, target, model_seed=SEED):
    out = pd.DataFrame({"regime": regime, "source_corpus": source, "target_corpus": target, "model_seed": model_seed,
                        "sample_key": df.sample_key.values, "group_id": df.group_id.values,
                        "true_emotion": df.emotion.values,
                        "predicted_emotion": [EMOTIONS[i] for i in np.asarray(P).argmax(1)]})
    for i, e in enumerate(EMOTIONS):
        out[f"prob_{e}"] = np.asarray(P)[:, i]
    return out


# ------------------------------------------------------------------ metrics
def f1_codes(y, p):
    cm = np.bincount(y * 4 + p, minlength=16).reshape(4, 4)
    tp = np.diag(cm).astype(float)
    denom = cm.sum(0) + cm.sum(1)
    return np.divide(2 * tp, denom, out=np.zeros(4), where=denom > 0).mean()


def ece(conf, correct, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, bins - 1)
    return float(sum(abs(correct[idx == b].mean() - conf[idx == b].mean()) * (idx == b).mean()
                     for b in range(bins) if (idx == b).any()))


def point_metrics(d):
    y = d.true_emotion.map(LABEL).to_numpy()
    p = d.predicted_emotion.map(LABEL).to_numpy()
    P = d[PROB_COLUMNS].to_numpy()
    rec = [(p[y == c] == c).mean() for c in range(4) if (y == c).any()]
    return dict(macro_f1=f1_codes(y, p), accuracy=float((y == p).mean()), uar=float(np.mean(rec)),
                ece=ece(P.max(1), (y == p).astype(float)),
                brier=float(((P - np.eye(4)[y]) ** 2).sum(1).mean()),
                nll=float(-np.log(np.clip(P[np.arange(len(y)), y], 1e-12, None)).mean()))


def _fast_ece(conf, correct, bins=10):
    idx = np.clip(np.digitize(conf, np.linspace(0, 1, bins + 1)[1:-1], right=True), 0, bins - 1)
    n = np.bincount(idx, minlength=bins)
    s_conf = np.bincount(idx, weights=conf, minlength=bins)
    s_acc = np.bincount(idx, weights=correct, minlength=bins)
    ok = n > 0
    return float(np.abs(s_acc[ok] - s_conf[ok]).sum() / len(conf))


def bootstrap_ci(d, rng, n_boot=1000):
    """95% CIs of the repeat-averaged Macro-F1, accuracy and ECE, resampling speakers/groups with replacement.

    Macro-F1 and accuracy use percentile intervals. Binned ECE is biased upwards in resamples (empty and sparse
    bins), so its percentile interval can sit above the point estimate; the ECE interval is therefore shifted by
    the estimated bootstrap bias (mean of the resamples minus the point estimate): [q2.5 - bias, q97.5 - bias],
    truncated at 0.
    """
    per_rep = []
    for _, s in d.groupby("rep"):
        y = s.true_emotion.map(LABEL).to_numpy()
        p = s.predicted_emotion.map(LABEL).to_numpy()
        conf = s[PROB_COLUMNS].to_numpy().max(1)
        g = s.group_id.to_numpy(dtype=str)
        per_rep.append((y, p, conf, {k: np.flatnonzero(g == k) for k in np.unique(g)}))
    groups = np.array(sorted(per_rep[0][3]))
    point_ece = np.mean([_fast_ece(conf, (y == p).astype(float)) for y, p, conf, _ in per_rep])
    vals = np.zeros((n_boot, 3))
    for b in range(n_boot):
        draw = rng.choice(groups, size=len(groups), replace=True)
        v = []
        for y, p, conf, pos in per_rep:
            idx = np.concatenate([pos[k] for k in draw if k in pos])
            corr = (y[idx] == p[idx]).astype(float)
            v.append((f1_codes(y[idx], p[idx]), corr.mean(), _fast_ece(conf[idx], corr)))
        vals[b] = np.mean(v, axis=0)
    lo, hi = np.percentile(vals, [2.5, 97.5], axis=0)
    return dict(f1_ci_low=lo[0], f1_ci_high=hi[0], accuracy_ci_low=lo[1], accuracy_ci_high=hi[1],
                ece_ci_low=max(0.0, lo[2] - (vals[:, 2].mean() - point_ece)),
                ece_ci_high=hi[2] - (vals[:, 2].mean() - point_ece))


def evaluate(d, rng):
    """Repeat-averaged metrics + speaker-bootstrap CIs for one set of out-of-fold predictions."""
    per = pd.DataFrame([point_metrics(s) for _, s in d.groupby("rep")])
    out = dict(n=int(len(d) / d.rep.nunique()), groups=d.group_id.nunique(), repeats=d.rep.nunique(),
               **per.mean().to_dict())
    out["macro_f1_sd_repeats"] = per.macro_f1.std(ddof=1) if len(per) > 1 else np.nan
    out.update(bootstrap_ci(d, rng))
    return out


def fmt3(x):
    return f"{x:.3f}"


def fmt_ci(value, low, high):
    """Uniform number format of the manuscript: three decimals, 95% CI in brackets."""
    return f"{value:.3f} [{low:.3f}, {high:.3f}]"
