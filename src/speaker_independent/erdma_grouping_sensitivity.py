#!/usr/bin/env python3
"""Step 14 - is the ERD-MA result sensitive to how speakers are grouped?

The ERD-MA file names are Emotion_Gender_Age_UserID_SampleNumber. The data article calls UserID "a numeric
identifier assigned to each speaker" but does not say whether it is unique across the corpus or only within a
gender-age group; in the files it takes only the values 1-5. The main analysis groups ERD-MA speakers by
gender + age + UserID. This step repeats the ERD-MA analyses with the conservative grouping gender + age:
merging possibly different people can only make the evaluation stricter, never leakier.

For each repeat (0-2) and outer fold, ERD-MA folds are rebuilt with the conservative groups (the other corpora
keep the folds of the main analysis) and the following are refit with the locked configurations, seed 42:
  Within ERD-MA (CatBoost), Within ERD-MA 1-NN, and the Pooled model scored on ERD-MA
  (training: the training folds of all four corpora, as the main Pooled model).
LODO and Cross are not affected (ERD-MA is either the whole target or the whole source).

Also reported: under the main grouping, the share of ERD-MA test recordings whose gender + age also occurs in the
training folds (the recordings that could still be affected if UserID is not a person identifier).

Data checks in the same report: emotion label (folder) against the emotion prefix of the file name, file names
with a random suffix, and exact duplicates of the 88-descriptor vector (with their labels and groups).

Output: results/erdma_grouping/{predictions.csv, erdma_grouping.md, label_vs_filename.csv, duplicates.csv}
"""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from common import N_FOLDS, SEED, assign_folds, evaluate, fit_catboost, load_data, prediction_frame

OUT_DIR = "results/erdma_grouping"
REPEATS = [0, 1, 2]


def conservative(group_id):
    m = re.match(r"(ERDMA_[A-Za-z]+_age\d+)_u\d+$", group_id)
    return m.group(1) if m else group_id


def one_nn(tr, te, feats):
    med = tr[feats].median()
    sc = StandardScaler().fit(tr[feats].fillna(med))
    knn = KNeighborsClassifier(1).fit(sc.transform(tr[feats].fillna(med)), tr.y)
    return np.eye(4)[knn.predict(sc.transform(te[feats].fillna(med)))]


def erdma_folds(sub, rep):
    rng = np.random.default_rng(SEED + 100 + rep)
    uniq = sub.cons_group.unique()
    code = dict(zip(uniq, rng.permutation(len(uniq))))
    fold = pd.Series(-1, index=sub.index)
    parts = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=SEED + rep).split(
        sub, sub.emotion, sub.cons_group.map(code).to_numpy())
    for k, (_, te) in enumerate(parts):
        fold.loc[sub.index[te]] = k
    return fold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".", help="project data root (contains features/ and results/)")
    ap.add_argument("--config", required=True, help="locked_hyperparameters.json")
    args = ap.parse_args()
    root = Path(args.root).resolve()
    cfg = json.loads(Path(args.config).read_text())
    out = root / OUT_DIR
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    data, feats = load_data(root)
    is_e = data.corpus == "ERDMA"
    data["cons_group"] = np.where(is_e, data.group_id.map(conservative), data.group_id)
    frames, exposure = [], []
    for rep in REPEATS:
        main_fold = assign_folds(data, "speaker", rep)
        # residual exposure under the main grouping
        e = data[is_e].assign(fold=main_fold[is_e])
        for k in range(N_FOLDS):
            tr_ga = set(e[e.fold != k].cons_group)
            te = e[e.fold == k]
            exposure.append(dict(rep=rep, fold=k, test_n=len(te), shared_gender_age=int(te.cons_group.isin(tr_ga).sum())))
        fold = main_fold.copy()
        fold[is_e] = erdma_folds(data[is_e], rep)
        d = data.assign(fold=fold)
        for k in range(N_FOLDS):
            dev, test = d[d.fold != k], d[d.fold == k]
            tr_e, te_e = dev[dev.corpus == "ERDMA"], test[test.corpus == "ERDMA"]
            assert not set(tr_e.cons_group) & set(te_e.cons_group)
            m = fit_catboost(tr_e, feats, cfg["within"]["ERDMA"])
            frames.append(prediction_frame(m.predict_proba(te_e[feats]), te_e, "Within", "ERDMA", "ERDMA").assign(rep=rep))
            frames.append(prediction_frame(one_nn(tr_e, te_e, feats), te_e, "Within_1NN", "ERDMA", "ERDMA").assign(rep=rep))
            m = fit_catboost(dev, feats, cfg["pooled"])
            frames.append(prediction_frame(m.predict_proba(te_e[feats]), te_e, "Pooled", "ALL_4", "ERDMA").assign(rep=rep))
            print(f"rep{rep} fold{k} done ({(time.time() - t0) / 60:.1f} min)", flush=True)
    pred = pd.concat(frames, ignore_index=True)
    pred["group_id"] = pred.group_id.map(conservative)        # bootstrap over the conservative groups
    pred.to_csv(out / "predictions.csv", index=False)

    # main-grouping predictions of step 1 for comparison
    main_rows = []
    for f in sorted((root / "results/fixed_cv/speaker").glob("rep*/fold*/predictions.csv")):
        p = pd.read_csv(f)
        p = p[(p.target_corpus == "ERDMA") & p.regime.isin(["Within", "Within_1NN", "Pooled"])]
        if "model_seed" in p.columns:
            p = p[p.model_seed == 42]
        p = p[~((p.regime == "Within") & (p.source_corpus != "ERDMA"))]
        main_rows.append(p.assign(rep=int(f.parent.parent.name[3:])))
    main = pd.concat(main_rows, ignore_index=True) if main_rows else pd.DataFrame()

    # data checks
    E = data[is_e].copy()
    oid = E.original_id.astype(str) if "original_id" in E.columns else E.sample_key.astype(str).str.split("::").str[-1]
    E["file_prefix"] = oid.str.split("_").str[0]
    labtab = E.groupby(["emotion", "file_prefix"]).size().rename("n").reset_index()
    labtab.to_csv(out / "label_vs_filename.csv", index=False)
    suffixed = oid[oid.str.contains(r"-[A-Za-z0-9]{4,}$", regex=True)]
    key = E[feats].round(6).astype(str).agg("|".join, axis=1)
    E["dup_key"] = key
    dsets = E[E.duplicated("dup_key", keep=False)].groupby("dup_key")
    dup_rows = []
    for _, g in dsets:
        dup_rows.append(dict(n=len(g), files=";".join(oid.loc[g.index]), emotions=";".join(sorted(set(g.emotion))),
                             groups=";".join(sorted(set(g.group_id)))))
    dups = pd.DataFrame(dup_rows, columns=["n", "files", "emotions", "groups"])
    dups.to_csv(out / "duplicates.csv", index=False)

    rng = np.random.default_rng(SEED)
    ex = pd.DataFrame(exposure)
    groups_main = data[is_e].group_id.nunique()
    groups_cons = data[is_e].cons_group.nunique()
    lines = ["# ERD-MA speaker grouping: sensitivity analysis", "",
             f"Main grouping gender + age + UserID: {groups_main} groups; conservative grouping gender + age: "
             f"{groups_cons} groups. The data article reports 83 speakers.", "",
             f"Under the main grouping, {ex.shared_gender_age.sum() / ex.test_n.sum():.3f} of ERD-MA test recordings "
             "(mean over 3 repeats × 5 folds) share gender + age with a training-fold recording.", "",
             "| Regime | Main grouping Macro-F1 [95% CI] | Conservative grouping Macro-F1 [95% CI] | Difference |",
             "|---|---|---|---|"]
    for reg, lab in [("Within", "Within (CatBoost)"), ("Within_1NN", "Within 1-NN"), ("Pooled", "Pooled, scored on ERD-MA")]:
        c = evaluate(pred[pred.regime == reg], rng)
        if main.empty:
            lines.append(f"| {lab} | – | {c['macro_f1']:.3f} [{c['f1_ci_low']:.3f}, {c['f1_ci_high']:.3f}] | – |")
            continue
        mm = main[main.regime == reg].copy()
        mm["group_id"] = mm.group_id.map(conservative)
        a = evaluate(mm, rng)
        lines.append(f"| {lab} | {a['macro_f1']:.3f} [{a['f1_ci_low']:.3f}, {a['f1_ci_high']:.3f}] | "
                     f"{c['macro_f1']:.3f} [{c['f1_ci_low']:.3f}, {c['f1_ci_high']:.3f}] | "
                     f"{c['macro_f1'] - a['macro_f1']:+.3f} |")
    lines += ["", "Three repeats, seed 42, locked configurations; CIs from 1,000 bootstrap resamples of the conservative "
              "(gender + age) groups for both columns. LODO and Cross are unaffected by the ERD-MA grouping.", "",
              "## Data checks", "", "Emotion label (folder) × emotion prefix of the file name:", "",
              "| Label | File-name prefix | Recordings |", "|---|---|---|"]
    lines += [f"| {r.emotion} | {r.file_prefix} | {r.n} |" for r in labtab.itertuples()]
    mism = labtab[labtab.emotion != labtab.file_prefix].n.sum()
    lines += ["", f"Recordings whose file-name prefix differs from their label: {int(mism)} of {len(E)}.",
              f"File names with a random suffix (e.g. '-hVmHP1'): {len(suffixed)}"
              + (f" (examples: {', '.join(suffixed.head(5))})" if len(suffixed) else "") + ".",
              f"Exact duplicates of the 88-descriptor vector: {len(dups)} sets, {int(dups.n.sum()) if len(dups) else 0} "
              f"recordings; sets with different labels: {int((dups.emotions.str.contains(';')).sum()) if len(dups) else 0}; "
              f"sets spanning different speaker groups: {int((dups.groups.str.contains(';')).sum()) if len(dups) else 0} "
              "(details in duplicates.csv)."]
    (out / "erdma_grouping.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
