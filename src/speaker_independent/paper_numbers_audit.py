"""Supplementary numbers reported in the paper that are not produced by the main pipeline steps:
KEDAS design check, group counts, per-repeat Macro-F1, KEDAS confusion matrices, 1-NN neighbours,
training-set sizes, validation folds of the hyperparameter search, leaf-affinity checks, MSP AUROC
intervals and sentence identification from the descriptors. Reads the outputs of steps 0, 1 and 8;
fits no CatBoost model. Writes results/paper_numbers/paper_numbers.md and CSV files."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from common import CORPORA, EMOTIONS, EXCLUDED, GROUP_MANIFEST, LABEL, SEED, assign_folds, load_data, point_metrics
from summarize_fixed_cv import load_predictions, main_protocol

OUT = "results/paper_numbers"
LINES = []


def say(x=""):
    print(x, flush=True)
    LINES.append(str(x))


def table(df, floatfmt="{:.3f}"):
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].map(lambda v: "" if pd.isna(v) else floatfmt.format(v))
    cols = [str(c) for c in df.columns]
    say("| " + " | ".join(cols) + " |")
    say("|" + "---|" * len(cols))
    for r in df.itertuples(index=False):
        say("| " + " | ".join(str(v) for v in r) + " |")
    say()



def section_groups(root, data):
    say("## 1. Corpus design and groups (after duplicate removal)")
    man = pd.read_csv(root / GROUP_MANIFEST, dtype={"sample_key": str})
    k = data[data.corpus == "KEDAS"].copy()
    k["kedas_sentence"] = k.kedas_sentence.astype(int)
    say("### 1a. KEDAS: recordings per emotion x sentence code")
    ct = pd.crosstab(k.emotion, k.kedas_sentence)
    table(ct.reset_index())
    say("Speakers per emotion x sentence:")
    table(k.groupby(["emotion", "kedas_sentence"]).group_id.nunique().unstack().reset_index())
    rp = k.groupby("group_id").size()
    say(f"KEDAS recordings per speaker: min {rp.min()}, max {rp.max()}, speakers {rp.size}")
    say()
    say("### 1b. Groups per corpus")
    rows = []
    for c in CORPORA:
        d = data[data.corpus == c]
        emo = d.groupby("group_id").emotion.nunique()
        full = d.group_id.map(emo).eq(4).mean()
        rows.append(dict(corpus=c, recordings=len(d), groups=d.group_id.nunique(),
                         median_emotions_per_group=float(emo.median()),
                         share_recordings_in_4emotion_groups=full,
                         emotion_counts="/".join(str((d.emotion == e).sum()) for e in EMOTIONS)))
    table(pd.DataFrame(rows))
    s = data[data.corpus == "SAUDI"].copy()
    s["clip"] = s.group_id.str.extract(r"_clip(\d+)$")[0]
    multi = s.groupby("clip").emotion.nunique()
    say(f"### 1c. SAUDI clip numbers shared by more than one emotion: {int((multi > 1).sum())} of {multi.size} "
        f"clip numbers; {int(s['clip'].map(multi).gt(1).sum())} of {len(s)} recordings")
    say()
    say("### 1d. Excluded recordings")
    if (root / EXCLUDED).exists():
        ex = pd.read_csv(root / EXCLUDED, dtype={"sample_key": str})
        say(f"columns: {list(ex.columns)}")
        by = [c for c in ["corpus", "reason"] if c in ex.columns]
        table(ex.groupby(by).size().rename("n").reset_index())
    say(f"Manifest rows per corpus before exclusion: {man.corpus.value_counts().to_dict()}")
    say()


def section_repeats(root):
    say("## 2. Per-repeat Macro-F1 under the main protocol, seed 42")
    allp = load_predictions(root / "results/fixed_cv")
    main = main_protocol(allp)
    rows = []
    for (reg, tgt), d in main[main.regime.isin(["Within", "Pooled", "LODO"])].groupby(["regime", "target_corpus"]):
        per = {f"rep{r}": point_metrics(x)["macro_f1"] for r, x in d.groupby("rep")}
        rows.append(dict(regime=reg, target=tgt, **per))
    for reg in ["Pooled", "LODO"]:
        for scope, d in [("ALL_4 pooled predictions", main[main.regime == reg]),
                         ("NON_KEDAS pooled predictions", main[(main.regime == reg) & (main.target_corpus != "KEDAS")])]:
            per = {f"rep{r}": point_metrics(x)["macro_f1"] for r, x in d.groupby("rep")}
            rows.append(dict(regime=reg, target=scope, **per))
    df = pd.DataFrame(rows)
    reps = [c for c in df.columns if c.startswith("rep")]
    df["mean"] = df[reps].mean(1)
    df["sd_repeats"] = df[reps].std(1, ddof=1)
    table(df)
    df.to_csv(root / OUT / "per_repeat_macro_f1.csv", index=False)
    say()
    s = allp[(allp.protocol == "speaker") & allp.regime.isin(["Pooled", "LODO"])]
    rows = []
    for (reg, tgt, seed), d in s.groupby(["regime", "target_corpus", "model_seed"]):
        rows.append(dict(regime=reg, target=tgt, seed=seed,
                         macro_f1=np.mean([point_metrics(x)["macro_f1"] for _, x in d.groupby("rep")])))
    say("Speaker-level Pooled/LODO by model seed (mean over repeats; KEDAS Pooled here is speaker-disjoint only):")
    table(pd.DataFrame(rows))
    return allp


def section_kedas_confusion(root, allp):
    say("## 3. KEDAS confusion matrices, row-normalized, seed 42")
    s = allp[(allp.protocol == "speaker") & (allp.model_seed == SEED)]
    out = []
    for base in ["Within_KEDAS_sent", "Pooled_KEDAS_sent", "LODO"]:
        d = s[s.regime.str.startswith(base)] if base != "LODO" else s[(s.regime == "LODO") & (s.target_corpus == "KEDAS")]
        if d.empty:
            say(f"{base}: no predictions found")
            continue
        for label, dd in [("all directions", d)] + ([(r, x) for r, x in d.groupby("regime")] if base != "LODO" else []):
            cm = pd.crosstab(dd.true_emotion, dd.predicted_emotion).reindex(index=EMOTIONS, columns=EMOTIONS, fill_value=0)
            say(f"### {base} - {label} (n = {len(dd)}, all repeats pooled; rows = true, cells = share of row)")
            table((cm.div(cm.sum(1), axis=0)).reset_index())
            cmr = cm.copy(); cmr.insert(0, "regime", f"{base} {label}"); out.append(cmr.reset_index())
        say("Dominant predicted class per repeat x direction (stability):")
        rows = []
        for (reg, rep), dd in d.groupby(["regime", "rep"]):
            cm = pd.crosstab(dd.true_emotion, dd.predicted_emotion).reindex(index=EMOTIONS, columns=EMOTIONS, fill_value=0)
            r = dict(regime=reg, rep=rep)
            for e in EMOTIONS:
                row = cm.loc[e] / cm.loc[e].sum()
                r[e] = f"{row.idxmax()} {row.max():.2f}"
            rows.append(r)
        table(pd.DataFrame(rows))
    if out:
        pd.concat(out).to_csv(root / OUT / "kedas_confusion_counts.csv", index=False)


def section_one_nn(data, feats):
    say("## 4. 1-NN neighbours: share whose nearest training recording is from the same group")
    rows = []
    for proto in ["recording", "speaker"]:
        fold = assign_folds(data, proto, 0)
        for c in CORPORA:
            same_g, same_e, n = 0, 0, 0
            d = data[data.corpus == c]
            f = fold[d.index]
            for k in range(5):
                tr, te = d[f != k], d[f == k]
                med = tr[feats].median()
                sc = StandardScaler().fit(tr[feats].fillna(med))
                nn = KNeighborsClassifier(1).fit(sc.transform(tr[feats].fillna(med)), tr.y)
                idx = nn.kneighbors(sc.transform(te[feats].fillna(med)), 1, return_distance=False)[:, 0]
                same_g += (tr.group_id.to_numpy()[idx] == te.group_id.to_numpy()).sum()
                same_e += (tr.y.to_numpy()[idx] == te.y.to_numpy()).sum()
                n += len(te)
            rows.append(dict(folds=proto, corpus=c, n=n, nn_same_group=same_g / n, nn_same_emotion=same_e / n))
    table(pd.DataFrame(rows))


def section_sizes(data):
    say("## 5. Training-set sizes per target, speaker-level folds, first repeat")
    fold = assign_folds(data, "speaker", 0)
    rows = []
    for t in CORPORA:
        pooled = [int((fold != k).sum()) for k in range(5)]
        lodo = [int(((fold != k) & (data.corpus != t)).sum()) for k in range(5)]
        rows.append(dict(target=t, pooled_train_mean=np.mean(pooled), lodo_train_mean=np.mean(lodo),
                         target_share_of_pooled=1 - np.mean(lodo) / np.mean(pooled)))
    table(pd.DataFrame(rows))



def section_tuning_split(root):
    say("## 6. Validation folds of the hyperparameter search: do they separate speakers?")
    man = pd.read_csv(root / GROUP_MANIFEST, dtype={"sample_key": str})
    from common import FEATURE_FILES
    for c, f in FEATURE_FILES.items():
        df = pd.read_csv(root / f)
        key = "sample_key" if "sample_key" in df.columns else "sample_id"
        cols = [x for x in ["outer_split", "acoustic_cv_fold"] if x in df.columns]
        say(f"### {c}: split columns in the feature file = {cols}")
        if not cols:
            continue
        d = df[[key] + cols].rename(columns={key: "sample_key"})
        d["sample_key"] = d.sample_key.astype(str)
        m = man[man.corpus == c].merge(d, on="sample_key", how="inner")
        for col in cols:
            say(f"- {col}: {m[col].value_counts(dropna=False).sort_index().to_dict()}")
        if "outer_split" in m and "original_split" in m:
            say(f"- outer_split vs original_split: {pd.crosstab(m.outer_split, m.original_split).to_dict()}")
        if "acoustic_cv_fold" in m:
            v = m.dropna(subset=["acoustic_cv_fold"])
            nf = v.groupby("group_id").acoustic_cv_fold.nunique()
            say(f"- groups in more than one acoustic_cv_fold: {int((nf > 1).sum())} of {len(nf)}; "
                f"share of recordings in such groups: {v.group_id.map(nf).gt(1).mean():.3f}")
            if "outer_split" in v:
                say(f"- acoustic_cv_fold defined for outer_split: {v.outer_split.value_counts().to_dict()}")
        if "outer_split" in m:
            dev = set(m.loc[m.outer_split.astype(str).str.contains("dev|train", case=False), "group_id"])
            tst = set(m.loc[m.outer_split.astype(str).str.contains("test|locked", case=False), "group_id"])
            say(f"- groups shared by development and test parts of outer_split: {len(dev & tst)} of {len(tst)} test groups")
        say()


def section_leaf_checks(root):
    say("## 7. Leaf affinity: error counts and agreement of the leaf argmax with the prediction")
    files = sorted((root / "results/geometry_leaf").glob("fold*/recordings.csv"))
    if not files:
        say("(results/geometry_leaf/fold*/recordings.csv not found)")
        return
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    d["base"] = d.regime.astype(str).str.split("@").str[0]
    say(f"regimes in file: {sorted(d.regime.astype(str).unique())[:20]}")
    rows = []
    for (base, scope), g in [((b, "SAUDI+YSED+ERDMA"), x[x.corpus != "KEDAS"]) for b, x in d.groupby("base")] + \
                            [((b, "KEDAS"), x[x.corpus == "KEDAS"]) for b, x in d.groupby("base")]:
        if g.empty:
            continue
        err = ~g.correct.astype(bool)
        rows.append(dict(regime=base, scope=scope, n=len(g), errors=int(err.sum()),
                         errors_with_negative_leaf_margin=int((err & (g.leaf_margin < 0)).sum()),
                         recordings_with_negative_geometry_margin=int((g.geometry_margin < 0).sum()),
                         leaf_argmax_equals_prediction=(g.leaf_argmax == g.predicted).mean(),
                         leaf_argmax_equals_prediction_errors=(g.leaf_argmax[err] == g.predicted[err]).mean()))
    table(pd.DataFrame(rows))
    say()


def section_msp_auroc(root, allp):
    say("## 8. MSP AUROC for error detection with speaker-cluster bootstrap CI, first repeat, seed 42")
    from sklearn.metrics import roc_auc_score
    main = main_protocol(allp)
    main = main[(main.rep == 0) & main.regime.isin(["Pooled", "LODO"])].copy()
    main["msp"] = main[[f"prob_{e}" for e in EMOTIONS]].max(1)
    main["correct"] = (main.true_emotion == main.predicted_emotion).astype(int)
    main["g"] = main.target_corpus + "|" + main.group_id.astype(str)
    rng = np.random.default_rng(SEED)
    rows = []
    for scope, tg in [("SAUDI", ["SAUDI"]), ("YSED", ["YSED"]), ("ERDMA", ["ERDMA"]), ("KEDAS", ["KEDAS"]),
                      ("SAUDI+YSED+ERDMA", ["SAUDI", "YSED", "ERDMA"])]:
        sub = main[main.target_corpus.isin(tg)]
        P = sub[sub.regime == "Pooled"].set_index("sample_key")
        L = sub[sub.regime == "LODO"].set_index("sample_key").reindex(P.index)
        groups = P.g.unique()
        pos = {k: np.flatnonzero(P.g.to_numpy() == k) for k in groups}
        def auc(frame, idx):
            y = frame.correct.to_numpy()[idx]
            return roc_auc_score(y, frame.msp.to_numpy()[idx]) if 0 < y.mean() < 1 else np.nan
        allidx = np.arange(len(P))
        a_p, a_l = auc(P, allidx), auc(L, allidx)
        bs = []
        for _ in range(1000):
            idx = np.concatenate([pos[k] for k in rng.choice(groups, len(groups), replace=True)])
            bs.append((auc(P, idx), auc(L, idx)))
        bs = np.array(bs, dtype=float)
        lo, hi = np.nanpercentile(bs, [2.5, 97.5], axis=0)
        dlo, dhi = np.nanpercentile(bs[:, 0] - bs[:, 1], [2.5, 97.5])
        rows.append(dict(scope=scope, n=len(P), pooled_auroc=a_p, pooled_lo=lo[0], pooled_hi=hi[0],
                         lodo_auroc=a_l, lodo_lo=lo[1], lodo_hi=hi[1], drop=a_p - a_l, drop_lo=dlo, drop_hi=dhi))
    table(pd.DataFrame(rows))
    say()


def section_kedas_sentence(data, feats):
    say("## 9. Do the 88 descriptors identify the KEDAS sentence? Speaker-grouped 5-fold, logistic regression")
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    k = data[data.corpus == "KEDAS"].copy()
    rows = []
    for e in EMOTIONS + ["all emotions (8 emotion x sentence classes)"]:
        d = k if e.startswith("all") else k[k.emotion == e]
        y = (d.emotion + "_" + d.kedas_sentence.astype(int).astype(str)) if e.startswith("all") else d.kedas_sentence.astype(int)
        pred = pd.Series(index=d.index, dtype=object)
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(d, y, d.group_id):
            m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=2000))
            m.fit(d.iloc[tr][feats], y.iloc[tr])
            pred.iloc[te] = m.predict(d.iloc[te][feats])
        rows.append(dict(subset=e, n=len(d), accuracy=float((pred == y).mean()), chance=1 / y.nunique()))
    table(pd.DataFrame(rows))



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    root = Path(ap.parse_args().root).resolve()
    (root / OUT).mkdir(parents=True, exist_ok=True)
    say("# Supplementary numbers")
    data, feats = load_data(root)
    state = {}
    steps = [("groups", lambda: section_groups(root, data)),
             ("repeats", lambda: state.update(allp=section_repeats(root))),
             ("kedas confusion", lambda: section_kedas_confusion(root, state["allp"])),
             ("1-NN", lambda: section_one_nn(data, feats)),
             ("sizes", lambda: section_sizes(data)),
             ("tuning split", lambda: section_tuning_split(root)),
             ("leaf checks", lambda: section_leaf_checks(root)),
             ("msp auroc", lambda: section_msp_auroc(root, state["allp"])),
             ("kedas sentence", lambda: section_kedas_sentence(data, feats))]
    for name, fn in steps:
        try:
            fn()
        except Exception as exc:  # one failing section must not stop the others
            say(f"**Section '{name}' failed: {type(exc).__name__}: {exc}**")
            say()
    (root / OUT / "paper_numbers.md").write_text("\n".join(LINES) + "\n")
    print(f"written {root / OUT / 'paper_numbers.md'}")


if __name__ == "__main__":
    main()
