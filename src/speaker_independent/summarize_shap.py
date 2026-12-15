#!/usr/bin/env python3
"""Step 6 - TreeSHAP summaries (inputs: results/shap/fold*/, results/fixed_cv/speaker/rep0/).

Importance follows Eq. (5) of the manuscript: I_{j,c} = mean |phi_{j,c}| over recordings labelled c;
the global importance of feature j is the equal-weight mean of I_{j,c} over the four emotions.
Ranks: 1 = most important.  Outputs in results/shap/summary/:

  pooled_lodo_rank_stability.csv/.md  Table 5: Pooled vs LODO on identical target recordings
                                      (Spearman rho, Top-20 Jaccard, mean absolute rank change, Delta Macro-F1)
  within_stability.csv                Within model on its own corpus: rank agreement of 200 speaker-bootstrap
                                      resamples with the full ranking (Spearman, Top-10 / Top-20 Jaccard)
  frozen_source.csv                   one frozen Within model: own-corpus ranking vs ranking on each other
                                      corpus, with the Cross Macro-F1 of that direction
  independent_models.csv              independently trained Within models: rank agreement per emotion
  persistence_pairs.csv               pair x emotion x descriptor: Cohen d, shift percentile, Pooled SHAP percentile
  persistence_profiles.csv            352 emotion-descriptor profiles with the directed, Pooled and strict screens
  strict_diagnostics.csv              profiles passing the strict rule
  strict_tracking.csv                 Pooled and LODO ranks of each strict diagnostic on the four LODO targets
                                      (re-derived diagnostics and the three of the original analysis)
  persistence_screen.md               counts and tables for the Methods and Results
                                      (rules: see persistence_screen.py)
  importance_long.csv                 class-specific importance for every model x target (supplementary)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import persistence_screen
from common import CORPORA, EMOTIONS, LABEL, SEED, f1_codes, feature_names, load_data

N_BOOT = 200
PAIRS = [("KEDAS", "YSED"), ("KEDAS", "ERDMA"), ("YSED", "ERDMA")]


def class_importance(sub, feats):
    """DataFrame emotion x feature of I_{j,c}."""
    return sub.groupby("emotion")[feats].mean().reindex(EMOTIONS)


def global_importance(sub, feats):
    return class_importance(sub, feats).mean(axis=0, skipna=True)


def ranks(imp):
    return imp.rank(ascending=False, method="average")


def spearman(a, b):
    ra, rb = ranks(a), ranks(b.reindex(a.index))
    return float(np.corrcoef(ra, rb)[0, 1])


def jaccard(a, b, k):
    ta, tb = set(a.sort_values(ascending=False).index[:k]), set(b.sort_values(ascending=False).index[:k])
    return len(ta & tb) / len(ta | tb)


def mean_rank_change(a, b):
    return float((ranks(a) - ranks(b.reindex(a.index))).abs().mean())


def load_shap(root):
    files = sorted((root / "results/shap").glob("fold*/true_class_abs_shap.csv.gz"))
    if len(files) != 5:
        raise SystemExit(f"expected 5 folds of SHAP values, found {len(files)}")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def load_rep0_predictions(root):
    files = sorted((root / "results/fixed_cv/speaker/rep0").glob("fold*/predictions.csv"))
    if len(files) != 5:
        raise SystemExit("results/fixed_cv/speaker/rep0 is incomplete - run step 1 first")
    pred = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    if "model_seed" in pred:
        pred = pred[pred.model_seed.fillna(SEED).astype(int) == SEED]
    return pred[~pred.regime.str.startswith("Pooled_size_matched")]


def macro_f1(d):
    return f1_codes(d.true_emotion.map(LABEL).to_numpy(), d.predicted_emotion.map(LABEL).to_numpy())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    root = Path(ap.parse_args().root).resolve()
    out = root / "results/shap/summary"
    out.mkdir(parents=True, exist_ok=True)
    feats = feature_names(root)
    shap = load_shap(root)
    pred = load_rep0_predictions(root)
    rng = np.random.default_rng(SEED)

    def rows(model, target=None):
        s = shap[shap.model.str.startswith(model)] if model == "Pooled_KEDAS_sent" else shap[shap.model == model]
        return s if target is None else s[s.target_corpus == target]

    def pooled_rows(t):
        return rows("Pooled_KEDAS_sent", "KEDAS") if t == "KEDAS" else rows("Pooled", t)

    # ---- importance (supplementary)
    long = []
    for (model, t), s in shap.groupby(["model", "target_corpus"]):
        ci = class_importance(s, feats)
        for e in EMOTIONS:
            long += [dict(model=model, target=t, emotion=e, feature=f, importance=ci.loc[e, f]) for f in feats]
    pd.DataFrame(long).to_csv(out / "importance_long.csv", index=False)

    # ---- Table 5: Pooled vs LODO on identical target recordings
    t5 = []
    for t in CORPORA:
        p, l = pooled_rows(t), rows(f"LODO_{t}", t)
        assert set(p.sample_key) == set(l.sample_key), f"{t}: Pooled and LODO recordings differ"
        gp, gl = global_importance(p, feats), global_importance(l, feats)
        if t == "KEDAS":
            pf = macro_f1(pred[pred.regime.str.startswith("Pooled_KEDAS_sent")])
        else:
            pf = macro_f1(pred[(pred.regime == "Pooled") & (pred.target_corpus == t)])
        lf = macro_f1(pred[(pred.regime == "LODO") & (pred.target_corpus == t)])
        t5.append(dict(target=t, recordings=len(p), spearman=spearman(gp, gl), top20_jaccard=jaccard(gp, gl, 20),
                       mean_rank_change=mean_rank_change(gp, gl), pooled_macro_f1=pf, lodo_macro_f1=lf,
                       delta_macro_f1=lf - pf))
    t5 = pd.DataFrame(t5)
    t5.to_csv(out / "pooled_lodo_rank_stability.csv", index=False)
    md = ["| Target | Spearman ρ | Top-20 Jaccard | Mean rank change | Pooled Macro-F1 | LODO Macro-F1 | ΔMacro-F1 |",
          "|---|---|---|---|---|---|---|"]
    md += [f"| {r.target} | {r.spearman:.3f} | {r.top20_jaccard:.3f} | {r.mean_rank_change:.3f} | "
           f"{r.pooled_macro_f1:.3f} | {r.lodo_macro_f1:.3f} | {r.delta_macro_f1:+.3f} |" for r in t5.itertuples()]
    md.append("\nKEDAS Pooled = speaker- and sentence-disjoint Pooled models; ΔMacro-F1 = LODO − Pooled; "
              "speaker-level folds, repeat 0, seed 42.")
    (out / "pooled_lodo_rank_stability.md").write_text("\n".join(md) + "\n")

    # ---- within-corpus stability (speaker bootstrap)
    ws = []
    for c in CORPORA:
        s = rows(f"Within_{c}", c).reset_index(drop=True)
        full = global_importance(s, feats)
        groups = s.group_id.to_numpy(dtype=str)
        uniq = np.unique(groups)
        pos = {g: np.flatnonzero(groups == g) for g in uniq}
        rho, j10, j20 = [], [], []
        for _ in range(N_BOOT):
            idx = np.concatenate([pos[g] for g in rng.choice(uniq, size=len(uniq), replace=True)])
            b = global_importance(s.iloc[idx], feats)
            rho.append(spearman(full, b))
            j10.append(jaccard(full, b, 10))
            j20.append(jaccard(full, b, 20))
        ws.append(dict(corpus=c, mean_spearman=np.mean(rho), top10_jaccard=np.mean(j10), top20_jaccard=np.mean(j20)))
    pd.DataFrame(ws).to_csv(out / "within_stability.csv", index=False)

    # ---- frozen source model across targets
    fr = []
    for s_ in CORPORA:
        own = global_importance(rows(f"Within_{s_}", s_), feats)
        for t in CORPORA:
            if t == s_:
                continue
            tgt = global_importance(rows(f"Within_{s_}", t), feats)
            f1 = macro_f1(pred[(pred.regime == "Cross") & (pred.source_corpus == s_) & (pred.target_corpus == t)])
            fr.append(dict(source_model=s_, target=t, global_rank_spearman=spearman(own, tgt), macro_f1=f1))
    pd.DataFrame(fr).to_csv(out / "frozen_source.csv", index=False)

    # ---- independently trained Within models
    ind = []
    for a, b in PAIRS:
        ca, cb = class_importance(rows(f"Within_{a}", a), feats), class_importance(rows(f"Within_{b}", b), feats)
        ind.append(dict(corpus_a=a, corpus_b=b, scope="overall", spearman=spearman(ca.mean(), cb.mean())))
        ind += [dict(corpus_a=a, corpus_b=b, scope=e, spearman=spearman(ca.loc[e], cb.loc[e])) for e in EMOTIONS]
    pd.DataFrame(ind).to_csv(out / "independent_models.csv", index=False)

    # ---- persistence screen and strict diagnostics
    data, _ = load_data(root)
    within_ci = {c: class_importance(rows(f"Within_{c}", c), feats) for c in CORPORA}
    pooled_all = pd.concat([rows("Pooled"), rows("Pooled_KEDAS_sent", "KEDAS")], ignore_index=True)
    res = persistence_screen.run(
        data, feats, within_ci, class_importance(pooled_all, feats),
        {t: class_importance(pooled_rows(t), feats) for t in CORPORA},
        {t: class_importance(rows(f"LODO_{t}", t), feats) for t in CORPORA})
    res["pairs"].to_csv(out / "persistence_pairs.csv", index=False)
    res["profiles"].to_csv(out / "persistence_profiles.csv", index=False)
    res["strict"].to_csv(out / "strict_diagnostics.csv", index=False)
    res["tracking"].to_csv(out / "strict_tracking.csv", index=False)
    (out / "persistence_screen.md").write_text(persistence_screen.report(res))

    print("\n".join(md))
    print(pd.DataFrame(ws).round(3).to_string(index=False))
    print(persistence_screen.report(res))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
