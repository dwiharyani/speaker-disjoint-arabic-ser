"""Persistence screen and strict diagnostics, re-derived from out-of-fold TreeSHAP (called by step 6).

The screen reproduces the rules of the original analysis with speaker-level explanations:

Emotion-conditional shift
    For every unordered corpus pair (a, b), emotion e and descriptor j, Cohen's d is computed on all recordings
    of emotion e: d = (mean_a - mean_b) / pooled SD (ddof = 1).  Pairs are oriented in the fixed order
    SAUDI, ERDMA, YSED, KEDAS (a precedes b), so the sign of d is comparable across pairs.  |d| is symmetric,
    so a directed pair a->b has the same |d| as b->a.

Directed screen (12 directed pairs x 4 emotions x 88 descriptors = 4,224 rows)
    high SHAP  : the descriptor is in the top quartile (percentile >= 0.75) of the source corpus's Within
                 class-specific importance for emotion e
    high shift : percentile of |d| >= 0.75 within the same pair x emotion
    tiers      : number of directed pairs (out of 12) with high SHAP and high shift;
                 persistent = at least 6 of 12

Pooled screen (6 unordered pairs x 4 emotions x 88 descriptors = 2,112 rows; 352 emotion-descriptor profiles)
    high SHAP  : top quartile of the Pooled class-specific importance for emotion e (Pooled out-of-fold
                 explanations of every recording; KEDAS from the sentence-disjoint Pooled models)
    high shift : percentile of |d| >= 0.75 within the same pair x emotion
    persistent : high SHAP and high shift in at least 5 of the 6 pairs

Strict diagnostics (352 emotion-descriptor profiles)
    shared SHAP          : mean of the four corpora's Within class-specific importance for emotion e
                           (each corpus enters three pairs, so this equals the mean over both sides of all pairs)
    high SHAP            : top quartile of shared SHAP within emotion e
    persistent shift     : |d| >= 0.8 in at least 4 of the 6 pairs
    direction consistency: share of the 6 oriented pairs whose d has the majority sign
    strict diagnostic    : high SHAP AND persistent shift AND direction consistency >= 0.67

Tracking
    Each strict diagnostic (emotion e, descriptor j) is followed into the four LODO targets: its rank in the
    Pooled and in the LODO class-specific importance for emotion e, both computed on the same target recordings.
    The three diagnostics reported in the original analysis are tracked in the same way for comparison.
"""
from itertools import combinations

import numpy as np
import pandas as pd

from common import EMOTIONS

ORIENTATION = ["SAUDI", "ERDMA", "YSED", "KEDAS"]
PAIRS = list(combinations(ORIENTATION, 2))
D_THRESHOLD = 0.8
PERCENTILE = 0.75
DIRECTED_PERSISTENT = 6
POOLED_PERSISTENT = 5
STRICT_MIN_PAIRS = 4
DIRECTION_MIN = 0.67
ORIGINAL_DIAGNOSTICS = [("Angry", "loudness_sma3_stddevNorm"),
                        ("Happy", "slopeUV500-1500_sma3nz_amean"),
                        ("Sad", "loudness_sma3_stddevNorm")]


def _pct(s):
    return s.rank(method="average", pct=True)


def cohen_d_table(data, feats):
    """Rows: pair x emotion x feature with signed d (first corpus minus second)."""
    out = []
    for a, b in PAIRS:
        for e in EMOTIONS:
            xa = data[(data.corpus == a) & (data.emotion == e)][feats]
            xb = data[(data.corpus == b) & (data.emotion == e)][feats]
            na, nb = len(xa), len(xb)
            sd = np.sqrt(((na - 1) * xa.var() + (nb - 1) * xb.var()) / (na + nb - 2))
            d = (xa.mean() - xb.mean()) / sd.replace(0, np.nan)
            out.append(pd.DataFrame(dict(corpus_a=a, corpus_b=b, pair=f"{a}–{b}", emotion=e, feature=feats,
                                         n_a=na, n_b=nb, cohen_d=d.reindex(feats).fillna(0.0).to_numpy())))
    t = pd.concat(out, ignore_index=True)
    t["abs_d"] = t.cohen_d.abs()
    t["shift_percentile"] = t.groupby(["pair", "emotion"]).abs_d.transform(_pct)
    t["high_shift"] = t.shift_percentile >= PERCENTILE
    return t


def run(data, feats, within_ci, pooled_ci, pooled_target_ci, lodo_target_ci):
    """within_ci[c], pooled_ci, pooled_target_ci[t], lodo_target_ci[t]: DataFrames emotion x feature."""
    d = cohen_d_table(data, feats)

    # ---- directed screen (source Within explanations)
    directed = []
    for a, b in PAIRS:
        for src, tgt in [(a, b), (b, a)]:
            sub = d[(d.corpus_a == a) & (d.corpus_b == b)].copy()
            pct = within_ci[src].apply(_pct, axis=1)
            sub["source"], sub["target"] = src, tgt
            sub["source_shap_percentile"] = [pct.loc[e, f] for e, f in zip(sub.emotion, sub.feature)]
            directed.append(sub)
    directed = pd.concat(directed, ignore_index=True)
    directed["high_shap"] = directed.source_shap_percentile >= PERCENTILE
    directed["high_high"] = directed.high_shap & directed.high_shift

    # ---- pooled screen
    ppct = pooled_ci.apply(_pct, axis=1)
    pairs = d.copy()
    pairs["pooled_shap_percentile"] = [ppct.loc[e, f] for e, f in zip(pairs.emotion, pairs.feature)]
    pairs["high_pooled_shap"] = pairs.pooled_shap_percentile >= PERCENTILE
    pairs["high_high"] = pairs.high_pooled_shap & pairs.high_shift

    # ---- profiles (352)
    shared = sum(within_ci[c] for c in ORIENTATION) / len(ORIENTATION)
    spct = shared.apply(_pct, axis=1)
    g = pairs.groupby(["emotion", "feature"], sort=False)
    prof = g.agg(n_pairs_high_high=("high_high", "sum"), n_pairs_high_shift=("high_shift", "sum"),
                 n_pairs_d_ge_0_8=("abs_d", lambda x: int((x >= D_THRESHOLD).sum())),
                 mean_abs_d=("abs_d", "mean"),
                 n_positive_d=("cohen_d", lambda x: int((x > 0).sum())),
                 n_negative_d=("cohen_d", lambda x: int((x < 0).sum()))).reset_index()
    dg = directed.groupby(["emotion", "feature"]).high_high.sum().rename("n_directed_high_high")
    prof = prof.merge(dg, on=["emotion", "feature"])
    n_dir = (prof.n_positive_d + prof.n_negative_d).replace(0, np.nan)
    prof["direction_consistency"] = prof[["n_positive_d", "n_negative_d"]].max(axis=1) / n_dir
    prof["pooled_importance"] = [pooled_ci.loc[e, f] for e, f in zip(prof.emotion, prof.feature)]
    prof["pooled_shap_percentile"] = [ppct.loc[e, f] for e, f in zip(prof.emotion, prof.feature)]
    prof["shared_importance"] = [shared.loc[e, f] for e, f in zip(prof.emotion, prof.feature)]
    prof["shared_shap_percentile"] = [spct.loc[e, f] for e, f in zip(prof.emotion, prof.feature)]
    prof["directed_persistent"] = prof.n_directed_high_high >= DIRECTED_PERSISTENT
    prof["pooled_persistent"] = prof.n_pairs_high_high >= POOLED_PERSISTENT
    prof["high_shared_shap"] = prof.shared_shap_percentile >= PERCENTILE
    prof["persistent_shift"] = prof.n_pairs_d_ge_0_8 >= STRICT_MIN_PAIRS
    prof["strict_diagnostic"] = (prof.high_shared_shap & prof.persistent_shift
                                 & (prof.direction_consistency >= DIRECTION_MIN))

    strict = (prof[prof.strict_diagnostic]
              .sort_values(["emotion", "n_pairs_d_ge_0_8", "mean_abs_d"], ascending=[True, False, False])
              .reset_index(drop=True))

    # ---- tracking into LODO
    def track(items, label):
        rows = []
        for e, f in items:
            for t in ORIENTATION:
                pr = pooled_target_ci[t].loc[e].rank(ascending=False, method="average")
                lr = lodo_target_ci[t].loc[e].rank(ascending=False, method="average")
                rows.append(dict(set=label, emotion=e, feature=f, target=t, pooled_rank=float(pr[f]),
                                 lodo_rank=float(lr[f]), rank_change=float(lr[f] - pr[f]),
                                 pooled_top20=bool(pr[f] <= 20), lodo_top20=bool(lr[f] <= 20)))
        return rows

    rederived = list(zip(strict.emotion, strict.feature))
    original = [(e, f) for e, f in ORIGINAL_DIAGNOSTICS if f in feats]
    tracking = pd.DataFrame(track(rederived, "re-derived") + track(original, "original"),
                            columns=["set", "emotion", "feature", "target", "pooled_rank", "lodo_rank",
                                     "rank_change", "pooled_top20", "lodo_top20"])
    return dict(pairs=pairs, directed=directed, profiles=prof, strict=strict, tracking=tracking)


def report(res):
    prof, strict, tr, directed = res["profiles"], res["strict"], res["tracking"], res["directed"]
    idx = prof.set_index(["emotion", "feature"])
    orig = idx.loc[[k for k in ORIGINAL_DIAGNOSTICS if k in idx.index]]
    pp = prof[prof.pooled_persistent]
    lines = [
        "# Persistence screen and strict diagnostics (speaker-level explanations)", "",
        "## Counts", "",
        "| Screen | Unit | Rule | Count |", "|---|---|---|---|",
        f"| Directed | {len(directed):,} pair × emotion × descriptor rows | high source SHAP and high shift | "
        f"{int(directed.high_high.sum()):,} |",
        f"| Directed | {len(prof)} emotion–descriptor profiles | high–high in ≥ {DIRECTED_PERSISTENT}/12 directed pairs | "
        f"{int(prof.directed_persistent.sum())} |",
        f"| Pooled | {len(res['pairs']):,} pair × emotion × descriptor rows | high Pooled SHAP and high shift | "
        f"{int(res['pairs'].high_high.sum()):,} |",
        f"| Pooled | {len(prof)} emotion–descriptor profiles | high–high in ≥ {POOLED_PERSISTENT}/6 pairs | "
        f"{int(prof.pooled_persistent.sum())} |",
        f"| Strict | {len(prof)} emotion–descriptor profiles | persistent shift (|d| ≥ 0.8 in ≥ 4/6 pairs) | "
        f"{int(prof.persistent_shift.sum())} |",
        f"| Strict | {len(prof)} emotion–descriptor profiles | + top-quartile shared Within SHAP | "
        f"{int((prof.persistent_shift & prof.high_shared_shap).sum())} |",
        f"| Strict | {len(prof)} emotion–descriptor profiles | + direction consistency ≥ 0.67 | "
        f"{int(prof.strict_diagnostic.sum())} |",
        "", "## Pooled persistent profiles", "",
        "| Emotion | Descriptor | High–high pairs | Mean \\|d\\| | Pooled SHAP percentile |", "|---|---|---|---|---|"]
    lines += [f"| {r.emotion} | {r.feature} | {r.n_pairs_high_high}/6 | {r.mean_abs_d:.3f} | "
              f"{r.pooled_shap_percentile:.3f} |" for r in pp.itertuples()] or ["| – | none | | | |"]
    lines += ["", "## Strict diagnostics", "",
              "| Emotion | Descriptor | Pairs with \\|d\\| ≥ 0.8 | Mean \\|d\\| | Direction consistency | "
              "Shared SHAP percentile |", "|---|---|---|---|---|---|"]
    lines += [f"| {r.emotion} | {r.feature} | {r.n_pairs_d_ge_0_8}/6 | {r.mean_abs_d:.3f} | "
              f"{r.direction_consistency:.3f} | {r.shared_shap_percentile:.3f} |" for r in strict.itertuples()] \
        or ["| – | none | | | | |"]
    lines += ["", "## The three diagnostics of the original analysis under the speaker-level screen", "",
              "| Emotion | Descriptor | Pairs with \\|d\\| ≥ 0.8 | Mean \\|d\\| | Direction consistency | "
              "Shared SHAP percentile | Strict | Pooled high–high pairs |", "|---|---|---|---|---|---|---|---|"]
    lines += [f"| {e} | {f} | {r.n_pairs_d_ge_0_8}/6 | {r.mean_abs_d:.3f} | {r.direction_consistency:.3f} | "
              f"{r.shared_shap_percentile:.3f} | {'yes' if r.strict_diagnostic else 'no'} | {r.n_pairs_high_high}/6 |"
              for (e, f), r in orig.iterrows()]
    same = (sorted(map(tuple, tr[tr.set == "re-derived"][["emotion", "feature"]].drop_duplicates().to_numpy()))
            == sorted(map(tuple, tr[tr.set == "original"][["emotion", "feature"]].drop_duplicates().to_numpy())))
    if same and not tr.empty:
        lines += ["", "The re-derived strict diagnostics are identical to the three of the original analysis."]
    for label in (["re-derived"] if same else ["re-derived", "original"]):
        z = tr[tr.set == label]
        if z.empty:
            continue
        lines += ["", f"## LODO tracking ({label} diagnostics)", "",
                  "| Emotion | Descriptor | Target | Pooled rank | LODO rank | Rank change |", "|---|---|---|---|---|---|"]
        lines += [f"| {r.emotion} | {r.feature} | {r.target} | {r.pooled_rank:.3f} | {r.lodo_rank:.3f} | "
                  f"{r.rank_change:+.3f} |" for r in z.itertuples()]
        lines.append(f"\nMean absolute rank change: {z.rank_change.abs().mean():.3f}; "
                     f"in the Pooled top 20: {int(z.pooled_top20.sum())}/{len(z)}; "
                     f"in the LODO top 20: {int(z.lodo_top20.sum())}/{len(z)}.")
    lines += ["", "Cohen's d on all recordings of each emotion; class-specific importance = mean |SHAP| of the true "
              "class over recordings of that emotion (out-of-fold, speaker-level folds, repeat 0, seed 42); "
              "percentiles are average ranks scaled to (0, 1]."]
    return "\n".join(lines) + "\n"
