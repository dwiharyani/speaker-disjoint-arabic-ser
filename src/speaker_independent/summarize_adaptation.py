#!/usr/bin/env python3
"""Step 13 - summaries of feature normalization (step 11) and added target speakers (step 12).

Inputs : results/normalization/fold*/predictions.csv, results/target_speakers/fold*_*/predictions.csv,
         results/geometry_leaf/fold*/recordings.csv (raw Pooled and LODO predictions, same folds and seed)
Outputs: results/adaptation/{normalization.csv, normalization.md, target_speakers.csv, target_speakers.md}
         results/figures/fig_target_speakers.{png,pdf,svg}

Metrics: Macro-F1, accuracy and 10-bin ECE with 95% speaker-cluster bootstrap intervals (1,000 resamples), and
AUROC of the maximum softmax probability for detecting errors (higher = confidence separates errors better).
For added target speakers, metrics are computed over the five outer folds per draw and averaged over the
three draws; only k values available in every fold are reported. "Gap closed" = (F1_k - F1_LODO) /
(F1_Pooled - F1_LODO), with Pooled and LODO from the raw predictions of step 8.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from scipy.stats import rankdata

from common import CORPORA, LABEL, PROB_COLUMNS, SEED, evaluate, f1_codes
from figure_style import CORPUS_COLORS, GRAY, NAVY, labx, laby, plt, save, soft_spines, soften, title

MAIN = ["SAUDI", "YSED", "ERDMA"]
DARK = {"SAUDI": "#C8475F", "YSED": "#2F7FA8", "ERDMA": "#A8692F", "KEDAS": "#7558A6"}


def msp_auroc(d):
    err = (d.true_emotion != d.predicted_emotion).to_numpy().astype(int)
    if err.min() == err.max():
        return np.nan
    return float(roc_auc_score(err, -d[PROB_COLUMNS].to_numpy().max(axis=1)))


def raw_predictions(root):
    files = sorted((root / "results/geometry_leaf").glob("fold*/recordings.csv"))
    if len(files) != 5:
        raise SystemExit("step 8 output missing (results/geometry_leaf/fold*/recordings.csv)")
    r = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    r = r.rename(columns={"emotion": "true_emotion", "predicted": "predicted_emotion"})
    r["view"] = np.where(r.regime.str.startswith("LODO"), "LODO", "Pooled")
    r["variant"] = "raw"
    return r


def emotion_coverage(raw):
    """Per corpus: share of speaker groups (and of recordings) whose group contains all four emotions."""
    r = raw[raw.view == "Pooled"].drop_duplicates("sample_key")
    ne = r.groupby(["corpus", "group_id"]).true_emotion.nunique().rename("n_emotions").reset_index()
    r = r.merge(ne, on=["corpus", "group_id"])
    out = []
    for c, g in r.groupby("corpus"):
        gg = ne[ne.corpus == c]
        out.append(dict(corpus=c, groups=len(gg), groups_all_four=int((gg.n_emotions == 4).sum()),
                        share_groups_all_four=float((gg.n_emotions == 4).mean()),
                        share_recordings_all_four=float((g.n_emotions == 4).mean()),
                        median_emotions_per_group=float(gg.n_emotions.median())))
    return pd.DataFrame(out)


SPEAKER_NORM_MIN_SHARE = 0.90


def summarize_normalization(root, raw, rng):
    files = sorted((root / "results/normalization").glob("fold*/predictions.csv"))
    if len(files) != 5:
        print("normalization: step 11 output incomplete - skipped")
        return None
    n = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    n["view"] = np.where(n.regime == "LODO", "LODO", "Pooled")
    cols = ["variant", "view", "corpus", "group_id", "true_emotion", "predicted_emotion"] + PROB_COLUMNS
    d = pd.concat([raw[cols], n[cols]], ignore_index=True).assign(rep=0)
    rows = []
    for (variant, view, corpus), g in d.groupby(["variant", "view", "corpus"]):
        rows.append(dict(variant=variant, view=view, corpus=corpus, msp_auroc=msp_auroc(g), **evaluate(g, rng)))
    t = pd.DataFrame(rows)
    cov = emotion_coverage(raw)
    valid = dict(zip(cov.corpus, cov.share_recordings_all_four >= SPEAKER_NORM_MIN_SHARE))
    t["valid"] = [True if v != "speaker" else bool(valid.get(c, False)) for v, c in zip(t.variant, t.corpus)]
    cov.to_csv(root / "results/adaptation/emotion_coverage.csv", index=False)
    order = {"raw": 0, "corpus": 1, "speaker": 2}
    lines = ["# Feature normalization: does it close the Pooled–LODO gap?", "",
             "Speaker-level folds (repeat 0, seed 42), locked configurations. raw = no normalization (step 8); "
             "corpus = z-score within corpus; speaker = z-score within speaker group (both label-free; the "
             "target's unlabeled recordings are used for its statistics). KEDAS Pooled = sentence-disjoint models.", "",
             "## Emotions per speaker group", "",
             "Speaker normalization removes a group's mean, so it is only meaningful when each group contains all four "
             f"emotions; it is reported as valid when at least {SPEAKER_NORM_MIN_SHARE:.0%} of a corpus's recordings "
             "belong to such groups.", "",
             "| Corpus | Groups | Groups with all four emotions | Share of recordings in such groups | "
             "Median emotions per group | Speaker normalization |", "|---|---|---|---|---|---|"]
    lines += [f"| {r.corpus} | {r.groups} | {r.groups_all_four} ({r.share_groups_all_four:.3f}) | "
              f"{r.share_recordings_all_four:.3f} | {r.median_emotions_per_group:.0f} | "
              f"{'valid' if valid.get(r.corpus) else 'not valid'} |" for r in cov.itertuples()]
    lines += ["", "## Results", "",
              "| Corpus | Normalization | Pooled Macro-F1 [95% CI] | LODO Macro-F1 [95% CI] | Gap | Pooled ECE | "
              "LODO ECE | LODO MSP AUROC |", "|---|---|---|---|---|---|---|---|"]
    for c in CORPORA:
        for v in sorted(t.variant.unique(), key=order.get):
            p = t[(t.variant == v) & (t.view == "Pooled") & (t.corpus == c)]
            l = t[(t.variant == v) & (t.view == "LODO") & (t.corpus == c)]
            if p.empty or l.empty:
                continue
            p, l = p.iloc[0], l.iloc[0]
            lines.append(f"| {c} | {v}{'' if p.valid else ' (not valid)'} | {p.macro_f1:.3f} [{p.f1_ci_low:.3f}, {p.f1_ci_high:.3f}] | "
                         f"{l.macro_f1:.3f} [{l.f1_ci_low:.3f}, {l.f1_ci_high:.3f}] | {p.macro_f1 - l.macro_f1:+.3f} | "
                         f"{p.ece:.3f} | {l.ece:.3f} | {l.msp_auroc:.3f} |")
    lines += ["", "## Mean over SAUDI, YSED and ERD-MA (equal corpus weight)", "",
              "| Normalization | Pooled Macro-F1 | LODO Macro-F1 | Gap | LODO ECE | LODO MSP AUROC |",
              "|---|---|---|---|---|---|"]
    for v in sorted(t.variant.unique(), key=order.get):
        if v == "speaker":
            continue
        p = t[(t.variant == v) & (t.view == "Pooled") & t.corpus.isin(MAIN)]
        l = t[(t.variant == v) & (t.view == "LODO") & t.corpus.isin(MAIN)]
        lines.append(f"| {v} | {p.macro_f1.mean():.3f} | {l.macro_f1.mean():.3f} | "
                     f"{p.macro_f1.mean() - l.macro_f1.mean():+.3f} | {l.ece.mean():.3f} | {l.msp_auroc.mean():.3f} |")
    lines += ["", "Speaker normalization is left out of the mean because it is not valid for every corpus; see the "
              "per-corpus rows."]
    t.to_csv(root / "results/adaptation/normalization.csv", index=False)
    (root / "results/adaptation/normalization.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return t


def summarize_target_speakers(root, raw, rng):
    files = sorted((root / "results/target_speakers").glob("fold*_*/predictions.csv"))
    have = {f.parent.name.split("_", 1)[1] for f in files}
    complete = [t for t in CORPORA if sum(f.parent.name.endswith("_" + t) for f in files) == 5]
    if not set(MAIN) <= set(complete):
        print(f"target speakers: step 12 output incomplete ({len(files)} files) - skipped")
        return None
    files = [f for f in files if f.parent.name.split("_", 1)[1] in complete]
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    d["k_label"] = d.k_label.astype(str)
    rows = []
    for t, g in d.groupby("corpus"):
        folds = g.fold.nunique()
        ok = g.groupby("k_label").fold.nunique()
        labels = [k for k in ok.index if ok[k] == folds]
        ref = {v: raw[(raw.view == v) & (raw.corpus == t)].assign(rep=0) for v in ["Pooled", "LODO"]}
        f1_ref = {v: evaluate(ref[v], rng)["macro_f1"] for v in ref}
        for k in labels:
            z = g[g.k_label == k].rename(columns={"draw": "rep"})
            ev = evaluate(z, rng)
            au = np.nanmean([msp_auroc(s) for _, s in z.groupby("rep")])
            gap = f1_ref["Pooled"] - f1_ref["LODO"]
            rows.append(dict(corpus=t, k_label=k, k_sort=1e9 if k == "all" else float(k),
                             added_groups=float(z.groupby(["rep", "fold"]).k.first().mean()),
                             added_recordings=float(z.groupby(["rep", "fold"]).added_recordings.first().mean()),
                             draws=z.rep.nunique(), msp_auroc=au,
                             pooled_macro_f1=f1_ref["Pooled"], lodo_macro_f1=f1_ref["LODO"],
                             gap_closed=(ev["macro_f1"] - f1_ref["LODO"]) / gap if gap > 0 else np.nan, **ev))
        for v in ["Pooled", "LODO"]:
            ev = evaluate(ref[v], rng)
            rows.append(dict(corpus=t, k_label=f"{v} (step 8)", k_sort=-1 if v == "LODO" else 2e9,
                             msp_auroc=msp_auroc(ref[v]), **ev))
    s = pd.DataFrame(rows).sort_values(["corpus", "k_sort"])
    s.to_csv(root / "results/adaptation/target_speakers.csv", index=False)
    lines = ["# Added target speakers: how much target exposure closes the LODO gap?", "",
             "LODO model of each target plus k speaker groups of the target corpus from the training folds "
             "(test speakers never added), three random draws per k, speaker-level folds (repeat 0, seed 42). "
             "Gap closed = (F1_k − F1_LODO) / (F1_Pooled − F1_LODO).", "",
             "| Target | k (groups added) | Recordings added | Macro-F1 [95% CI] | Gap closed | ECE [95% CI] | "
             "MSP AUROC |", "|---|---|---|---|---|---|---|"]
    for r in s.itertuples():
        rec = "–" if pd.isna(getattr(r, "added_recordings", np.nan)) else f"{r.added_recordings:.1f}"
        gc = "–" if pd.isna(getattr(r, "gap_closed", np.nan)) else f"{r.gap_closed:.3f}"
        lines.append(f"| {r.corpus} | {r.k_label} | {rec} | {r.macro_f1:.3f} [{r.f1_ci_low:.3f}, {r.f1_ci_high:.3f}] | "
                     f"{gc} | {r.ece:.3f} [{r.ece_ci_low:.3f}, {r.ece_ci_high:.3f}] | {r.msp_auroc:.3f} |")
    rs = recovery_speed(d, raw, rng)
    rs.to_csv(root / "results/adaptation/recovery_speed.csv", index=False)
    lines += ["", "## Does confidence reliability recover faster than accuracy?", "",
              "Share of the LODO→Pooled gap closed by k target speaker groups, for Macro-F1 and for MSP AUROC; "
              "difference > 0 = confidence reliability recovers faster. Paired speaker-cluster bootstrap (1,000).", "",
              "| Target | k | F1 gap closed [95% CI] | AUROC gap closed [95% CI] | Difference [95% CI] |",
              "|---|---|---|---|---|"]
    lines += [f"| {r.corpus} | {r.k_label} | {r.f1_share:.3f} [{r.f1_share_ci_low:.3f}, {r.f1_share_ci_high:.3f}] | "
              f"{r.auroc_share:.3f} [{r.auroc_share_ci_low:.3f}, {r.auroc_share_ci_high:.3f}] | "
              f"{r.difference:+.3f} [{r.difference_ci_low:+.3f}, {r.difference_ci_high:+.3f}] |" for r in rs.itertuples()]
    lines += ["", "k = 0 equals LODO with the LODO configuration; 'LODO (step 8)' and 'Pooled (step 8)' are the "
              "reference models of the main analysis. SAUDI groups are emotion-specific clips (small gaps make its "
              "shares unstable). KEDAS: added speakers contribute only one sentence and test speakers are scored on "
              "the other (sentence-disjoint, both directions); its Pooled reference is below LODO, so no gap share is "
              "computed."]
    (root / "results/adaptation/target_speakers.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return s


def fast_auc(err, score):
    n1 = err.sum()
    n0 = len(err) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(score)
    return (r[err == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def recovery_speed(d, raw, rng, n_boot=1000):
    """Share of the LODO->Pooled gap closed by k target speakers, for Macro-F1 and for MSP AUROC.

    Paired speaker-cluster bootstrap over the target's test speakers; LODO and Pooled references are re-evaluated
    in every resample. The difference (AUROC share − F1 share) > 0 means confidence reliability recovers faster
    than accuracy. Targets whose Pooled Macro-F1 is not above LODO (KEDAS) are skipped.
    """
    rows = []
    for t in MAIN:
        L = raw[(raw.view == "LODO") & (raw.corpus == t)].set_index("sample_key")
        P = raw[(raw.view == "Pooled") & (raw.corpus == t)].set_index("sample_key")
        keys = L.index.intersection(P.index)
        y = L.loc[keys, "true_emotion"].map(LABEL).to_numpy()
        groups = L.loc[keys, "group_id"].to_numpy()
        uniq = np.unique(groups)
        pos = {u: np.flatnonzero(groups == u) for u in uniq}

        def arrays(frame):
            f = frame.set_index("sample_key").loc[keys]
            return f.predicted_emotion.map(LABEL).to_numpy(), f[PROB_COLUMNS].to_numpy().max(axis=1)

        ref = {"LODO": arrays(L.reset_index()), "Pooled": arrays(P.reset_index())}
        g = d[d.corpus == t]
        ks = [k for k in sorted(g.k_label.unique(), key=lambda k: 1e9 if k == "all" else float(k)) if k not in ("0", "all")]
        models = {k: [arrays(z) for _, z in g[g.k_label == k].groupby("draw")] for k in ks}

        def metrics(idx):
            out = {}
            for name, (p, m) in ref.items():
                out[name] = (f1_codes(y[idx], p[idx]), fast_auc((y[idx] != p[idx]).astype(int), -m[idx]))
            for k, lst in models.items():
                v = [(f1_codes(y[idx], p[idx]), fast_auc((y[idx] != p[idx]).astype(int), -m[idx])) for p, m in lst]
                out[k] = tuple(np.nanmean(v, axis=0))
            return out

        def shares(mt):
            (fl, al), (fp, ap) = mt["LODO"], mt["Pooled"]
            return {k: ((mt[k][0] - fl) / (fp - fl), (mt[k][1] - al) / (ap - al)) for k in ks}

        point = shares(metrics(np.arange(len(y))))
        boot = {k: [] for k in ks}
        for _ in range(n_boot):
            idx = np.concatenate([pos[u] for u in rng.choice(uniq, len(uniq), replace=True)])
            for k, (sf, sa) in shares(metrics(idx)).items():
                boot[k].append((sf, sa, sa - sf))
        for k in ks:
            b = np.array(boot[k])
            lo, hi = np.nanpercentile(b, [2.5, 97.5], axis=0)
            sf, sa = point[k]
            rows.append(dict(corpus=t, k_label=k, f1_share=sf, f1_share_ci_low=lo[0], f1_share_ci_high=hi[0],
                             auroc_share=sa, auroc_share_ci_low=lo[1], auroc_share_ci_high=hi[1],
                             difference=sa - sf, difference_ci_low=lo[2], difference_ci_high=hi[2]))
    return pd.DataFrame(rows)


def figure(s, out_fig):
    fig, axes = plt.subplots(1, 3, figsize=(17.3, 5.6))
    fig.subplots_adjust(left=.06, right=.985, top=.80, bottom=.2, wspace=.27)
    for ax, (col, lab, letter) in zip(axes, [("macro_f1", "Macro-F1", "A"), ("ece", "ECE (lower is better)", "B"),
                                             ("msp_auroc", "MSP AUROC for errors", "C")]):
        for t in CORPORA:
            z = s[(s.corpus == t) & ~s.k_label.str.contains("step 8")].sort_values("k_sort")
            if z.empty:
                continue
            x = np.arange(len(z))
            ax.plot(x, z[col], color=DARK[t], lw=2.4, marker="o", markersize=7.5, markerfacecolor=CORPUS_COLORS[t],
                    markeredgecolor=DARK[t], ls=":" if t == "KEDAS" else "-",
                    label="KEDAS (sentence-disjoint)" if t == "KEDAS" else t)
            if col == "macro_f1":
                ax.fill_between(x, z.f1_ci_low, z.f1_ci_high, color=CORPUS_COLORS[t], alpha=.30, lw=0)
            if col == "ece":
                ax.fill_between(x, z.ece_ci_low, z.ece_ci_high, color=CORPUS_COLORS[t], alpha=.30, lw=0)
            p = s[(s.corpus == t) & (s.k_label == "Pooled (step 8)")]
            if not p.empty:
                ax.axhline(float(p[col].iloc[0]), color=DARK[t], lw=1.2, ls=(0, (4, 3)), alpha=.85)
        ticks = sorted(set(s[~s.k_label.str.contains("step 8")].k_label), key=lambda k: 1e9 if k == "all" else float(k))
        ax.set_xticks(range(len(ticks)), ticks, fontweight="bold")
        labx(ax, "Target speaker groups added to training (0 = LODO)")
        laby(ax, lab)
        title(ax, f"{letter}. {lab.split(' (')[0]}")
        soften(ax); soft_spines(ax)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(.5, 1.0), fontsize=10.5)
    fig.text(.06, .02, "Mean of three random draws per k over five speaker-level outer folds; bands: 95% speaker-"
             "bootstrap CI. Dashed lines: Pooled model of the same target (step 8).\nx positions are ordinal. KEDAS: added "
             "speakers contribute one sentence and test speakers are scored on the other.",
             fontsize=9.7, fontweight="bold", color=GRAY)
    save(fig, out_fig, "fig_target_speakers")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".", help="project data root (contains features/ and results/)")
    root = Path(ap.parse_args().root).resolve()
    (root / "results/adaptation").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    raw = raw_predictions(root)
    summarize_normalization(root, raw, rng)
    s = summarize_target_speakers(root, raw, rng)
    if s is not None:
        figure(s, root / "results/figures")
    print(f"Wrote {root / 'results/adaptation'}")


if __name__ == "__main__":
    main()
