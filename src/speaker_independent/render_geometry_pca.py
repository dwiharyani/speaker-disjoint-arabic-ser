#!/usr/bin/env python3
"""Step 9 - geometry/leaf summary (Table 6, Figure 6) and the emotion-conditioned PCA figure (Figure 3).

Inputs : results/geometry_leaf/fold*/recordings.csv and audit.json (step 8); feature files (Figure 3)
Outputs: results/geometry_leaf/summary/
           recordings_all.csv        every held-out recording with its margins (Pooled and LODO)
           crosswalk.csv             signature x regime x corpus: n, errors, error rate and Wilson 95% CI
           risk_strata.csv           geometry x confidence strata (lowest quartile = risk / uncertain)
           geometry_leaf.md          Table 6, per-corpus breakdown, LODO comparison, tests, checks
         results/figures/
           fig_geometry_leaf.{png,pdf,svg}   Figure 6 (main protocol, Pooled)
           fig_pca.{png,pdf,svg}             Figure 3
           pca_values.json                   explained variance and corpus counts per emotion

Main protocol (Pooled): SAUDI, YSED and ERD-MA recordings scored by the Pooled models, KEDAS recordings by
the sentence-disjoint Pooled models; every recording appears once.

Signatures: geometric intrusion = geometry margin < 0; competing leaf affinity = leaf margin < 0.
Risk strata: geometry risk = geometry margin in its lowest quartile; uncertain = confidence margin in its
lowest quartile (quartiles over the recordings of the same regime).

Figure 3: for each emotion, PCA of the 88 standardized descriptors over all recordings of that emotion,
with every corpus given the same total weight (weights 1 / n_corpus) in the standardization and in the
covariance, so the largest corpus does not define the axes. Axis labels give the weighted share of
variance; ellipses mark one weighted SD around each corpus centroid.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, Patch
from scipy.stats import mannwhitneyu

from common import CORPORA, EMOTIONS, feature_names, load_data
from figure_style import (BEIGE, BLUE, CORPUS_COLORS, GRAY, GRID, NAVY, PINK, PURPLE, labx, laby, plt, save, soft_spines,
                          soften, title)

SIGNATURES = ["NEITHER", "GEOMETRY_ONLY", "LEAF_ONLY", "BOTH"]
PRETTY = {"NEITHER": "Neither", "GEOMETRY_ONLY": "Geometry only", "LEAF_ONLY": "Leaf affinity only",
          "BOTH": "Both"}
SMALL_N = 30
MAIN_CORPORA = ["SAUDI", "YSED", "ERDMA"]
PCA_MAX_POINTS = 300
# points use the corpus colours of every other figure; ellipses, centroids and point edges use a darker
# shade of the same hue so that the pastel palette keeps enough contrast
PCA_LINE = {"SAUDI": "#C8475F", "YSED": "#2F7FA8", "ERDMA": "#A8692F", "KEDAS": "#7558A6"}


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def load_recordings(root):
    files = sorted((root / "results/geometry_leaf").glob("fold*/recordings.csv"))
    if len(files) != 5:
        raise SystemExit(f"expected 5 fold files from step 8, found {len(files)}")
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    d["correct"] = d.correct.astype(bool)
    d["view"] = np.where(d.regime.str.startswith("LODO"), "LODO", "Pooled")
    geo, leaf = d.geometry_margin < 0, d.leaf_margin < 0
    d["signature"] = np.select([geo & leaf, geo, leaf], ["BOTH", "GEOMETRY_ONLY", "LEAF_ONLY"], "NEITHER")
    files = sorted((root / "results/geometry_leaf").glob("fold*/audit.json"))
    audits = [json.loads(f.read_text()) for f in files]
    return d, audits


def with_strata(d):
    """Geometry risk / uncertain = lowest quartile of each margin, within regime view of the given recordings."""
    d = d.copy()
    for v, g in d.groupby("view"):
        d.loc[g.index, "geometry_risk"] = g.geometry_margin <= g.geometry_margin.quantile(.25)
        d.loc[g.index, "uncertain"] = g.confidence_margin <= g.confidence_margin.quantile(.25)
    d["geometry_risk"] = d.geometry_risk.astype(bool)
    d["uncertain"] = d.uncertain.astype(bool)
    d["stratum"] = (d.geometry_risk.map({True: "Geometry risk", False: "Reference geometry"}) + " + "
                    + d.uncertain.map({True: "uncertain", False: "confident"}))
    return d


def table(g, by):
    rows = []
    for key, z in g.groupby(by, sort=False):
        n, e = len(z), int((~z.correct).sum())
        lo, hi = wilson(e, n)
        rows.append(dict(zip(by, key if isinstance(key, tuple) else (key,)), n=n, errors=e, error_rate=e / n,
                         ci_low=lo, ci_high=hi, median_geometry_margin=z.geometry_margin.median(),
                         median_leaf_margin=z.leaf_margin.median(),
                         median_confidence_margin=z.confidence_margin.median()))
    return pd.DataFrame(rows)


def md_rows(t, first):
    return [f"| {getattr(r, first) if first != 'signature' else PRETTY[r.signature]} | {r.n} | {r.errors} | "
            f"{r.error_rate:.3f} [{r.ci_low:.3f}, {r.ci_high:.3f}] | {r.median_geometry_margin:.3f} | "
            f"{r.median_leaf_margin:.3f} | {r.median_confidence_margin:.3f} |" for r in t.itertuples()]


def summarize(dm, da, audits, out):
    """dm: main scope (SAUDI, YSED, ERD-MA); da: all four corpora."""
    cw = pd.concat([table(dm, ["view", "signature"]).assign(scope="main", corpus="SAUDI+YSED+ERDMA"),
                    table(da, ["view", "signature"]).assign(scope="all", corpus="ALL"),
                    table(da, ["view", "corpus", "signature"]).assign(scope="per_corpus")], ignore_index=True)
    cw.to_csv(out / "crosswalk.csv", index=False)
    rs = pd.concat([table(dm, ["view", "stratum"]).assign(scope="main"),
                    table(da, ["view", "stratum"]).assign(scope="all")], ignore_index=True)
    rs.to_csv(out / "risk_strata.csv", index=False)
    head = "| {} | n | Errors | Error rate [95% CI] | Median geometry margin | Median leaf margin | " \
           "Median confidence margin |\n|---|---|---|---|---|---|---|"
    order = {s: i for i, s in enumerate(SIGNATURES)}
    srt = lambda t: t.sort_values("signature", key=lambda x: x.map(order))
    P = dm[dm.view == "Pooled"]
    K = da[(da.view == "Pooled") & (da.corpus == "KEDAS")]
    lines = ["# Geometry, confidence and leaf affinity (speaker-level folds, out of fold)", "",
             f"Main analysis: SAUDI, YSED and ERD-MA scored by the Pooled models, {len(P):,} recordings "
             f"({int(P.correct.sum()):,} correct, {int((~P.correct).sum()):,} errors). KEDAS ({len(K):,} recordings, "
             f"{int((~K.correct).sum()):,} errors) is scored by the sentence-disjoint Pooled models, which perform below "
             "chance because sentence and emotion are confounded in KEDAS; it is reported separately so that it does "
             "not dominate the error anatomy.", "",
             "## Table 6: signature crosswalk (Pooled; SAUDI, YSED, ERD-MA)", "", head.format("Signature")]
    lines += md_rows(srt(cw[(cw.scope == "main") & (cw.view == "Pooled")]), "signature")
    lines += ["", "## Geometry × confidence strata (Pooled; SAUDI, YSED, ERD-MA)", "", head.format("Stratum")]
    lines += md_rows(rs[(rs.scope == "main") & (rs.view == "Pooled")].sort_values("error_rate"), "stratum")
    lines += ["", "## Correct vs incorrect (Pooled; SAUDI, YSED, ERD-MA; Mann–Whitney U, two-sided)", "",
              "| Margin | Median, correct | Median, error | p |", "|---|---|---|---|"]
    for col, lab in [("geometry_margin", "Geometry"), ("confidence_margin", "Confidence (top-1 − top-2)"),
                     ("leaf_margin", "Leaf affinity")]:
        a, b = P.loc[P.correct, col], P.loc[~P.correct, col]
        p = mannwhitneyu(a, b, alternative="two-sided").pvalue
        lines.append(f"| {lab} | {a.median():.3f} | {b.median():.3f} | {p:.3e} |" if p > 0 else
                     f"| {lab} | {a.median():.3f} | {b.median():.3f} | < 1.000e-300 |")
    lines += ["", "## Signature crosswalk per corpus (Pooled)", "",
              "| Corpus | Signature | n | Errors | Error rate [95% CI] |", "|---|---|---|---|---|"]
    for c in CORPORA:
        z = srt(cw[(cw.scope == "per_corpus") & (cw.view == "Pooled") & (cw.corpus == c)])
        lines += [f"| {c} | {PRETTY[r.signature]} | {r.n} | {r.errors} | {r.error_rate:.3f} "
                  f"[{r.ci_low:.3f}, {r.ci_high:.3f}]{' (n < 30)' if r.n < SMALL_N else ''} |"
                  for r in z.itertuples()]
    lines += ["", "## All four corpora together (Pooled; KEDAS included)", "", head.format("Signature")]
    lines += md_rows(srt(cw[(cw.scope == "all") & (cw.view == "Pooled")]), "signature")
    lines += ["", "## Same crosswalk under LODO (target corpus unseen; SAUDI, YSED, ERD-MA)", "",
              head.format("Signature")]
    lines += md_rows(srt(cw[(cw.scope == "main") & (cw.view == "LODO")]), "signature")
    models = [m for a in audits for m in a["models"]]
    match = [v for a in audits for v in a.get("prediction_match", {}).values()]
    lines += ["", "## Checks", "",
              f"- Leaf-value reconstruction of the raw CatBoost scores: maximum absolute difference "
              f"{max(m['reconstruction_max_abs_diff'] for m in models):.3e} over {len(models)} models "
              f"(layout: {', '.join(sorted({m['leaf_value_layout'] for m in models}))}).",
              f"- Trees per model: {min(m['trees'] for m in models)}–{max(m['trees'] for m in models)}; "
              f"every tree weighted 1/T."]
    if match:
        lines.append(f"- Class probabilities of the refit models vs step 1: maximum absolute difference "
                     f"{max(v['max_abs_prob_diff'] for v in match):.3e} "
                     f"({sum(v['matched'] for v in match):,}/{sum(v['of'] for v in match):,} recordings matched).")
    lines += ["", f"Signatures: intrusion = geometry margin < 0, competing affinity = leaf margin < 0. Strata: "
              "lowest quartile of the geometry margin (risk) and of the confidence margin (uncertain), within the "
              f"recordings of each table. Wilson 95% intervals; groups with n < {SMALL_N} are flagged and should not be "
              "interpreted on their own."]
    (out / "geometry_leaf.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return cw, rs


def bar_ci(ax, x, r, horizontal=False, color=NAVY):
    lo, hi = r.error_rate - r.ci_low, r.ci_high - r.error_rate
    if horizontal:
        ax.errorbar(r.error_rate, x, xerr=[[lo], [hi]], fmt="none", ecolor=color, elinewidth=1.3, capsize=4)
    else:
        ax.errorbar(x, r.error_rate, yerr=[[lo], [hi]], fmt="none", ecolor=color, elinewidth=1.3, capsize=4)


def fig_geometry_leaf(d, cw, rs, out_fig):
    """d: main scope (SAUDI, YSED, ERD-MA) with strata."""
    P = d[d.view == "Pooled"].copy()
    fig = plt.figure(figsize=(17.3, 15.2))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.05, 1.0, 1.0], left=.088, right=.963, top=.955, bottom=.07,
                          hspace=.46, wspace=.27)
    # A
    ax = fig.add_subplot(gs[0, 0])
    groups = [P.loc[P.correct, "geometry_margin"].to_numpy(), P.loc[~P.correct, "geometry_margin"].to_numpy()]
    vp = ax.violinplot(groups, positions=[0, 1], widths=.63, showmeans=False, showmedians=False, showextrema=False)
    for body, col in zip(vp["bodies"], [BLUE, PINK]):
        body.set_facecolor(col); body.set_edgecolor("none"); body.set_alpha(.48)
    rng = np.random.default_rng(20261022)
    for j, (vals, col) in enumerate(zip(groups, [BLUE, PINK])):
        ax.scatter(j + rng.uniform(-.20, .20, len(vals)), vals, s=6, c=col, alpha=.40, edgecolors="none",
                   rasterized=True, zorder=3)
        med = np.median(vals)
        ax.plot([j - .21, j + .21], [med, med], color=NAVY, lw=2.7, zorder=4)
        ax.scatter([j], [med], marker="D", s=65, color=NAVY, zorder=5)
        ax.text(j + .24, med - .25, f"median {med:+.3f}", fontsize=9.0, fontweight="bold", color=NAVY, va="center",
                bbox=dict(facecolor="white", alpha=.70, edgecolor="none", pad=.9))
    ax.set_xticks([0, 1], [f"Correct  (n={len(groups[0]):,})", f"Error  (n={len(groups[1]):,})"], fontweight="bold")
    laby(ax, "True-class geometry margin")
    title(ax, "A. Every recording: geometry-margin distributions")
    ax.axhline(0, ls="--", color=GRAY, lw=1); soften(ax, "y"); soft_spines(ax)
    # B
    ax = fig.add_subplot(gs[0, 1])
    order = ["Reference geometry + confident", "Geometry risk + confident", "Reference geometry + uncertain",
             "Geometry risk + uncertain"]
    z = rs[(rs.scope == "main") & (rs.view == "Pooled")].set_index("stratum").reindex(order).reset_index()
    cols = [BLUE, BEIGE, PINK, PINK]
    for j, r in enumerate(z.itertuples()):
        ax.bar(j, r.error_rate, color=cols[j], width=.60, hatch="//" if r.n < SMALL_N else None, edgecolor="white")
        bar_ci(ax, j, r)
        ax.text(j, r.ci_high + .015, f"{r.error_rate:.3f}\n({r.errors}/{r.n})", ha="center", fontsize=9,
                fontweight="bold", color=NAVY)
    ax.set_xticks(range(4), [s.replace(" + ", "\n+ ") for s in order], fontsize=9.3, fontweight="bold")
    ax.set_ylim(0, max(.55, float(z.ci_high.max()) + .12))
    laby(ax, "Observed error rate")
    title(ax, "B. Geometry × confidence risk strata (retrospective)"); soften(ax, "y"); soft_spines(ax)
    # C
    ax = fig.add_subplot(gs[1, 0])
    w = cw[(cw.scope == "main") & (cw.view == "Pooled")].sort_values("error_rate").reset_index(drop=True)
    colmap = {"NEITHER": BEIGE, "GEOMETRY_ONLY": BLUE, "LEAF_ONLY": PINK, "BOTH": PINK}
    for j, r in enumerate(w.itertuples()):
        ax.barh(j, r.error_rate, color=colmap[r.signature], height=.54,
                hatch="//" if r.n < SMALL_N else None, edgecolor="white")
        bar_ci(ax, j, r, horizontal=True)
        ax.text(r.ci_high + .012, j, f"{r.errors}/{r.n} = {r.error_rate:.3f}" + ("  (n < 30)" if r.n < SMALL_N else ""),
                fontsize=10.1, fontweight="bold", va="center", color=NAVY)
    ax.set_yticks(range(len(w)), [PRETTY[s] for s in w.signature], fontsize=10.2, fontweight="bold")
    ax.set_xlim(0, max(.65, float(w.ci_high.max()) + .22))
    labx(ax, "Observed pooled error rate (whiskers: 95% CI)")
    title(ax, "C. Geometry–leaf signature crosswalk"); soften(ax, "x"); soft_spines(ax)
    # D
    ax = fig.add_subplot(gs[1, 1])
    for flag, col, lab in [(True, BLUE, "Correct"), (False, PINK, "Error")]:
        q = P[P.correct == flag]
        ax.scatter(q.geometry_margin, q.leaf_margin, s=9, c=col, alpha=.40, edgecolors="none", rasterized=True,
                   label=lab)
    ax.axvline(0, ls="--", color=GRAY); ax.axhline(0, ls="--", color=GRAY)
    labx(ax, "True-class geometry margin"); laby(ax, "True–competing leaf affinity margin")
    title(ax, "D. Joint model-space diagnosis on identical recordings")
    ax.legend(frameon=False, loc="upper left", markerscale=2.2); soften(ax); soft_spines(ax)
    # E / F
    qs = ["Q1", "Q2", "Q3", "Q4"]
    P["gquart"] = pd.qcut(P.geometry_margin, 4, labels=qs)
    P["lquart"] = pd.qcut(P.leaf_margin, 4, labels=qs)
    lf = P.groupby("lquart", observed=False).correct.agg(n="size", n_correct="sum")
    err = ((lf.n - lf.n_correct) / lf.n).reindex(qs).to_numpy()
    sg = gs[2, :].subgridspec(1, 2, width_ratios=[1.0, 1.08], wspace=.29)
    ax = fig.add_subplot(sg[0, 0])
    y = np.arange(4)
    ax.barh(y, 1 - err, color=BLUE, height=.59, label="Correct", alpha=.90)
    ax.barh(y, err, left=1 - err, color=PINK, height=.59, label="Error", alpha=.90)
    for j in range(4):
        ax.text(.99, j, f"error rate {err[j]:.3f}", fontsize=10.5, color=NAVY, fontweight="bold", ha="right",
                va="center")
    ax.set_yticks(y, [f"{o}   (n={int(lf.loc[o, 'n']):,})" for o in qs], fontweight="bold")
    ax.invert_yaxis(); ax.set_xlim(0, 1.03)
    ax.set_xticks([0, .25, .5, .75, 1], ["0.000", "0.250", "0.500", "0.750", "1.000"])
    labx(ax, "Share within each leaf-affinity quartile (Q1 = lowest margin)")
    title(ax, "E. Errors concentrate at low leaf-affinity margins")
    ax.legend(loc="lower right", ncol=2, frameon=False, bbox_to_anchor=(1.0, 1.10)); soften(ax, "x"); soft_spines(ax)
    ax2 = fig.add_subplot(sg[0, 1])
    cell = P.groupby(["gquart", "lquart"], observed=False).correct.agg(n="size", n_correct="sum")
    for i, (q, col, mk) in enumerate(zip(qs, [BLUE, PINK, BEIGE, PURPLE], ["o", "s", "D", "^"])):
        rates = []
        for lq in qs:
            r = cell.loc[(q, lq)]
            rates.append((r.n - r.n_correct) / r.n if r.n >= SMALL_N else np.nan)
        ax2.plot(np.arange(4), rates, marker=mk, markersize=7.6, lw=2.4, color=col, label=f"Geometry {q}",
                 markeredgecolor=NAVY, markeredgewidth=.40)
    ax2.set_xlim(-.15, 3.16); ax2.set_ylim(-.04, 1.04)
    ax2.set_xticks(np.arange(4), [f"Leaf {x}" for x in qs], fontweight="bold")
    laby(ax2, "Observed error rate")
    title(ax2, f"F. Conditional error-rate profiles (cells with n ≥ {SMALL_N})")
    ax2.legend(ncol=4, loc="lower right", frameon=False, fontsize=9.0, bbox_to_anchor=(1.0, 1.10)); soften(ax2); soft_spines(ax2)
    n_c = P.corpus.value_counts().reindex(["SAUDI", "YSED", "ERDMA"]).fillna(0).astype(int)
    fig.text(.088, .028, "Pooled out-of-fold predictions, speaker-level folds: " +
             ", ".join(f"{c} n={v:,}" for c, v in n_c.items()) +
             ".  KEDAS (sentence-disjoint evaluation) is reported separately (per-corpus table).  Hatched: n < 30.",
             fontsize=9.7, fontweight="bold", color=GRAY)
    save(fig, out_fig, "fig_geometry_leaf")


def weighted_pca(X, w):
    w = w / w.sum()
    mu = (w[:, None] * X).sum(axis=0)
    sd = np.sqrt((w[:, None] * (X - mu) ** 2).sum(axis=0))
    Z = (X - mu) / np.where(sd > 0, sd, 1.0)
    C = (Z * w[:, None]).T @ Z
    val, vec = np.linalg.eigh(C)
    idx = np.argsort(val)[::-1]
    val, vec = val[idx], vec[:, idx]
    vec *= np.sign(vec[np.abs(vec).argmax(axis=0), np.arange(vec.shape[1])])
    return Z @ vec[:, :2], val[:2] / val.sum(), w


def fig_pca(root, out_fig):
    data, feats = load_data(root)
    fig, axes = plt.subplots(2, 2, figsize=(15.6, 13.0))
    fig.subplots_adjust(left=.07, right=.98, top=.90, bottom=.075, hspace=.30, wspace=.20)
    values = {}
    for ax, emo, letter in zip(axes.ravel(), EMOTIONS, "ABCD"):
        sub = data[data.emotion == emo].reset_index(drop=True)
        X = sub[feats].to_numpy(dtype=float)
        X = np.where(np.isnan(X), np.nanmedian(X, axis=0), X)
        n_c = sub.corpus.map(sub.corpus.value_counts()).to_numpy(dtype=float)
        emb, evr, w = weighted_pca(X, 1.0 / n_c)
        lim = [np.quantile(emb[:, k], [.005, .995]) for k in range(2)]
        rs_ = np.random.default_rng(20261128)
        for c in sorted(CORPORA, key=lambda c: -(sub.corpus == c).sum()):
            m = (sub.corpus == c).to_numpy()
            n = int(m.sum())
            if n > PCA_MAX_POINTS:
                keep = rs_.choice(np.flatnonzero(m), PCA_MAX_POINTS, replace=False)
                m = np.zeros_like(m); m[keep] = True
            big = n >= 100
            ax.scatter(emb[m, 0], emb[m, 1], s=13 if big else 30, c=CORPUS_COLORS[c], alpha=.75 if big else 1.0,
                       edgecolors=PCA_LINE[c], linewidths=.3 if big else .8, rasterized=True, zorder=2 if big else 3)
        for c in CORPORA:
            m = (sub.corpus == c).to_numpy()
            pts = emb[m]
            mu = pts.mean(axis=0)
            cov = np.cov(pts.T)
            val, vec = np.linalg.eigh(cov)
            ang = np.degrees(np.arctan2(vec[1, -1], vec[0, -1]))
            ax.add_patch(Ellipse(mu, 2 * np.sqrt(val[-1]), 2 * np.sqrt(val[0]), angle=ang, fill=False,
                                 edgecolor=PCA_LINE[c], lw=2.4, zorder=5))
            ax.scatter(*mu, marker="X", s=170, c=CORPUS_COLORS[c], edgecolors=PCA_LINE[c], linewidths=1.6, zorder=6)
        counts = sub.corpus.value_counts().reindex(CORPORA).fillna(0).astype(int)
        title(ax, f"{letter}. {emo}", pad=24)
        ax.text(0, 1.012, "   ·   ".join(f"{c} n={counts[c]}" for c in CORPORA), transform=ax.transAxes,
                fontsize=9.6, color=GRAY, va="bottom", fontweight="bold")
        labx(ax, f"PC1 (share of variance {evr[0]:.3f})")
        laby(ax, f"PC2 (share of variance {evr[1]:.3f})")
        pad = [(l[1] - l[0]) * .06 for l in lim]
        ax.set_xlim(lim[0][0] - pad[0], lim[0][1] + pad[0]); ax.set_ylim(lim[1][0] - pad[1], lim[1][1] + pad[1])
        ax.grid(True, color=GRID, lw=.8); ax.set_axisbelow(True); soft_spines(ax)
        values[emo] = dict(explained_variance=[round(float(v), 4) for v in evr], counts=counts.to_dict())
    handles = [Line2D([0], [0], marker="o", ls="None", markersize=11, markerfacecolor=CORPUS_COLORS[c],
                      markeredgecolor=PCA_LINE[c], markeredgewidth=1.4, label=c) for c in CORPORA]
    handles += [Line2D([0], [0], marker="X", ls="None", markersize=11, markerfacecolor="white", markeredgecolor=GRAY,
                       markeredgewidth=1.6, label="corpus centroid"),
                Patch(facecolor="none", edgecolor=GRAY, lw=2.0, label="1 SD ellipse")]
    fig.legend(handles=handles, loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(.5, .975), fontsize=11.5)
    fig.text(.07, .006, f"PCA, centroids and ellipses use every recording with equal total weight per corpus; for "
             f"legibility at most {PCA_MAX_POINTS} randomly chosen points per corpus are drawn.",
             fontsize=10, fontweight="bold", color=GRAY)
    save(fig, out_fig, "fig_pca")
    (out_fig / "pca_values.json").write_text(json.dumps(values, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".", help="project data root (contains features/ and results/)")
    root = Path(ap.parse_args().root).resolve()
    out = root / "results/geometry_leaf/summary"
    out.mkdir(parents=True, exist_ok=True)
    out_fig = root / "results/figures"
    out_fig.mkdir(parents=True, exist_ok=True)
    d, audits = load_recordings(root)
    d.to_csv(out / "recordings_all.csv", index=False)
    dm = with_strata(d[d.corpus.isin(MAIN_CORPORA)])
    da = with_strata(d)
    cw, rs = summarize(dm, da, audits, out)
    fig_geometry_leaf(dm, cw, rs, out_fig)
    fig_pca(root, out_fig)
    print(f"Wrote {out} and figures to {out_fig}")


if __name__ == "__main__":
    main()
