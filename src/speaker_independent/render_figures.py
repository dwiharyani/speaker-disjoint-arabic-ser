#!/usr/bin/env python3
"""Step 7 - manuscript figures for the speaker-independent evaluation, in the published style.

  fig_four_regimes          Within / Cross / Pooled / LODO recognition (main protocol)
  fig_explanation_stability TreeSHAP: stability, frozen-source agreement, independent models,
                            Pooled-LODO agreement vs recognition change, strict-feature ranks
  fig_calibration           probability reliability of Pooled vs LODO

Inputs: results/fixed_cv/ (steps 1-2) and results/shap/summary/ (step 6).
Outputs: results/figures/<name>.{png,pdf,svg} and results/figures/figure_values.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import CORPORA, EMOTIONS, LABEL, ece
from figure_style import (BEIGE, BLUE, CORPUS_COLORS, GRAY, GRID, NAVY, PINK, PURPLE, RC, REGIMES, WHITE,
                          LinearSegmentedColormap, dot_handles, draw_heat, figure, labx, laby, plt, save,
                          soft_spines, soften, title)
from summarize_fixed_cv import main_protocol

E = EMOTIONS
C = CORPORA


def class_f1(d):
    y = d.true_emotion.map(LABEL).to_numpy()
    p = d.predicted_emotion.map(LABEL).to_numpy()
    cm = np.bincount(y * 4 + p, minlength=16).reshape(4, 4)
    denom = cm.sum(0) + cm.sum(1)
    return np.divide(2 * np.diag(cm), denom, out=np.zeros(4), where=denom > 0)


def recall(d, e):
    s = d[d.true_emotion == e]
    return float((s.predicted_emotion == e).mean())


def with_conf(d):
    d = d.copy()
    d["top_probability"] = d[[f"prob_{e}" for e in E]].max(axis=1)
    d["correct"] = d.true_emotion == d.predicted_emotion
    return d


def reliability(d):
    conf = d.top_probability.to_numpy()
    acc = d.correct.to_numpy(dtype=float)
    bi = np.minimum((conf * 10).astype(int), 9)
    return pd.DataFrame([(conf[bi == k].mean(), acc[bi == k].mean(), int((bi == k).sum()))
                         for k in range(10) if (bi == k).any()], columns=["confidence", "accuracy", "n"])


def selective(d, coverage=np.arange(.1, 1.01, .1)):
    d = d.sort_values("top_probability", ascending=False)
    xs, ys = [], []
    for cov in coverage:
        k = max(1, int(round(cov * len(d))))
        xs.append(k / len(d))
        ys.append(1. - float(d.iloc[:k].correct.mean()))
    return xs, ys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    root = Path(ap.parse_args().root).resolve()
    out = root / "results/figures"
    summ = pd.read_csv(root / "results/fixed_cv/summary/summary_metrics.csv")
    files = sorted((root / "results/fixed_cv/speaker").glob("rep*/fold*/predictions.csv"))
    allp = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    mp = with_conf(main_protocol(allp))
    if "model_seed" in allp:
        allp = allp[allp.model_seed.fillna(42).astype(int) == 42]
    allp = allp[~allp.regime.str.startswith("Pooled_size_matched")]
    spk = allp[allp.protocol == "speaker"]
    main = summ[summ.view == "main"]
    values = {}

    def f1(reg, tgt, src=None):
        s = main[(main.regime == reg) & (main.target == tgt)]
        if src is not None:
            s = s[s.source == src]
        return float(s.macro_f1.mean())

    n_rec = {c: int(main[(main.regime == "Within") & (main.target == c)].n.iloc[0]) for c in C}
    reg_by_target = pd.DataFrame({"Within": [f1("Within", c) for c in C],
                                  "Cross": [f1("Cross", c) for c in C],
                                  "Pooled": [f1("Pooled", c, "ALL_4") for c in C],
                                  "LODO": [f1("LODO", c, "OTHER_3") for c in C]}, index=C)
    values["four_regimes_macro_f1"] = reg_by_target.round(4).to_dict()

    # ============================ fig_four_regimes ============================
    fig, gs = figure(top=.92)
    fig.text(.088, .965, "A. Regime-specific test performance   |   Speaker-level 5-fold CV Macro-F1, four corpora "
             "and 12 directional tests   |   KEDAS Within and Pooled on unseen sentences",
             fontsize=12.2, fontweight="bold", color=NAVY)
    gs_top = gs[0, :].subgridspec(1, 4, wspace=.30)
    for j, c in enumerate(C):
        ax = fig.add_subplot(gs_top[0, j])
        rs = ["Within", "Pooled", "Cross", "LODO"]
        for i, r in enumerate(rs):
            v = float(reg_by_target.loc[c, r])
            ax.barh(i, 1, color="#F2F6F9", height=.53, zorder=1)
            ax.barh(i, v, color=RC[r], height=.53, zorder=2)
            ax.scatter(v, i, color=RC[r], s=80, edgecolor=NAVY, linewidth=.5, zorder=3)
            ax.text(min(.97, v + .035), i, f"{v:.3f}", va="center", fontweight="bold", fontsize=10.4, color=NAVY)
        ax.set_ylim(3.55, -.75)
        ax.set_xlim(0, 1.11)
        ax.set_xticks([0, .25, .5, .75, 1.0])
        ax.set_yticks(np.arange(4), rs if j == 0 else [])
        ax.set_title(f"{c}  ·  n={n_rec[c]:,}", fontweight="bold", color=NAVY, pad=15)
        ax.grid(axis="x", color=GRID, zorder=0)
        ax.set_axisbelow(True)
        soft_spines(ax)
        if j == 2:
            ax.set_xlabel("Macro-F1 (Cross = incoming mean)", fontweight="bold", color=NAVY, labelpad=11)

    ax = fig.add_subplot(gs[1, 0])
    cross = main[main.regime == "Cross"]
    matr = np.array([[f1("Within", s) if s == t else
                      float(cross[(cross.source == s) & (cross.target == t)].macro_f1.iloc[0]) for t in C] for s in C])
    draw_heat(ax, matr, C, C, "B. Directional transfer map  ·  diagonal is Within", vmin=0, vmax=1, fmt=".3f",
              cmap=LinearSegmentedColormap.from_list("transfer_minimal", ["#FFFFFF", "#F5F9FA", "#E7F0F4"]))
    for idx in range(4):
        ax.add_patch(plt.Rectangle((idx - .48, idx - .48), .96, .96, fill=True, facecolor="#F6EEE8", lw=0, zorder=1))
        ax.text(idx, idx, f"{matr[idx, idx]:.3f}", ha="center", va="center", fontsize=10.2, fontweight="bold",
                color=NAVY, zorder=3)
        ax.add_patch(plt.Rectangle((idx - .49, idx - .49), .98, .98, fill=False, lw=1.0, edgecolor="#CFBAA6", zorder=2))
    labx(ax, "Target corpus")
    laby(ax, "Training source")
    soft_spines(ax)

    ax = fig.add_subplot(gs[1, 1])
    for j, c in enumerate(C):
        q = cross[cross.target == c].macro_f1.to_numpy()
        m = q.mean()
        ax.plot([q.min(), q.max()], [j, j], lw=4, color=BEIGE, alpha=.55, zorder=1)
        for k, v in enumerate(sorted(q)):
            ax.scatter(v, j + (k - 1) * .105, s=110, color=BEIGE, edgecolor=NAVY, linewidth=.5, zorder=4)
        ax.scatter(m, j, s=195, color=NAVY, marker="|", linewidth=2, zorder=5)
        ax.text(max(.59, cross.macro_f1.max() + .05), j, f"mean {m:.3f}", va="center", fontsize=10.4,
                fontweight="bold", color=NAVY)
    ax.set_yticks(np.arange(4), C, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(min(.10, cross.macro_f1.min() - .05), max(.82, cross.macro_f1.max() + .28))
    labx(ax, "Cross Macro-F1  ·  dots = incoming sources; vertical mark = mean")
    title(ax, "C. The three incoming Cross transfers per target")
    soften(ax, "x")
    soft_spines(ax)

    ax = fig.add_subplot(gs[2, 0])
    prof = {}
    for r in ["Within", "Pooled", "LODO"]:
        prof[r] = np.mean([class_f1(mp[(mp.regime == r) & (mp.target_corpus == c)]) for c in C], axis=0)
    cr = mp[mp.regime == "Cross"]
    prof["Cross"] = np.mean([class_f1(d) for _, d in cr.groupby(["source_corpus", "target_corpus"])], axis=0)
    for j, r in enumerate(REGIMES):
        ax.plot(prof[r], np.arange(4) + (j - 1.5) * .15, color=RC[r], lw=2.8, alpha=.92, label=r, marker="o",
                markersize=8, markeredgecolor=NAVY, markeredgewidth=.45)
    ax.set_yticks(np.arange(4), E, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(0, 1.04)
    labx(ax, "Mean emotion-level F1 across protocols")
    title(ax, "D. Emotion profiles change under domain shift")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(.5, -.12), frameon=False, fontsize=9.8)
    soften(ax, "x")
    soft_spines(ax)
    values["emotion_profiles_f1"] = {r: dict(zip(E, np.round(v, 4))) for r, v in prof.items()}

    ax = fig.add_subplot(gs[2, 1])
    seen = spk[(spk.regime == "Within") & (spk.target_corpus == "KEDAS")]
    new = mp[(mp.regime == "Within") & (mp.target_corpus == "KEDAS")]
    lodo_k = mp[(mp.regime == "LODO") & (mp.target_corpus == "KEDAS")]
    rec = {}
    for j, e in enumerate(E):
        vals = [(recall(seen, e), BLUE), (recall(new, e), BEIGE), (recall(lodo_k, e), PINK)]
        rec[e] = [round(v, 4) for v, _ in vals]
        xs = [v for v, _ in vals]
        ax.plot([min(xs), max(xs)], [j, j], lw=4, color="#DCE5EC", zorder=1)
        for k, (v, col) in enumerate(vals):
            ax.scatter(v, j, s=128, c=col, edgecolor=NAVY, linewidth=.5, zorder=3)
            ax.text(v, j + [.30, -.21, -.42][k], f"{v:.3f}", ha="center", fontsize=9.3, color=NAVY,
                    fontweight="bold")
    ax.set_yticks(np.arange(4), E, fontweight="bold")
    ax.set_xlim(-.07, 1.07)
    ax.set_ylim(3.55, -.75)
    labx(ax, "Class recall")
    title(ax, "E. KEDAS: seen sentences vs new sentences vs unseen corpus", pad=12)
    soften(ax, "x")
    soft_spines(ax)
    ax.legend(handles=dot_handles([("Within · seen sentences", BLUE, "o"), ("Within · new sentences", BEIGE, "o"),
                                   ("LODO", PINK, "o")]), ncol=3, frameon=False, loc="upper center",
              bbox_to_anchor=(.5, -.12), fontsize=9.8)
    values["kedas_recall_seen_new_lodo"] = rec
    save(fig, out, "fig_four_regimes")

    # ============================ fig_calibration ============================
    fig, gs = figure(height=12.25, height_ratios=(1.22, 1.18, .62), top=.955, hspace=.50)
    ax = fig.add_subplot(gs[0, 0])
    xs = np.arange(4)
    ww = .33
    e_p = [float(main[(main.regime == "Pooled") & (main.source == "ALL_4") & (main.target == c)].ece.iloc[0]) for c in C]
    e_l = [float(main[(main.regime == "LODO") & (main.source == "OTHER_3") & (main.target == c)].ece.iloc[0]) for c in C]
    ax.bar(xs - ww / 2, e_p, width=ww, color=BLUE, label="Pooled")
    ax.bar(xs + ww / 2, e_l, width=ww, color=PINK, label="LODO")
    ax.set_xticks(xs, C, fontweight="bold")
    laby(ax, "10-bin Expected Calibration Error")
    title(ax, "A. ECE by target corpus: Pooled vs LODO")
    ax.legend(frameon=False)
    soften(ax, "y")
    values["ece_by_corpus"] = {"Pooled": dict(zip(C, np.round(e_p, 4))), "LODO": dict(zip(C, np.round(e_l, 4)))}

    pooled = mp[mp.regime == "Pooled"]
    lodo = mp[mp.regime == "LODO"]
    ax = fig.add_subplot(gs[0, 1])
    ax.plot([0, 1], [0, 1], ls="--", lw=1.5, color=GRAY, label="Ideal calibration")
    rel_ece = {}
    for d, col, name in [(pooled, BLUE, "Pooled"), (lodo, PINK, "LODO")]:
        for scope, ls, sel in [("SAUDI, YSED, ERDMA", "-", d.target_corpus != "KEDAS"),
                               ("KEDAS", ":", d.target_corpus == "KEDAS")]:
            s = d[sel]
            e_val = ece(s.top_probability.to_numpy(), s.correct.to_numpy(dtype=float))
            rel_ece[f"{name} · {scope}"] = round(e_val, 4)
            re = reliability(s)
            ax.plot(re.confidence, re.accuracy, "o" + ls, ms=7, lw=2.4, color=col,
                    label=f"{name} · {scope} (ECE={e_val:.3f})")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    labx(ax, "Mean confidence in predicted class")
    laby(ax, "Observed accuracy")
    title(ax, f"B. Reliability curves across all {len(pooled) // allp.rep.nunique():,} recordings")
    ax.legend(loc="upper left", frameon=False, fontsize=9.0)
    soften(ax)
    values["reliability_ece"] = rel_ece

    ax = fig.add_subplot(gs[1, 0])
    p0, l0 = pooled[pooled.rep == 0], lodo[lodo.rep == 0]
    samples = [p0.loc[p0.correct, "top_probability"].to_numpy(), p0.loc[~p0.correct, "top_probability"].to_numpy(),
               l0.loc[l0.correct, "top_probability"].to_numpy(), l0.loc[~l0.correct, "top_probability"].to_numpy()]
    rng = np.random.default_rng(20261022)
    for j, (points, color) in enumerate(zip(samples, [BLUE, BLUE, PINK, PINK])):
        ax.scatter(points, j + rng.uniform(-.125, .125, len(points)), s=8, c=color, alpha=.45, edgecolors="none",
                   rasterized=True, zorder=2)
        hist, edges = np.histogram(points, bins=45, range=(0, 1), density=True)
        kernel = np.exp(-.5 * (np.arange(-5, 6) / 2.0) ** 2)
        kernel /= kernel.sum()
        density = np.convolve(hist, kernel, mode="same")
        mids = (edges[1:] + edges[:-1]) / 2
        ax.fill_between(mids, j + .18, j + .18 + .30 * density / max(density.max(), 1e-10), color=color, alpha=.38,
                        lw=0, zorder=1)
        med = float(np.median(points)) if len(points) else np.nan
        ax.plot([med, med], [j - .18, j + .46], color=NAVY, lw=1.8, zorder=4)
        ax.text(1.005, j + .1, f"n={len(points):,}", fontsize=9.3, fontweight="bold", color=NAVY, ha="left")
    ax.set_yticks(range(4), ["Pooled · correct", "Pooled · error", "LODO · correct", "LODO · error"],
                  fontweight="bold", fontsize=10.2)
    ax.set_ylim(3.8, -.45)
    ax.set_xlim(.15, 1.16)
    labx(ax, "Top-class predicted probability  ·  each dot = one recording")
    title(ax, f"C. Full confidence distributions (all {len(p0) + len(l0):,} observations)")
    soften(ax, "x")
    soft_spines(ax)

    ax = fig.add_subplot(gs[1, 1])
    for d, color, name in [(p0, BLUE, "Pooled"), (l0, PINK, "LODO")]:
        for scope, ls, sel in [("SAUDI, YSED, ERDMA", "-", d.target_corpus != "KEDAS"),
                               ("KEDAS", ":", d.target_corpus == "KEDAS")]:
            x_, y_ = selective(d[sel])
            ax.plot(x_, y_, "o" + ls, lw=2.5, ms=6.5, color=color, label=f"{name} · {scope}")
    ax.set_xlim(.08, 1.02)
    ax.set_ylim(0, 1.0)
    labx(ax, "Retained test coverage")
    laby(ax, "Selective error rate")
    title(ax, "D. Confidence-based abstention: Pooled vs LODO")
    ax.legend(frameon=False, fontsize=9.0, ncol=1, loc="center left", bbox_to_anchor=(.01, .42))
    soften(ax)

    sg = gs[2, :].subgridspec(1, 4, wspace=.23)
    err = {}
    for j, c in enumerate(C):
        ax = fig.add_subplot(sg[0, j])
        sub = lodo[lodo.target_corpus == c]
        vals = [1 - recall(sub, e) for e in E]
        err[c] = dict(zip(E, np.round(vals, 4)))
        for k, v in enumerate(vals):
            ax.plot([0, v], [k, k], color="#E6EBF0", lw=4.0, zorder=1, solid_capstyle="round")
            ax.scatter(v, k, color=PINK, s=82, edgecolor=NAVY, linewidth=.36, zorder=3)
            ax.text(min(v + .035, 1.02), k, f"{v * 100:.0f}%", ha="left", va="center", color=NAVY, fontweight="bold",
                    fontsize=9.7)
        ax.set_xlim(-.025, 1.16)
        ax.set_ylim(3.50, -.50)
        ax.set_yticks(np.arange(4), E if j == 0 else [], fontweight="bold", fontsize=9.8)
        ax.set_xticks([0, .25, .5, .75, 1], ["0", "25", "50", "75", "100"], fontsize=9.3)
        ax.set_title(f"{c}   (n={n_rec[c]:,})", fontsize=12, color=NAVY, fontweight="bold", pad=10)
        soften(ax, "x")
        soft_spines(ax)
        if j == 0:
            y_head = ax.get_position().y1 + .045
    fig.text(.088, y_head, "E. LODO error rates by true emotion  ·  compact per-corpus comparison", fontsize=13.0,
             fontweight="bold", color=NAVY)
    fig.text(.088, .030, "SAUDI provides clip identities only, so its folds are clip-disjoint rather than "
             "speaker-disjoint; KEDAS Pooled is evaluated on sentences unseen in training.",
             fontsize=9.7, fontweight="bold", color=GRAY)
    values["lodo_error_by_emotion"] = err
    save(fig, out, "fig_calibration")

    # ============================ fig_explanation_stability ============================
    sdir = root / "results/shap/summary"
    if not (sdir / "pooled_lodo_rank_stability.csv").exists():
        print("results/shap/summary not found - fig_explanation_stability skipped (run steps 5-6)")
    else:
        stab = pd.read_csv(sdir / "within_stability.csv").set_index("corpus")
        drift = pd.read_csv(sdir / "frozen_source.csv")
        indep = pd.read_csv(sdir / "independent_models.csv")
        t5 = pd.read_csv(sdir / "pooled_lodo_rank_stability.csv").set_index("target")
        track = pd.read_csv(sdir / "strict_tracking.csv")
        strict_set = "re-derived" if (track.set == "re-derived").any() else "original"
        strict = track[track.set == strict_set].copy()
        fig, gs = figure(top=.955)

        ax = fig.add_subplot(gs[0, 0])
        lo = min(stab[["mean_spearman", "top10_jaccard", "top20_jaccard"]].min().min() - .05, .55)
        for j, c in enumerate(C):
            d = stab.loc[c]
            xs_ = [d.mean_spearman, d.top10_jaccard, d.top20_jaccard]
            ax.plot([min(xs_), max(xs_)], [j, j], lw=5, color=BEIGE, alpha=.55)
            for xval, mark, col in zip(xs_, ["o", "s", "D"], [BLUE, PINK, BEIGE]):
                ax.scatter(xval, j, s=125, marker=mark, c=col, edgecolors=NAVY, linewidths=.5, zorder=3)
            ax.text(1.025, j, f"ρ {d.mean_spearman:.3f}", va="center", fontsize=10.0, fontweight="bold", color=NAVY)
        ax.set_yticks(np.arange(4), C, fontweight="bold")
        ax.invert_yaxis()
        ax.set_xlim(lo, 1.17)
        ax.set_xticks([t for t in ax.get_xticks() if lo <= t <= 1.0 + 1e-9])
        labx(ax, "Stability across speaker-bootstrap resamples")
        title(ax, "A. Within-corpus ranking stability")
        soften(ax, "x")
        soft_spines(ax)
        ax.legend(handles=dot_handles([("Spearman ρ", BLUE, "o"), ("Top-10 Jaccard", PINK, "s"),
                                       ("Top-20 Jaccard", BEIGE, "D")]), loc="upper left", bbox_to_anchor=(.01, .97),
                  ncol=1, frameon=False, fontsize=9.1)

        ax = fig.add_subplot(gs[0, 1])
        for s_ in C:
            q = drift[drift.source_model == s_]
            ax.scatter(q.global_rank_spearman, q.macro_f1, c=CORPUS_COLORS[s_], edgecolors=NAVY, linewidths=.5, s=115,
                       label=f"{s_} source", zorder=3)
        x0 = min(.89, drift.global_rank_spearman.min() - .01)
        ax.set_xlim(x0, 1.0)
        ax.set_ylim(max(0, drift.macro_f1.min() - .04), drift.macro_f1.max() + .06)
        labx(ax, "Frozen source-model SHAP rank ρ")
        laby(ax, "Cross-Corpus Macro-F1")
        title(ax, "B. High frozen-model rank agreement, weak transfer F1")
        ax.legend(ncol=2, loc="upper left", frameon=False, fontsize=9.2)
        soften(ax)
        soft_spines(ax)

        ax = fig.add_subplot(gs[1, 0])
        indep["pair"] = indep.corpus_a + "–" + indep.corpus_b
        pairs = list(dict.fromkeys(indep.pair))
        scopes = ["overall"] + E
        mat = np.array([[float(indep[(indep.scope == sc) & (indep.pair == p)].spearman.iloc[0]) for p in pairs]
                        for sc in scopes])
        ax.imshow(mat, aspect="auto", cmap=LinearSegmentedColormap.from_list("rank", ["#F4B6C2", "#F9F9F9", "#A9D6E5"]),
                  vmin=-.2, vmax=.45)
        ax.set_xticks(np.arange(len(pairs)), pairs, fontweight="bold", fontsize=10.3)
        ax.set_yticks(range(len(scopes)), ["Overall"] + E, fontweight="bold")
        for i in range(len(scopes)):
            for j in range(len(pairs)):
                ax.text(j, i, f"{mat[i, j]:+.3f}", ha="center", va="center", color=NAVY, fontweight="bold", fontsize=11.2)
        for k in np.arange(-.5, len(pairs), 1):
            ax.axvline(k, lw=2.5, color=WHITE)
        for k in np.arange(-.5, len(scopes), 1):
            ax.axhline(k, lw=2.5, color=WHITE)
        ax.tick_params(length=0)
        title(ax, "C. Independently trained models: emotion-specific rank ρ")

        ax = fig.add_subplot(gs[1, 1])
        for j, c in enumerate(C):
            r = t5.loc[c]
            ax.scatter(r.spearman, r.delta_macro_f1, s=175, c=[BLUE, PINK, BEIGE, PURPLE][j], edgecolor=NAVY,
                       linewidth=.5, zorder=3)
            offset = {"SAUDI": (9, 10), "YSED": (9, -18), "ERDMA": (9, 10), "KEDAS": (9, 10)}[c]
            ax.annotate(c, (r.spearman, r.delta_macro_f1), xytext=offset,
                        textcoords="offset points", color=NAVY, fontweight="bold", fontsize=10.5)
        ax.axhline(0, lw=1.0, color=GRAY, ls="--")
        ylo, yhi = t5.delta_macro_f1.min(), t5.delta_macro_f1.max()
        ax.set_ylim(min(-.05, ylo - .08), max(.05, yhi + .08))
        ax.set_xlim(min(.14, t5.spearman.min() - .06), 1.04)
        labx(ax, "Target-matched Pooled–LODO SHAP ρ")
        laby(ax, "Δ Macro-F1 (LODO − Pooled)")
        title(ax, "D. Unseen domains reshape explanations and accuracy")
        soften(ax)
        soft_spines(ax)

        ax = fig.add_subplot(gs[2, :])
        diags = list(dict.fromkeys(zip(strict.emotion, strict.feature)))
        strict["d_order"] = [diags.index((e, f)) for e, f in zip(strict.emotion, strict.feature)]
        strict["t_order"] = strict.target.map({c: i for i, c in enumerate(C)})
        strict = strict.sort_values(["d_order", "t_order"]).reset_index(drop=True)
        xx = strict.d_order.to_numpy() * (len(C) + 1) + strict.t_order.to_numpy()
        ax.scatter(xx - .13, strict.pooled_rank, color=BLUE, s=92, label="Pooled rank", zorder=4, edgecolor=NAVY,
                   linewidth=.35)
        ax.scatter(xx + .13, strict.lodo_rank, color=PINK, s=92, label="LODO rank", zorder=4, edgecolor=NAVY,
                   linewidth=.35)
        for x0, r in zip(xx, strict.itertuples()):
            ax.plot([x0 - .13, x0 + .13], [r.pooled_rank, r.lodo_rank], color="#B7C5D0", lw=1.7)
        ymax = max(22.5, float(strict[["pooled_rank", "lodo_rank"]].max().max()) + 3)
        ax.set_ylim(ymax, -4.5)
        ax.set_xticks(xx, list(strict.target), fontsize=9.9, fontweight="bold")
        for k, (e, f) in enumerate(diags):
            x0 = k * (len(C) + 1)
            ax.text(x0 + (len(C) - 1) / 2, -2.6, f"{e} · {f}" if len(diags) <= 3 else f"{e}\n{f}",
                    ha="center", va="center", fontsize=9.6 if len(diags) <= 3 else 7.6, fontweight="bold",
                    color=NAVY)
            if k:
                ax.axvline(x0 - 1, color=GRID, lw=1.0)
        ax.axhline(20.5, color=GRAY, lw=.9, ls=(0, (3, 3)))
        ax.text(xx.max() + .55, 20.5, "top 20", va="bottom", ha="right", fontsize=9.0, color=GRAY)
        ax.set_xlim(xx.min() - .7, xx.max() + .7)
        laby(ax, "SHAP rank (1 = highest importance)")
        n = len(diags)
        title(ax, f"E. {n} strict diagnostic{'s' if n != 1 else ''} × {len(C)} unseen corpora: "
                  "rank changes from Pooled to LODO")
        ax.legend(ncol=2, loc="lower right", bbox_to_anchor=(1.0, 1.0), frameon=False, borderaxespad=.2)
        soften(ax, "y")
        soft_spines(ax)
        values["strict_tracking"] = strict.drop(columns=["d_order", "t_order"]).round(4).to_dict(orient="records")
        values["strict_set"] = strict_set
        save(fig, out, "fig_explanation_stability")
        values["pooled_lodo_rank_stability"] = t5.round(4).reset_index().to_dict(orient="records")

    (out / "figure_values.json").write_text(json.dumps(values, indent=2, default=float))
    print(f"Wrote figures to {out}")


if __name__ == "__main__":
    main()
