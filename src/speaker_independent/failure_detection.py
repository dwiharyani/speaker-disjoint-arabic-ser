#!/usr/bin/env python3
"""Step 10 - does CatBoost leaf affinity carry information about errors beyond softmax confidence?

Input : results/geometry_leaf/fold*/recordings.csv (step 8; out-of-fold, speaker-level folds)
Output: results/failure_detection/{failure_detection.md, auroc.csv, risk_coverage.csv}
        results/figures/fig_failure_detection.{png,pdf,svg}

Scopes: Pooled and LODO predictions of SAUDI, YSED and ERD-MA (main); every corpus separately; KEDAS
(sentence-disjoint Pooled models) is reported separately and never pooled with the main scope.

Only label-free scores are compared. (A retrospective comparison that gives the leaf margin the true label
but not the softmax score is not a fair test, because any true-label quantity from the model predicts its
errors almost by construction; such margins are used only descriptively, in Table 6.)

Analysis B - label-free failure detection (usable at test time; no true label)
      MSP        maximum softmax probability
      margin     softmax top-1 minus top-2
      leaf       leaf margin of the predicted class: A_pred - max_{k != pred} A_k
      MSP+leaf   logistic regression on MSP and leaf, out of fold as above

Metrics: AUROC for detecting errors (higher score = more likely error), area under the risk-coverage curve
(AURC; lower is better) and selective error at 50% and 80% coverage. Differences between scores are paired
and their 95% intervals come from 1,000 speaker-cluster bootstrap resamples.

Decision rules, fixed before the results were seen:
    leaf affinity is a useful label-free signal if the 95% CI of AUROC(MSP+leaf) - AUROC(MSP) lies above 0;
    it outperforms softmax confidence if the CI of AUROC(leaf) - AUROC(MSP) lies above 0.
    Evaluated in the main scope for Pooled and LODO; LODO (unseen target) is the primary test.
Confidence collapse: AUROC of MSP in Pooled vs LODO, with the paired difference and its CI, per corpus.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import CORPORA, EMOTIONS, PROB_COLUMNS, SEED
from figure_style import BEIGE, BLUE, GRAY, NAVY, PINK, PURPLE, labx, laby, plt, save, soft_spines, soften, title

MAIN = ["SAUDI", "YSED", "ERDMA"]
N_BOOT = 1000
OUT_DIR = "results/failure_detection"
AFF = [f"aff_{e}" for e in EMOTIONS]
COMPARISONS = [("B", "MSP+leaf", "MSP"), ("B", "leaf", "MSP"), ("B", "margin", "MSP")]


def load(root):
    files = sorted((root / "results/geometry_leaf").glob("fold*/recordings.csv"))
    if len(files) != 5:
        raise SystemExit(f"expected 5 fold files from step 8, found {len(files)}")
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    missing = [c for c in AFF if c not in d.columns]
    if missing:
        raise SystemExit("step 8 output has no affinity vector - rerun step 8 with the current package")
    d["error"] = (~d.correct.astype(bool)).astype(int)
    d["view"] = np.where(d.regime.str.startswith("LODO"), "LODO", "Pooled")
    P, A = d[PROB_COLUMNS].to_numpy(), d[AFF].to_numpy()
    pred = P.argmax(axis=1)
    d["msp"] = P.max(axis=1)
    Ao = A.copy()
    Ao[np.arange(len(d)), pred] = -np.inf
    d["leaf_pred_margin"] = A[np.arange(len(d)), pred] - Ao.max(axis=1)
    d["affinity_agrees"] = (A.argmax(axis=1) == pred).astype(int)
    return d


def oof_logit(g, cols):
    """Out-of-fold error probability from logistic regression; folds keep speakers together."""
    X, y, groups = g[cols].to_numpy(float), g.error.to_numpy(), g.group_id.to_numpy()
    out = np.full(len(g), np.nan)
    for tr, te in GroupKFold(n_splits=min(5, len(np.unique(groups)))).split(X, y, groups):
        if len(np.unique(y[tr])) < 2:
            out[te] = y[tr].mean()
            continue
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X[tr], y[tr])
        out[te] = m.predict_proba(X[te])[:, 1]
    return out


def scores(g):
    """Error scores: higher = more likely an error."""
    s = {"MSP": -g.msp.to_numpy(), "margin": -g.confidence_margin.to_numpy(),
         "leaf": -g.leaf_pred_margin.to_numpy(), "MSP+leaf": oof_logit(g, ["msp", "leaf_pred_margin"])}
    return pd.DataFrame(s, index=g.index)


def aurc(err, score):
    order = np.argsort(score, kind="mergesort")           # most confident (lowest error score) first
    e = err[order]
    risk = np.cumsum(e) / np.arange(1, len(e) + 1)
    return float(risk.mean()), risk


def selective_error(err, score, coverage):
    k = max(1, int(round(coverage * len(err))))
    return float(err[np.argsort(score, kind="mergesort")[:k]].mean())


def safe_auc(y, s):
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else np.nan


def evaluate(g, S, rng):
    y = g.error.to_numpy()
    rows = {}
    for name in S.columns:
        s = S[name].to_numpy()
        rows[name] = dict(auroc=safe_auc(y, s), aurc=aurc(y, s)[0], sel_err_50=selective_error(y, s, .5),
                          sel_err_80=selective_error(y, s, .8))
    # speaker-cluster bootstrap
    groups = g.group_id.to_numpy()
    uniq = np.unique(groups)
    idx_by = {u: np.flatnonzero(groups == u) for u in uniq}
    boot = {n: [] for n in S.columns}
    Sv = {n: S[n].to_numpy() for n in S.columns}
    for _ in range(N_BOOT):
        take = np.concatenate([idx_by[u] for u in rng.choice(uniq, len(uniq), replace=True)])
        yb = y[take]
        for n in S.columns:
            boot[n].append(safe_auc(yb, Sv[n][take]))
    boot = {n: np.array(v) for n, v in boot.items()}
    for n in S.columns:
        rows[n]["auroc_ci_low"], rows[n]["auroc_ci_high"] = np.nanpercentile(boot[n], [2.5, 97.5])
    diffs = []
    for analysis, a, b in COMPARISONS:
        dv = boot[a] - boot[b]
        lo, hi = np.nanpercentile(dv, [2.5, 97.5])
        diffs.append(dict(analysis=analysis, comparison=f"{a} − {b}",
                          delta_auroc=rows[a]["auroc"] - rows[b]["auroc"], ci_low=lo, ci_high=hi,
                          ci_above_zero=bool(lo > 0)))
    return rows, diffs


def run(d):
    rng = np.random.default_rng(SEED)
    scopes = [("main", MAIN)] + [(c, [c]) for c in CORPORA]
    au, de, rc = [], [], []
    for view in ["Pooled", "LODO"]:
        for scope, corpora in scopes:
            g = d[(d.view == view) & d.corpus.isin(corpora)].reset_index(drop=True)
            if g.error.nunique() < 2:
                continue
            S = scores(g)
            rows, diffs = evaluate(g, S, rng)
            for n, r in rows.items():
                au.append(dict(view=view, scope=scope, score=n, n=len(g), errors=int(g.error.sum()), **r))
            for r in diffs:
                de.append(dict(view=view, scope=scope, n=len(g), **r))
            if scope == "main":
                y = g.error.to_numpy()
                for n in ["MSP", "leaf", "MSP+leaf"]:
                    _, risk = aurc(y, S[n].to_numpy())
                    cov = np.arange(1, len(y) + 1) / len(y)
                    keep = np.unique(np.linspace(0, len(y) - 1, 200).astype(int))
                    rc.append(pd.DataFrame(dict(view=view, score=n, coverage=cov[keep], risk=risk[keep])))
    return pd.DataFrame(au), pd.DataFrame(de), pd.concat(rc, ignore_index=True), collapse(d, rng)


def collapse(d, rng):
    """AUROC of MSP and leaf on the same recordings under Pooled and under LODO; paired speaker bootstrap."""
    rows = []
    for scope, corpora in [("main", MAIN)] + [(c, [c]) for c in CORPORA]:
        P = d[(d.view == "Pooled") & d.corpus.isin(corpora)].set_index("sample_key")
        L = d[(d.view == "LODO") & d.corpus.isin(corpora)].set_index("sample_key")
        keys = P.index.intersection(L.index)
        P, L = P.loc[keys], L.loc[keys]
        groups = P.group_id.to_numpy()
        uniq = np.unique(groups)
        idx_by = {u: np.flatnonzero(groups == u) for u in uniq}
        for name, col in [("MSP", "msp"), ("leaf", "leaf_pred_margin")]:
            yp, yl = P.error.to_numpy(), L.error.to_numpy()
            sp, sl = -P[col].to_numpy(), -L[col].to_numpy()
            ap, al = safe_auc(yp, sp), safe_auc(yl, sl)
            bd = []
            for _ in range(N_BOOT):
                t = np.concatenate([idx_by[u] for u in rng.choice(uniq, len(uniq), replace=True)])
                bd.append(safe_auc(yp[t], sp[t]) - safe_auc(yl[t], sl[t]))
            lo, hi = np.nanpercentile(bd, [2.5, 97.5])
            rows.append(dict(scope=scope, score=name, n=len(keys), auroc_pooled=ap, auroc_lodo=al,
                             drop=ap - al, ci_low=lo, ci_high=hi))
    return pd.DataFrame(rows)


def report(au, de, co):
    f = lambda x: "–" if pd.isna(x) else f"{x:.3f}"
    ci = lambda r: f"{r.delta_auroc:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}]"
    lines = ["# Failure detection: do label-free leaf affinities flag errors that softmax confidence misses?", "",
             "Out-of-fold predictions on speaker-level folds (step 8). Main scope: SAUDI, YSED and ERD-MA. "
             "AUROC for detecting errors; 95% CIs from 1,000 speaker-cluster bootstrap resamples. "
             "Decision rules fixed in advance (see failure_detection.py). KEDAS is reported separately.", "",
             "## Confidence collapse: AUROC on the same recordings, Pooled vs LODO", "",
             "| Scope | Score | n | AUROC Pooled | AUROC LODO | Drop [95% CI] |", "|---|---|---|---|---|---|"]
    lines += [f"| {r.scope} | {r.score} | {r.n:,} | {f(r.auroc_pooled)} | {f(r.auroc_lodo)} | "
              f"{r.drop:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}] |" for r in co.itertuples()]
    for view in ["Pooled", "LODO"]:
        z = de[(de.view == view) & (de.scope == "main")]
        lines += ["", f"## Decisions ({view}, main scope)", "",
                  "| Comparison | ΔAUROC [95% CI] | CI above 0 |", "|---|---|---|"]
        lines += [f"| {r.comparison} | {ci(r)} | {'yes' if r.ci_above_zero else 'no'} |" for r in z.itertuples()]
        a = au[(au.view == view) & (au.scope == "main")]
        lines += ["", f"## Scores ({view}, main scope; n = {int(a.n.iloc[0]):,}, errors = {int(a.errors.iloc[0]):,})",
                  "", "| Score | AUROC [95% CI] | AURC | Selective error at 50% | at 80% |", "|---|---|---|---|---|"]
        lines += [f"| {r.score} | {f(r.auroc)} [{f(r.auroc_ci_low)}, {f(r.auroc_ci_high)}] | {f(r.aurc)} | "
                  f"{f(r.sel_err_50)} | {f(r.sel_err_80)} |" for r in a.itertuples()]
        lines += ["", f"## Per corpus ({view})", "",
                  "| Corpus | n | AUROC MSP | AUROC leaf | ΔAUROC leaf − MSP [95% CI] | ΔAUROC MSP+leaf − MSP [95% CI] |",
                  "|---|---|---|---|---|---|"]
        for c in CORPORA:
            a = au[(au.view == view) & (au.scope == c)].set_index("score")
            z = de[(de.view == view) & (de.scope == c)].set_index("comparison")
            if a.empty:
                continue
            lines.append(f"| {c}{' (separate)' if c == 'KEDAS' else ''} | {int(a.n.iloc[0]):,} | "
                         f"{f(a.loc['MSP', 'auroc'])} | {f(a.loc['leaf', 'auroc'])} | {ci(z.loc['leaf − MSP'])} | "
                         f"{ci(z.loc['MSP+leaf − MSP'])} |")
    lines += ["", "Scores (all label-free): MSP = maximum softmax probability; margin = softmax top-1 − top-2; "
              "leaf = leaf-affinity margin of the predicted class; MSP+leaf = out-of-fold logistic regression "
              "(GroupKFold over speakers). AUROC 0.5 = no separation of errors from correct predictions."]
    return "\n".join(lines) + "\n"


def figure(au, de, co, rc, out_fig):
    fig = plt.figure(figsize=(17.3, 11.8))
    gs = fig.add_gridspec(2, 2, left=.075, right=.975, top=.95, bottom=.08, hspace=.40, wspace=.36)
    # A: confidence collapse per corpus
    ax = fig.add_subplot(gs[0, 0])
    scopes = ["SAUDI", "YSED", "ERDMA", "main"]
    names = {"main": "All three", "SAUDI": "SAUDI", "YSED": "YSED", "ERDMA": "ERD-MA"}
    for j, sc in enumerate(scopes):
        for off, score, col in [(-.14, "MSP", BEIGE), (.14, "leaf", PURPLE)]:
            r = co[(co.scope == sc) & (co.score == score)]
            if r.empty:
                continue
            r = r.iloc[0]
            ax.annotate("", xy=(j + off, r.auroc_lodo), xytext=(j + off, r.auroc_pooled),
                        arrowprops=dict(arrowstyle="-|>", color=col, lw=2.2, mutation_scale=14))
            ax.scatter(j + off, r.auroc_pooled, s=70, color="white", edgecolor=col, lw=2, zorder=3)
            ax.text(j + off + .05, r.auroc_lodo, f"{r.auroc_lodo:.3f}", fontsize=8.8, fontweight="bold",
                    color=NAVY, va="center")
    ax.axhline(.5, color=GRAY, ls="--", lw=1)
    ax.text(-.45, .503, "no separation", fontsize=8.8, color=GRAY, ha="left", va="bottom")
    cs = co[co.scope.isin(scopes)]
    vals = pd.concat([cs.auroc_pooled, cs.auroc_lodo])
    ax.set_ylim(min(.45, float(vals.min()) - .03), float(vals.max()) + .13)
    ax.set_xticks(range(len(scopes)), [names[s] for s in scopes], fontweight="bold")
    ax.set_xlim(-.5, len(scopes) - .4)
    laby(ax, "AUROC for detecting errors")
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([0], [0], color=BEIGE, lw=2.4, label="MSP (softmax)"),
                       Line2D([0], [0], color=PURPLE, lw=2.4, label="Leaf-affinity margin"),
                       Line2D([0], [0], marker="o", ls="None", markerfacecolor="white", markeredgecolor=GRAY,
                              label="open circle = Pooled; arrow head = LODO")],
              frameon=False, loc="upper right", fontsize=9.0, ncol=1)
    title(ax, "A. Confidence collapse on unseen corpora (same recordings)")
    soften(ax, "y"); soft_spines(ax)
    # B: label-free decisions forest plot
    ax = fig.add_subplot(gs[0, 1])
    z = de[de.comparison.isin(["leaf − MSP", "MSP+leaf − MSP"]) & de.scope.isin(["main"] + MAIN)].copy()
    z["o1"] = z.view.map({"LODO": 0, "Pooled": 1})
    z["o2"] = z.scope.map({"main": 0, "SAUDI": 1, "YSED": 2, "ERDMA": 3})
    z["o3"] = z.comparison.map({"leaf − MSP": 0, "MSP+leaf − MSP": 1})
    z = z.sort_values(["o1", "o2", "o3"]).reset_index(drop=True)
    ys, labels = [], []
    for i, r in enumerate(z.itertuples()):
        y = len(z) - 1 - i
        col = PINK if r.view == "LODO" else BLUE
        ax.plot([r.ci_low, r.ci_high], [y, y], color=NAVY, lw=1.5)
        ax.scatter(r.delta_auroc, y, s=90 if r.scope == "main" else 60, color=col, edgecolor=NAVY, lw=.6, zorder=3,
                   marker="D" if r.scope == "main" else "o")
        ys.append(y); labels.append(f"{r.view} · {names[r.scope]} · {r.comparison.replace(' − MSP', '')}")
    ax.axvline(0, color=GRAY, ls="--", lw=1)
    ax.set_yticks(ys, labels, fontsize=8.6, fontweight="bold")
    labx(ax, "ΔAUROC relative to MSP (95% speaker-bootstrap CI)")
    title(ax, "B. Label-free scores compared with softmax confidence (MSP)")
    soften(ax, "x"); soft_spines(ax)
    # C, D: risk-coverage
    cols = {"MSP": BEIGE, "leaf": PURPLE, "MSP+leaf": NAVY}
    for k, view in enumerate(["Pooled", "LODO"]):
        ax = fig.add_subplot(gs[1, k])
        for n in ["MSP", "leaf", "MSP+leaf"]:
            q = rc[(rc.view == view) & (rc.score == n)]
            a = au[(au.view == view) & (au.scope == "main") & (au.score == n)].iloc[0]
            ax.plot(q.coverage, q.risk, color=cols[n], lw=2.6 if n == "MSP+leaf" else 2.0,
                    label=f"{n}  (AURC {a.aurc:.3f}, AUROC {a.auroc:.3f})")
        base = au[(au.view == view) & (au.scope == "main")].iloc[0]
        ax.axhline(base.errors / base.n, color=GRAY, ls=":", lw=1.2)
        qv = rc[(rc.view == view) & (rc.coverage >= .05)]
        ax.set_xlim(0, 1.0); ax.set_ylim(0, float(qv.risk.max()) * 1.18)
        labx(ax, "Coverage (share of recordings kept, most confident first)")
        laby(ax, "Selective error rate")
        title(ax, f"{'C' if k == 0 else 'D'}. Risk–coverage, {view}"
                  f"{' (target corpus unseen)' if view == 'LODO' else ''}, all three corpora")
        ax.legend(frameon=False, loc="lower right", fontsize=9.4)
        soften(ax); soft_spines(ax)
    fig.text(.075, .02, "Out-of-fold predictions, speaker-level folds; SAUDI, YSED and ERD-MA (KEDAS reported "
             "separately). All scores are label-free. Dotted line: overall error rate.", fontsize=9.7,
             fontweight="bold", color=GRAY)
    save(fig, out_fig, "fig_failure_detection")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".", help="project data root (contains features/ and results/)")
    root = Path(ap.parse_args().root).resolve()
    out = root / OUT_DIR
    out.mkdir(parents=True, exist_ok=True)
    d = load(root)
    au, de, rc, co = run(d)
    au.to_csv(out / "auroc.csv", index=False)
    de.to_csv(out / "auroc_differences.csv", index=False)
    co.to_csv(out / "confidence_collapse.csv", index=False)
    rc.to_csv(out / "risk_coverage.csv", index=False)
    text = report(au, de, co)
    (out / "failure_detection.md").write_text(text)
    print(text)
    figure(au, de, co, rc, root / "results/figures")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
