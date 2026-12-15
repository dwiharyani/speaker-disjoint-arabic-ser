#!/usr/bin/env python3
"""Step 2 - tables from results/fixed_cv (locked models, recording- vs speaker-level 5-fold CV).

Metrics are computed on all out-of-fold predictions of a repeat (every recording once) and averaged over
repeats; 95% CIs resample speakers/groups (1,000 draws) for Macro-F1, accuracy and ECE. All numbers use
three decimals. Outputs in results/fixed_cv/summary/:

  summary_metrics.csv    every evaluation (view x regime x source x target, plus combined rows)
  main_results.md        evaluation protocol of the manuscript: speaker-level folds; KEDAS Within and Pooled
                         speaker- and sentence-disjoint (each emotion uses fixed sentences read by all speakers);
                         LODO and Cross never see the target corpus
  leakage_audit.md       identical locked models, recording-level vs speaker-level folds, plus the KEDAS
                         sentence-disjoint contrast
  seed_variability.md    Pooled and LODO with model seeds 42/43/44 (main protocol)
  size_matched.md        Pooled trained on as many recordings as LODO (3 random draws) vs Pooled and LODO
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import CORPORA, N_FOLDS, SEED, evaluate, fmt_ci, point_metrics

NON_KEDAS = CORPORA[:3]
SIZE = "Pooled_size_matched"


def load_predictions(base):
    frames = []
    for proto in ["recording", "speaker"]:
        for rdir in sorted((base / proto).glob("rep*")):
            files = sorted(rdir.glob("fold*/predictions.csv"))
            if len(files) == N_FOLDS:
                frames += [pd.read_csv(f) for f in files]
            else:
                print(f"WARNING: {proto}/{rdir.name} has {len(files)}/{N_FOLDS} folds - skipped")
    if not frames:
        raise SystemExit("No complete repeat found")
    allp = pd.concat(frames, ignore_index=True)
    if "model_seed" not in allp:
        allp["model_seed"] = SEED
    allp["model_seed"] = allp.model_seed.fillna(SEED).astype(int)
    dup = allp.duplicated(["protocol", "rep", "model_seed", "regime", "source_corpus", "target_corpus",
                           "sample_key"]).sum()
    if dup:
        raise SystemExit(f"{dup} duplicated out-of-fold predictions")
    return allp


def main_protocol(allp, seed=SEED):
    """Speaker-level predictions of one model seed, KEDAS Within/Pooled replaced by the sentence-disjoint ones."""
    if "model_seed" in allp:
        allp = allp[allp.model_seed.fillna(SEED).astype(int) == seed]
    s = allp[allp.protocol == "speaker"].copy()
    keep = s.regime.isin(["Cross", "LODO"]) | (s.regime.isin(["Within", "Pooled"]) & (s.target_corpus != "KEDAS"))
    kedas = s[s.regime.str.match(r"^(Within|Pooled)_KEDAS_sent")].copy()
    kedas["regime"] = kedas.regime.str.replace(r"_KEDAS_sent\dto\d$", "", regex=True)
    return pd.concat([s[keep], kedas], ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    base = Path(ap.parse_args().root).resolve() / "results/fixed_cv"
    out = base / "summary"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    allp = load_predictions(base)
    s42 = allp[(allp.model_seed == SEED) & ~allp.regime.str.startswith(SIZE)]

    rows = []

    def add(d, view, reg, src, tgt):
        rows.append(dict(view=view, regime=reg, source=src, target=tgt, **evaluate(d, rng)))

    for (proto, reg, src, tgt), d in s42.groupby(["protocol", "regime", "source_corpus", "target_corpus"]):
        add(d, proto, reg, src, tgt)
    for proto, d in s42.groupby("protocol"):
        for reg in ["Pooled", "LODO"]:
            add(d[d.regime == reg], proto, reg, "combined", "ALL_4")
    for reg in ["Within_KEDAS", "Pooled_KEDAS"]:
        d = s42[s42.regime.str.startswith(reg + "_sent")]
        if len(d):
            add(d, "speaker", reg + "_sentence_disjoint", "both directions", "KEDAS")
    main_p = main_protocol(allp)
    for (reg, src, tgt), d in main_p.groupby(["regime", "source_corpus", "target_corpus"]):
        add(d, "main", reg, src, tgt)
    for reg in ["Pooled", "LODO"]:
        add(main_p[main_p.regime == reg], "main", reg, "combined", "ALL_4")
        add(main_p[(main_p.regime == reg) & (main_p.target_corpus != "KEDAS")], "main", reg, "combined", "NON_KEDAS")

    # size-matched control: 3 draws x repeats treated as runs to average over
    size = allp[allp.regime.str.startswith(SIZE)].copy()
    if len(size):
        size["rep"] = size.rep * 100 + size.model_seed
        for t in CORPORA:
            add(size[size.target_corpus == t], "main", SIZE, "SIZE_MATCHED", t)
        add(size[size.target_corpus != "KEDAS"], "main", SIZE, "combined", "NON_KEDAS")
    summ = pd.DataFrame(rows)
    summ.to_csv(out / "summary_metrics.csv", index=False)

    def get(view, reg, tgt, src=None):
        s = summ[(summ.view == view) & (summ.regime == reg) & (summ.target == tgt)]
        return s if src is None else s[s.source == src]

    def cell(s, metric="f1"):
        if s.empty:
            return "-"
        r = s.iloc[0]
        col = {"f1": "macro_f1", "accuracy": "accuracy", "ece": "ece"}[metric]
        return fmt_ci(r[col], r[f"{metric}_ci_low"], r[f"{metric}_ci_high"])

    def mean_f1(view, reg, src, tgts):
        return np.mean([get(view, reg, t, src).iloc[0].macro_f1 for t in tgts])

    # ---------------- main results
    lines = ["# Main results - speaker-level 5-fold CV, locked models", "",
             "Macro-F1 [95% speaker-bootstrap CI]; KEDAS Within and Pooled are speaker- and sentence-disjoint.", "",
             "| Target | Recordings | Within | Incoming Cross (mean of 3) | Pooled | LODO |", "|---|---|---|---|---|---|"]
    for t in CORPORA:
        w = get("main", "Within", t)
        lines.append(f"| {t} | {int(w.iloc[0].n)} | {cell(w)} | {get('main', 'Cross', t).macro_f1.mean():.3f} | "
                     f"{cell(get('main', 'Pooled', t, 'ALL_4'))} | {cell(get('main', 'LODO', t, 'OTHER_3'))} |")
    lines += ["", "| Scope | Regime | Macro-F1 | Accuracy | ECE | Equal-corpus mean Macro-F1 |", "|---|---|---|---|---|---|"]
    for scope, tgts, label in [("ALL_4", CORPORA, "All four corpora"), ("NON_KEDAS", NON_KEDAS, "Without KEDAS")]:
        for reg, src in [("Pooled", "ALL_4"), ("LODO", "OTHER_3")]:
            g = get("main", reg, scope, "combined")
            lines.append(f"| {label} | {reg} | {cell(g)} | {cell(g, 'accuracy')} | {cell(g, 'ece')} | "
                         f"{mean_f1('main', reg, src, tgts):.3f} |")
    lines += ["", "Per-target accuracy and ECE with CIs: summary_metrics.csv (view = main)."]
    (out / "main_results.md").write_text("\n".join(lines) + "\n")

    # ---------------- leakage audit
    audit = ["# Leakage audit - identical locked models, recording-level vs speaker-level folds", "",
             "Macro-F1 [95% speaker-bootstrap CI]", ""]
    for reg, src, label in [("Within", None, "Within"), ("Within_1NN", None, "1-nearest-neighbour (no learning)"),
                            ("Pooled", "ALL_4", "Pooled"), ("LODO", "OTHER_3", "LODO")]:
        audit += [f"**{label}**", "", "| Target | Recording-level | Speaker-level | Difference |", "|---|---|---|---|"]
        for t in CORPORA:
            a, b = get("recording", reg, t, src), get("speaker", reg, t, src)
            diff = b.iloc[0].macro_f1 - a.iloc[0].macro_f1 if len(a) and len(b) else np.nan
            audit.append(f"| {t} | {cell(a)} | {cell(b)} | {diff:+.3f} |")
        audit.append("")
    cross = {p: summ[(summ.view == p) & (summ.regime == "Cross")].macro_f1.mean() for p in ["recording", "speaker"]}
    audit.append(f"Cross, mean of 12 directions: recording-level {cross['recording']:.3f}, "
                 f"speaker-level {cross['speaker']:.3f}")
    for p in ["recording", "speaker"]:
        pc, lc = get(p, "Pooled", "ALL_4", "combined"), get(p, "LODO", "ALL_4", "combined")
        audit.append(f"{p}-level: Pooled {cell(pc)} (ECE {cell(pc, 'ece')}), LODO {cell(lc)} (ECE {cell(lc, 'ece')}); "
                     f"equal-corpus mean Pooled {mean_f1(p, 'Pooled', 'ALL_4', CORPORA):.3f} vs LODO "
                     f"{mean_f1(p, 'LODO', 'OTHER_3', CORPORA):.3f}")
    audit += ["", "**KEDAS, speaker-disjoint vs speaker- and sentence-disjoint**", "",
              "| Regime | Speaker-disjoint | Speaker- and sentence-disjoint |", "|---|---|---|",
              f"| Within | {cell(get('speaker', 'Within', 'KEDAS'))} | "
              f"{cell(get('speaker', 'Within_KEDAS_sentence_disjoint', 'KEDAS'))} |",
              f"| Pooled | {cell(get('speaker', 'Pooled', 'KEDAS', 'ALL_4'))} | "
              f"{cell(get('speaker', 'Pooled_KEDAS_sentence_disjoint', 'KEDAS'))} |",
              f"| LODO (target never seen) | {cell(get('speaker', 'LODO', 'KEDAS', 'OTHER_3'))} | - |"]
    (out / "leakage_audit.md").write_text("\n".join(audit) + "\n")

    # ---------------- model-seed variability (main protocol, Pooled and LODO)
    seeds = sorted(allp[allp.protocol == "speaker"].model_seed.unique())
    seed_lines = ["# Model-seed variability - main protocol, Pooled and LODO", ""]
    if len(seeds) > 1:
        per_seed = {sd: main_protocol(allp, sd) for sd in seeds}
        seed_lines += [f"Macro-F1 averaged over fold repeats, per CatBoost seed ({', '.join(map(str, seeds))}); "
                       "SD across seeds; SD across all seed x repeat runs.", "",
                       "| Regime | Target | " + " | ".join(f"Seed {sd}" for sd in seeds) +
                       " | Mean | SD seeds | SD all runs |", "|---|---|" + "---|" * (len(seeds) + 3)]
        for reg in ["Pooled", "LODO"]:
            for t in CORPORA + ["NON_KEDAS"]:
                vals, runs = [], []
                for sd in seeds:
                    d = per_seed[sd]
                    d = d[(d.regime == reg) & ((d.target_corpus != "KEDAS") if t == "NON_KEDAS" else (d.target_corpus == t))]
                    r = [point_metrics(x)["macro_f1"] for _, x in d.groupby("rep")]
                    runs += r
                    vals.append(np.mean(r))
                label = "without KEDAS (combined)" if t == "NON_KEDAS" else t
                seed_lines.append(f"| {reg} | {label} | " + " | ".join(f"{v:.3f}" for v in vals) +
                                  f" | {np.mean(vals):.3f} | {np.std(vals, ddof=1):.3f} | {np.std(runs, ddof=1):.3f} |")
    else:
        seed_lines.append("Only one model seed found.")
    (out / "seed_variability.md").write_text("\n".join(seed_lines) + "\n")

    # ---------------- size-matched control
    size_lines = ["# Size-matched control - Pooled trained on as many recordings as LODO", ""]
    if len(size):
        n = size.groupby("target_corpus")[["train_n", "lodo_train_n", "pooled_train_n"]].median()
        size_lines += ["Pooled (size-matched): random subset of the Pooled training data with exactly the LODO training "
                       "size of that target, 3 draws (seeds 42/43/44) x fold repeats; KEDAS sentence-disjoint. "
                       "Macro-F1 [95% speaker-bootstrap CI]; training sizes are medians over folds.", "",
                       "| Target | Pooled (full) | Pooled (size-matched) | LODO | Training n: Pooled / size-matched / LODO |",
                       "|---|---|---|---|---|"]
        for t in CORPORA:
            size_lines.append(f"| {t} | {cell(get('main', 'Pooled', t, 'ALL_4'))} | "
                              f"{cell(get('main', SIZE, t, 'SIZE_MATCHED'))} | {cell(get('main', 'LODO', t, 'OTHER_3'))} | "
                              f"{int(n.loc[t, 'pooled_train_n'])} / {int(n.loc[t, 'train_n'])} / "
                              f"{int(n.loc[t, 'lodo_train_n'])} |")
        size_lines += ["", f"Without KEDAS (combined): Pooled {cell(get('main', 'Pooled', 'NON_KEDAS', 'combined'))}, "
                       f"size-matched {cell(get('main', SIZE, 'NON_KEDAS', 'combined'))}, "
                       f"LODO {cell(get('main', 'LODO', 'NON_KEDAS', 'combined'))}"]
    else:
        size_lines.append("No size-matched predictions found.")
    (out / "size_matched.md").write_text("\n".join(size_lines) + "\n")

    print("\n\n".join("\n".join(x) for x in [lines, audit, seed_lines, size_lines]))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
