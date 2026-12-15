#!/usr/bin/env python3
"""Step 4 (robustness) - compare nested re-tuning with the locked models under speaker-level folds.

Reads results/nested_cv (complete repeats only) and, if present, results/fixed_cv/summary/summary_metrics.csv.
Outputs in results/nested_cv/summary/: summary_metrics.csv, nested_vs_locked.md
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import N_FOLDS, SEED, evaluate
from nested_cv import TASKS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    root = Path(ap.parse_args().root).resolve()
    base = root / "results/nested_cv"
    out = base / "summary"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    frames = []
    for rdir in sorted(base.glob("rep*")):
        files = sorted(rdir.glob("fold*/*/predictions.csv"))
        if len(files) == N_FOLDS * len(TASKS):
            frames += [pd.read_csv(f) for f in files]
        else:
            print(f"WARNING: {rdir.name} has {len(files)}/{N_FOLDS * len(TASKS)} tasks - skipped")
    if not frames:
        raise SystemExit("No complete repeat found")
    allp = pd.concat(frames, ignore_index=True)
    if allp.duplicated(["rep", "regime", "source_corpus", "target_corpus", "sample_key"]).any():
        raise SystemExit("duplicated out-of-fold predictions")

    rows = [dict(regime=r, source=s, target=t, **evaluate(d, rng))
            for (r, s, t), d in allp.groupby(["regime", "source_corpus", "target_corpus"])]
    for reg in ["Pooled", "LODO"]:
        rows.append(dict(regime=reg, source="combined", target="ALL_4", **evaluate(allp[allp.regime == reg], rng)))
    sent = allp[allp.regime.str.startswith("Within_KEDAS_sent")]
    rows.append(dict(regime="Within_KEDAS_sentence_disjoint", source="both directions", target="KEDAS",
                     **evaluate(sent, rng)))
    summ = pd.DataFrame(rows)
    summ.to_csv(out / "summary_metrics.csv", index=False)

    lines = ["# Nested re-tuning vs locked models (speaker-level folds)", "",
             f"Nested repeats: {sorted(allp.rep.unique())}. Macro-F1.", ""]
    locked_path = root / "results/fixed_cv/summary/summary_metrics.csv"
    if locked_path.exists():
        locked = pd.read_csv(locked_path)
        locked = locked[locked.view == "speaker"]
        merged = summ.merge(locked[["regime", "source", "target", "macro_f1"]], on=["regime", "source", "target"],
                            suffixes=("_nested", "_locked"))
        merged["difference"] = merged.macro_f1_nested - merged.macro_f1_locked
        lines += ["| Regime | Source | Target | Nested | Locked | Difference |", "|---|---|---|---|---|---|"]
        for _, r in merged.sort_values(["regime", "source", "target"]).iterrows():
            lines.append(f"| {r.regime} | {r.source} | {r.target} | {r.macro_f1_nested:.3f} | "
                         f"{r.macro_f1_locked:.3f} | {r.difference:+.3f} |")
        lines += ["", f"Largest absolute difference: {merged.difference.abs().max():.3f}; "
                  f"median {merged.difference.abs().median():.3f}."]
    else:
        lines.append("results/fixed_cv/summary/summary_metrics.csv not found - run summarize_fixed_cv.py first.")
    (out / "nested_vs_locked.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
