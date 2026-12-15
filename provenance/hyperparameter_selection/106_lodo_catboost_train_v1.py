from pathlib import Path
import argparse
import hashlib
import json
import os

import numpy as np
import pandas as pd

from catboost import CatBoostClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
)

ROOT = Path("/workspace")

AUDIT_FILE = (
    ROOT
    / "metadata/final_v1/pooled_catboost_v1/"
      "pooled_all_rows_with_audio_sha256.csv"
)

STAGE103_FILE = (
    ROOT
    / "metadata/final_v1/pooled_catboost_v1/"
      "STAGE103_COMPLETE.json"
)

STAGE104_LOCK = (
    ROOT
    / "results/pooled_catboost_v1/final/"
      "STAGE104_COMPLETE.json"
)

GRID_FILE = (
    ROOT
    / "results/external_saudi/within_corpus_v1/"
      "catboost/tuning/saudi_catboost_grid_summary_v1.csv"
)

OUT_ROOT = (
    ROOT
    / "results/lodo_catboost_v1"
)

FEATURE_FILES = {
    "SAUDI": (
        ROOT
        / "features/external_v1/"
          "saudi_egemaps88_v1.csv"
    ),
    "YSED": (
        ROOT
        / "features/final_v1/"
          "ysed_egemaps88_v1.csv"
    ),
    "ERDMA": (
        ROOT
        / "features/final_v1/"
          "erdma_egemaps88_v1.csv"
    ),
    "KEDAS": (
        ROOT
        / "features/final_v1/"
          "kedas_egemaps88_v1.csv"
    ),
}

DEV_N = {
    "SAUDI": 146,
    "YSED": 1009,
    "ERDMA": 1105,
    "KEDAS": 3400,
}

CORPORA = [
    "SAUDI",
    "YSED",
    "ERDMA",
    "KEDAS",
]

ARRAY_TARGETS = {
    0: "SAUDI",
    1: "YSED",
    2: "ERDMA",
    3: "KEDAS",
}

LABEL_MAP = {
    "Angry": 0,
    "Happy": 1,
    "Neutral": 2,
    "Sad": 3,
}

MAX_ITERATIONS = 2000
EARLY_STOPPING = 100
SEED = 42
THREADS = 8


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(block)
    return h.hexdigest()


def norm_emotion(x):
    x = str(x).strip().lower()

    mapping = {
        "angry": "Angry",
        "happy": "Happy",
        "neutral": "Neutral",
        "sad": "Sad",
    }

    if x not in mapping:
        raise RuntimeError(
            f"Unexpected emotion: {x!r}"
        )

    return mapping[x]


def feature_id_column(df):
    for c in [
        "sample_id",
        "original_id",
    ]:
        if c in df.columns:
            return c

    raise RuntimeError(
        "No sample_id/original_id "
        "in feature CSV.\n"
        f"Columns={df.columns.tolist()}"
    )


def resolve_target():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--target",
        choices=CORPORA,
        default=None,
    )

    args = parser.parse_args()

    if args.target:
        return args.target

    array_id = os.environ.get(
        "SLURM_ARRAY_TASK_ID"
    )

    if array_id is None:
        raise RuntimeError(
            "Provide --target or run as "
            "Slurm array 0-3."
        )

    idx = int(array_id)

    if idx not in ARRAY_TARGETS:
        raise RuntimeError(
            f"Invalid array index: {idx}"
        )

    return ARRAY_TARGETS[idx]


TARGET = resolve_target()

SOURCES = [
    c for c in CORPORA
    if c != TARGET
]

OUT = (
    OUT_ROOT
    / f"leave_out_{TARGET.lower()}"
)

TUNE_OUT = OUT / "tuning"
FINAL_OUT = OUT / "final"

TUNE_OUT.mkdir(
    parents=True,
    exist_ok=True,
)

FINAL_OUT.mkdir(
    parents=True,
    exist_ok=True,
)

print("=" * 110)
print(
    "STAGE 106 — CATBOOST LODO "
    "DEVELOPMENT-ONLY MODEL SELECTION"
)
print("=" * 110)

print("HELD-OUT TARGET :", TARGET)
print("SOURCE CORPORA   :", SOURCES)

# ============================================================
# 1. Preconditions
# ============================================================

for p in [
    AUDIT_FILE,
    STAGE103_FILE,
    STAGE104_LOCK,
    GRID_FILE,
]:
    if not p.exists():
        raise FileNotFoundError(p)

with open(STAGE103_FILE) as f:
    stage103 = json.load(f)

if (
    stage103.get(
        "global_dev_test_hash_overlap"
    )
    != 0
):
    raise RuntimeError(
        "Stage103 global leakage gate "
        "did not pass."
    )

with open(STAGE104_LOCK) as f:
    pooled_lock = json.load(f)

feature_order = list(
    pooled_lock["feature_schema"]
)

if len(feature_order) != 88:
    raise RuntimeError(
        f"Expected 88 eGeMAPS features, "
        f"got {len(feature_order)}"
    )

if len(set(feature_order)) != 88:
    raise RuntimeError(
        "Duplicate feature names in "
        "locked feature schema."
    )

print(
    "Locked feature schema:",
    len(feature_order),
    "features",
)

# ============================================================
# 2. Load Stage103 metadata
#    CRITICAL: ONLY source-corpus DEV is selected
# ============================================================

audit = pd.read_csv(
    AUDIT_FILE
)

source_dev = audit[
    audit["corpus"].isin(SOURCES)
    &
    audit["outer_role"]
    .astype(str)
    .str.lower()
    .eq("dev")
].copy()

expected_train_n = sum(
    DEV_N[c]
    for c in SOURCES
)

if len(source_dev) != expected_train_n:
    raise RuntimeError(
        f"Expected source DEV N="
        f"{expected_train_n}, got "
        f"{len(source_dev)}"
    )

if (
    source_dev["corpus"] == TARGET
).any():
    raise RuntimeError(
        "HELD-OUT TARGET FOUND "
        "IN TRAINING DATA."
    )

print("\nTraining corpus counts:")

print(
    source_dev[
        "corpus"
    ]
    .value_counts()
    .sort_index()
)

print(
    "\nTraining DEV N:",
    len(source_dev),
)

print(
    "Held-out target rows "
    "used for tuning/training: 0"
)

# ============================================================
# 3. Build source DEV feature table
# ============================================================

parts = []

for corpus in SOURCES:

    meta = source_dev[
        source_dev["corpus"] == corpus
    ].copy()

    expected = DEV_N[corpus]

    if len(meta) != expected:
        raise RuntimeError(
            f"{corpus}: expected DEV "
            f"{expected}, got {len(meta)}"
        )

    feat = pd.read_csv(
        FEATURE_FILES[corpus]
    )

    id_col = feature_id_column(
        feat
    )

    missing_features = [
        c for c in feature_order
        if c not in feat.columns
    ]

    if missing_features:
        raise RuntimeError(
            f"{corpus}: missing "
            f"{len(missing_features)} "
            f"eGeMAPS features:\n"
            + "\n".join(
                missing_features[:30]
            )
        )

    feat[id_col] = (
        feat[id_col]
        .astype(str)
    )

    if (
        feat[id_col]
        .duplicated()
        .any()
    ):
        raise RuntimeError(
            f"{corpus}: duplicate "
            f"{id_col} in feature file."
        )

    feat_small = feat[
        [id_col] + feature_order
    ].copy()

    meta[
        "sample_id_original"
    ] = (
        meta[
            "sample_id_original"
        ]
        .astype(str)
    )

    merged = meta.merge(
        feat_small,
        left_on="sample_id_original",
        right_on=id_col,
        how="left",
        validate="1:1",
    )

    if len(merged) != expected:
        raise RuntimeError(
            f"{corpus}: merge changed N."
        )

    missing_rows = (
        merged[feature_order]
        .isnull()
        .all(axis=1)
        .sum()
    )

    if missing_rows:
        raise RuntimeError(
            f"{corpus}: {missing_rows} "
            f"DEV rows missing features."
        )

    merged["emotion"] = (
        merged["emotion"]
        .map(norm_emotion)
    )

    merged["label_id"] = (
        merged["emotion"]
        .map(LABEL_MAP)
        .astype(int)
    )

    merged["corpus"] = corpus

    parts.append(
        merged[
            [
                "corpus",
                "sample_id_original",
                "emotion",
                "label_id",
                "cv_fold",
                "audio_sha256",
            ]
            + feature_order
        ].copy()
    )

train_df = pd.concat(
    parts,
    ignore_index=True,
)

if len(train_df) != expected_train_n:
    raise RuntimeError(
        "Final source DEV N mismatch."
    )

train_df["cv_fold"] = (
    pd.to_numeric(
        train_df["cv_fold"],
        errors="raise",
    )
    .astype(int)
)

fold_values = sorted(
    train_df[
        "cv_fold"
    ].unique().tolist()
)

if fold_values != [0, 1, 2, 3, 4]:
    raise RuntimeError(
        f"Expected folds 0-4, "
        f"got {fold_values}"
    )

# ============================================================
# 4. Duplicate-hash fold audit
# ============================================================

bad_hashes = []

for sha, g in train_df.groupby(
    "audio_sha256"
):

    if len(g) > 1:
        folds = set(
            g["cv_fold"].tolist()
        )

        if len(folds) > 1:
            bad_hashes.append(sha)

if bad_hashes:
    raise RuntimeError(
        f"{len(bad_hashes)} duplicate "
        f"audio groups cross CV folds."
    )

print(
    "\nSource-DEV duplicate groups "
    "crossing folds: 0"
)

print("\nCorpus x fold:")

print(
    pd.crosstab(
        train_df["corpus"],
        train_df["cv_fold"],
    )
)

# Save training manifest only
train_df[
    [
        "corpus",
        "sample_id_original",
        "emotion",
        "label_id",
        "cv_fold",
        "audio_sha256",
    ]
].to_csv(
    TUNE_OUT
    / "lodo_source_dev_manifest.csv",
    index=False,
)

# ============================================================
# 5. Frozen 24-config CatBoost grid
# ============================================================

grid_raw = pd.read_csv(
    GRID_FILE
)

required_grid = [
    "config_id",
    "depth",
    "learning_rate",
    "l2_leaf_reg",
    "random_strength",
]

missing_grid = [
    c for c in required_grid
    if c not in grid_raw.columns
]

if missing_grid:
    raise RuntimeError(
        f"Grid missing columns: "
        f"{missing_grid}"
    )

grid = (
    grid_raw[
        required_grid
    ]
    .drop_duplicates()
    .sort_values(
        "config_id"
    )
    .reset_index(
        drop=True
    )
)

if len(grid) != 24:
    raise RuntimeError(
        f"Expected 24 frozen configs, "
        f"got {len(grid)}"
    )

grid.to_csv(
    TUNE_OUT
    / "frozen_24_config_grid.csv",
    index=False,
)

# ============================================================
# 6. Five-fold source-only CV
# ============================================================

X = train_df[
    feature_order
].to_numpy(
    dtype=np.float32
)

y = train_df[
    "label_id"
].to_numpy(
    dtype=int
)

folds = train_df[
    "cv_fold"
].to_numpy(
    dtype=int
)

corpus_arr = train_df[
    "corpus"
].astype(str).to_numpy()

grid_rows = []
fold_rows = []
oof_cache = {}

for gi, row in grid.iterrows():

    config_id = str(
        row["config_id"]
    )

    params = {
        "depth":
            int(row["depth"]),

        "learning_rate":
            float(
                row[
                    "learning_rate"
                ]
            ),

        "l2_leaf_reg":
            float(
                row[
                    "l2_leaf_reg"
                ]
            ),

        "random_strength":
            float(
                row[
                    "random_strength"
                ]
            ),
    }

    print(
        "\n" + "=" * 110
    )

    print(
        f"{TARGET} HELD OUT | "
        f"CONFIG {config_id} "
        f"({gi+1}/{len(grid)})"
    )

    print(params)

    oof_pred = np.full(
        len(train_df),
        -1,
        dtype=int,
    )

    best_trees = []

    for fold in range(5):

        tr = folds != fold
        va = folds == fold

        model = CatBoostClassifier(
            loss_function="MultiClass",
            eval_metric="MultiClass",
            iterations=MAX_ITERATIONS,
            random_seed=SEED,
            allow_writing_files=False,
            verbose=False,
            thread_count=THREADS,
            **params,
        )

        model.fit(
            X[tr],
            y[tr],
            eval_set=(
                X[va],
                y[va],
            ),
            use_best_model=True,
            early_stopping_rounds=(
                EARLY_STOPPING
            ),
            verbose=False,
        )

        pred = (
            model.predict(
                X[va]
            )
            .reshape(-1)
            .astype(int)
        )

        oof_pred[va] = pred

        best_iter = (
            model.get_best_iteration()
        )

        if (
            best_iter is None
            or best_iter < 0
        ):
            ntrees = int(
                model.tree_count_
            )
        else:
            ntrees = int(
                best_iter + 1
            )

        best_trees.append(
            ntrees
        )

        acc = accuracy_score(
            y[va],
            pred,
        )

        mf1 = f1_score(
            y[va],
            pred,
            average="macro",
        )

        uar = (
            balanced_accuracy_score(
                y[va],
                pred,
            )
        )

        fold_rows.append({
            "held_out_target":
                TARGET,

            "config_id":
                config_id,

            "fold":
                fold,

            "train_n":
                int(tr.sum()),

            "valid_n":
                int(va.sum()),

            "accuracy":
                float(acc),

            "macro_f1":
                float(mf1),

            "uar":
                float(uar),

            "best_trees":
                ntrees,

            **params,
        })

        print(
            f"Fold {fold} | "
            f"train={tr.sum()} | "
            f"valid={va.sum()} | "
            f"Acc={acc:.4f} | "
            f"MF1={mf1:.4f} | "
            f"UAR={uar:.4f} | "
            f"trees={ntrees}"
        )

    if (
        oof_pred < 0
    ).any():
        raise RuntimeError(
            f"{config_id}: "
            f"incomplete OOF."
        )

    pooled_acc = accuracy_score(
        y,
        oof_pred,
    )

    pooled_mf1 = f1_score(
        y,
        oof_pred,
        average="macro",
    )

    pooled_uar = (
        balanced_accuracy_score(
            y,
            oof_pred,
        )
    )

    source_acc = {}
    source_mf1 = {}
    source_uar = {}

    for corpus in SOURCES:

        m = (
            corpus_arr == corpus
        )

        source_acc[corpus] = (
            accuracy_score(
                y[m],
                oof_pred[m],
            )
        )

        source_mf1[corpus] = (
            f1_score(
                y[m],
                oof_pred[m],
                average="macro",
            )
        )

        source_uar[corpus] = (
            balanced_accuracy_score(
                y[m],
                oof_pred[m],
            )
        )

    equal_source_mf1 = float(
        np.mean(
            list(
                source_mf1.values()
            )
        )
    )

    equal_source_uar = float(
        np.mean(
            list(
                source_uar.values()
            )
        )
    )

    source_mf1_sd = float(
        np.std(
            list(
                source_mf1.values()
            ),
            ddof=0,
        )
    )

    final_tree_budget = int(
        np.median(
            np.asarray(
                best_trees,
                dtype=int,
            )
        )
    )

    result = {
        "held_out_target":
            TARGET,

        "config_id":
            config_id,

        **params,

        "equal_source_mean_macro_f1":
            equal_source_mf1,

        "equal_source_mean_uar":
            equal_source_uar,

        "source_macro_f1_sd":
            source_mf1_sd,

        "pooled_source_oof_accuracy":
            float(
                pooled_acc
            ),

        "pooled_source_oof_macro_f1":
            float(
                pooled_mf1
            ),

        "pooled_source_oof_uar":
            float(
                pooled_uar
            ),

        "final_tree_budget":
            final_tree_budget,
    }

    for corpus in SOURCES:

        key = corpus.lower()

        result[
            f"{key}_oof_accuracy"
        ] = float(
            source_acc[corpus]
        )

        result[
            f"{key}_oof_macro_f1"
        ] = float(
            source_mf1[corpus]
        )

        result[
            f"{key}_oof_uar"
        ] = float(
            source_uar[corpus]
        )

    grid_rows.append(
        result
    )

    oof_cache[
        config_id
    ] = oof_pred.copy()

    print(
        "Equal-source Macro-F1:",
        f"{equal_source_mf1:.6f}",
    )

    print(
        "Equal-source UAR     :",
        f"{equal_source_uar:.6f}",
    )

    print(
        "Pooled-source MF1    :",
        f"{pooled_mf1:.6f}",
    )

    print(
        "Median tree budget   :",
        final_tree_budget,
    )

# ============================================================
# 7. Rank — source DEV only
# ============================================================

results = pd.DataFrame(
    grid_rows
)

results = results.sort_values(
    by=[
        "equal_source_mean_macro_f1",
        "equal_source_mean_uar",
        "pooled_source_oof_macro_f1",
        "source_macro_f1_sd",
        "depth",
        "learning_rate",
        "config_id",
    ],
    ascending=[
        False,
        False,
        False,
        True,
        True,
        True,
        True,
    ],
).reset_index(
    drop=True
)

results["rank"] = (
    np.arange(
        len(results)
    )
    + 1
)

results.to_csv(
    TUNE_OUT
    / "lodo_grid_ranked.csv",
    index=False,
)

pd.DataFrame(
    fold_rows
).to_csv(
    TUNE_OUT
    / "lodo_cv_fold_results.csv",
    index=False,
)

best = results.iloc[0]

selected_id = str(
    best["config_id"]
)

selected_params = {
    "depth":
        int(best["depth"]),

    "learning_rate":
        float(
            best[
                "learning_rate"
            ]
        ),

    "l2_leaf_reg":
        float(
            best[
                "l2_leaf_reg"
            ]
        ),

    "random_strength":
        float(
            best[
                "random_strength"
            ]
        ),
}

final_tree_budget = int(
    best[
        "final_tree_budget"
    ]
)

print(
    "\n" + "=" * 110
)

print(
    "SELECTED LODO CONFIG"
)

print(
    "=" * 110
)

print(
    best.to_string()
)

# ============================================================
# 8. Save selected source OOF
# ============================================================

selected_oof = (
    oof_cache[selected_id]
)

id2label = {
    v: k
    for k, v in LABEL_MAP.items()
}

oof_df = train_df[
    [
        "corpus",
        "sample_id_original",
        "emotion",
        "label_id",
        "cv_fold",
        "audio_sha256",
    ]
].copy()

oof_df[
    "predicted_label_id"
] = selected_oof

oof_df[
    "predicted_emotion"
] = [
    id2label[int(x)]
    for x in selected_oof
]

oof_df.to_csv(
    TUNE_OUT
    / "selected_oof_predictions.csv",
    index=False,
)

# ============================================================
# 9. Final fit on ALL THREE SOURCE DEV corpora
#    TARGET CORPUS STILL NOT USED
# ============================================================

print(
    "\n" + "=" * 110
)

print(
    "FINAL LODO FIT — "
    "SOURCE DEV ONLY"
)

print(
    "=" * 110
)

print(
    "Held-out target:",
    TARGET,
)

print(
    "Sources:",
    SOURCES,
)

print(
    "Training N:",
    len(train_df),
)

print(
    "Target DEV rows used: 0"
)

print(
    "Target TEST rows used: 0"
)

print(
    "Selected config:",
    selected_id,
)

print(
    "Tree budget:",
    final_tree_budget,
)

final_model = CatBoostClassifier(
    loss_function="MultiClass",
    iterations=final_tree_budget,
    random_seed=SEED,
    allow_writing_files=False,
    verbose=False,
    thread_count=THREADS,
    **selected_params,
)

final_model.fit(
    X,
    y,
    verbose=False,
)

model_path = (
    FINAL_OUT
    / "lodo_catboost_final_model.cbm"
)

final_model.save_model(
    str(model_path)
)

model_sha = sha256_file(
    model_path
)

# training metrics = sanity only
train_pred = (
    final_model.predict(X)
    .reshape(-1)
    .astype(int)
)

train_sanity = {
    "accuracy": float(
        accuracy_score(
            y,
            train_pred,
        )
    ),

    "macro_f1": float(
        f1_score(
            y,
            train_pred,
            average="macro",
        )
    ),

    "uar": float(
        balanced_accuracy_score(
            y,
            train_pred,
        )
    ),
}

lock = {
    "stage": 106,
    "status": "PASS",

    "experiment":
        "strict_lodo_catboost",

    "held_out_target":
        TARGET,

    "source_corpora":
        SOURCES,

    "source_dev_n":
        int(
            len(train_df)
        ),

    "target_dev_rows_used":
        0,

    "target_test_rows_used":
        0,

    "selection_metric":
        (
            "equal-source mean of "
            "per-source OOF Macro-F1"
        ),

    "selected_config_id":
        selected_id,

    "selected_parameters":
        selected_params,

    "selected_equal_source_mean_macro_f1":
        float(
            best[
                "equal_source_mean_macro_f1"
            ]
        ),

    "selected_equal_source_mean_uar":
        float(
            best[
                "equal_source_mean_uar"
            ]
        ),

    "selected_pooled_source_oof_accuracy":
        float(
            best[
                "pooled_source_oof_accuracy"
            ]
        ),

    "selected_pooled_source_oof_macro_f1":
        float(
            best[
                "pooled_source_oof_macro_f1"
            ]
        ),

    "selected_pooled_source_oof_uar":
        float(
            best[
                "pooled_source_oof_uar"
            ]
        ),

    "final_tree_budget_rule":
        (
            "median best tree count "
            "over selected config's "
            "five source-DEV folds"
        ),

    "final_tree_budget":
        final_tree_budget,

    "max_cv_iterations":
        MAX_ITERATIONS,

    "early_stopping_rounds":
        EARLY_STOPPING,

    "random_seed":
        SEED,

    "feature_count":
        88,

    "feature_schema":
        feature_order,

    "stage103_global_dev_test_hash_overlap":
        0,

    "source_dev_duplicate_groups_crossing_folds":
        0,

    "final_model_path":
        str(model_path),

    "final_model_sha256":
        model_sha,

    "development_train_metrics_sanity_only":
        train_sanity,

    "heldout_target_evaluated_in_stage106":
        False,
}

with open(
    FINAL_OUT
    / "STAGE106_COMPLETE.json",
    "w",
) as f:
    json.dump(
        lock,
        f,
        indent=2,
    )

with open(
    TUNE_OUT
    / "selected_lodo_config.json",
    "w",
) as f:
    json.dump(
        lock,
        f,
        indent=2,
    )

print(
    "\n" + "=" * 110
)

print(
    "STAGE 106 COMPLETE — PASS"
)

print(
    "=" * 110
)

print(
    "HELD-OUT TARGET:",
    TARGET
)

print(
    "SELECTED CONFIG:",
    selected_id
)

print(
    "EQUAL-SOURCE OOF MF1:",
    f"{lock['selected_equal_source_mean_macro_f1']:.6f}",
)

print(
    "POOLED-SOURCE OOF MF1:",
    f"{lock['selected_pooled_source_oof_macro_f1']:.6f}",
)

print(
    "TREE BUDGET:",
    final_tree_budget
)

print(
    "MODEL SHA256:",
    model_sha
)

print(
    "TARGET DEV USED: 0"
)

print(
    "TARGET TEST USED: 0"
)

print(
    "LODO MODEL LOCKED."
)
