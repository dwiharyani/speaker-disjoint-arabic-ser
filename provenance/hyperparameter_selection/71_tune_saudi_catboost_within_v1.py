from pathlib import Path
import hashlib
import itertools
import json
import statistics

import numpy as np
import pandas as pd

from catboost import CatBoostClassifier

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    recall_score,
)


# ============================================================
# PATHS / FROZEN CONSTANTS
# ============================================================

ROOT = Path("/workspace")

FEATURE_FILE = (
    ROOT
    / "features/external_v1/saudi_egemaps88_v1.csv"
)

FEATURE_SCHEMA = (
    ROOT
    / "features/final_v1/egemaps88_feature_names_v1.txt"
)

OUT_DIR = (
    ROOT
    / "results/external_saudi/within_corpus_v1/"
      "catboost/tuning"
)

OUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

EXPECTED_FEATURE_SHA = (
    "45c5b95d1d5e43ae7159598282351896"
    "b11039d40cf3e7b303f8878706fa5bf6"
)

EXPECTED_TOTAL = 172
EXPECTED_DEV = 146
EXPECTED_TEST = 26
EXPECTED_FEATURES = 88

SEED = 42
MAX_ITERATIONS = 2000
EARLY_STOPPING = 100


# ============================================================
# HELPERS
# ============================================================

def sha256_file(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        while True:
            block = f.read(1024 * 1024)

            if not block:
                break

            h.update(block)

    return h.hexdigest()


def evaluate(y_true, y_pred):
    return {
        "accuracy": float(
            accuracy_score(
                y_true,
                y_pred,
            )
        ),

        "macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0,
            )
        ),

        "weighted_f1": float(
            f1_score(
                y_true,
                y_pred,
                average="weighted",
                zero_division=0,
            )
        ),

        "uar": float(
            recall_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0,
            )
        ),
    }


# ============================================================
# VERIFY FROZEN INPUT
# ============================================================

if not FEATURE_FILE.exists():
    raise RuntimeError(
        f"Missing Saudi feature file: {FEATURE_FILE}"
    )

actual_feature_sha = sha256_file(
    FEATURE_FILE
)

if actual_feature_sha != EXPECTED_FEATURE_SHA:
    raise RuntimeError(
        "Saudi eGeMAPS feature SHA mismatch.\n"
        f"Expected: {EXPECTED_FEATURE_SHA}\n"
        f"Actual  : {actual_feature_sha}"
    )


if not FEATURE_SCHEMA.exists():
    raise RuntimeError(
        f"Missing frozen schema: {FEATURE_SCHEMA}"
    )


feature_names = [
    x.strip()
    for x in FEATURE_SCHEMA.read_text().splitlines()
    if x.strip()
]

if len(feature_names) != EXPECTED_FEATURES:
    raise RuntimeError(
        f"Expected 88 feature names; found {len(feature_names)}"
    )


df = pd.read_csv(
    FEATURE_FILE
)

if len(df) != EXPECTED_TOTAL:
    raise RuntimeError(
        f"Expected {EXPECTED_TOTAL} total rows; found {len(df)}"
    )


# ============================================================
# DEVELOPMENT ONLY
# ============================================================

dev = (
    df[
        df["outer_split"]
        == "development"
    ]
    .copy()
    .reset_index(drop=True)
)

locked_test = (
    df[
        df["outer_split"]
        == "test"
    ]
    .copy()
)


if len(dev) != EXPECTED_DEV:
    raise RuntimeError(
        f"Expected {EXPECTED_DEV} development rows; "
        f"found {len(dev)}"
    )

if len(locked_test) != EXPECTED_TEST:
    raise RuntimeError(
        f"Expected {EXPECTED_TEST} locked-test rows; "
        f"found {len(locked_test)}"
    )


if dev["acoustic_cv_fold"].isna().any():
    raise RuntimeError(
        "Development contains missing acoustic_cv_fold"
    )


dev["acoustic_cv_fold"] = (
    dev["acoustic_cv_fold"]
    .astype(int)
)


fold_values = sorted(
    dev["acoustic_cv_fold"]
    .unique()
    .tolist()
)

if fold_values != [0, 1, 2, 3, 4]:
    raise RuntimeError(
        f"Unexpected folds: {fold_values}"
    )


X_all = (
    dev[
        feature_names
    ]
    .to_numpy(dtype=np.float64)
)

y_all = (
    dev["label_id"]
    .astype(int)
    .to_numpy()
)


if not np.isfinite(X_all).all():
    raise RuntimeError(
        "NaN/Inf found in development features"
    )


if set(np.unique(y_all)) != {0, 1, 2, 3}:
    raise RuntimeError(
        "Development does not contain all four labels"
    )


# ============================================================
# FROZEN SEARCH SPACE
# ============================================================

depths = [
    4,
    6,
    8,
]

learning_rates = [
    0.03,
    0.05,
]

l2_leaf_regs = [
    3,
    10,
]

random_strengths = [
    0,
    1,
]


configs = []

config_number = 1

for depth, lr, l2, rs in itertools.product(
    depths,
    learning_rates,
    l2_leaf_regs,
    random_strengths,
):

    configs.append(
        {
            "config_id":
                f"C{config_number:02d}",

            "depth":
                depth,

            "learning_rate":
                lr,

            "l2_leaf_reg":
                l2,

            "random_strength":
                rs,
        }
    )

    config_number += 1


if len(configs) != 24:
    raise RuntimeError(
        f"Expected 24 configurations; found {len(configs)}"
    )


# ============================================================
# PRINT PROTOCOL
# ============================================================

print("=" * 100)
print("SAUDI CATBOOST WITHIN-CORPUS TUNING V1")
print("=" * 100)

print(
    "Total analytical rows :",
    len(df)
)

print(
    "Development rows      :",
    len(dev)
)

print(
    "Locked test rows      :",
    len(locked_test),
    "(NOT USED FOR TUNING)"
)

print(
    "Feature count         :",
    len(feature_names)
)

print(
    "Configurations        :",
    len(configs)
)

print(
    "CV folds              :",
    5
)

print(
    "Max iterations        :",
    MAX_ITERATIONS
)

print(
    "Early stopping        :",
    EARLY_STOPPING
)

print(
    "Random seed           :",
    SEED
)

print()

print("Development class counts:")

print(
    dev["emotion"]
    .value_counts()
    .sort_index()
    .to_string()
)

print()

print("Development fold counts:")

print(
    dev["acoustic_cv_fold"]
    .value_counts()
    .sort_index()
    .to_string()
)

print()


# ============================================================
# GRID SEARCH
# ============================================================

fold_rows = []
summary_rows = []


for cfg_index, cfg in enumerate(
    configs,
    start=1,
):

    print()
    print("=" * 100)

    print(
        f"[{cfg_index:02d}/24] "
        f"{cfg['config_id']} | "
        f"depth={cfg['depth']} | "
        f"lr={cfg['learning_rate']} | "
        f"l2={cfg['l2_leaf_reg']} | "
        f"random_strength={cfg['random_strength']}"
    )

    print("=" * 100)


    cfg_macro_f1 = []
    cfg_uar = []
    cfg_accuracy = []
    cfg_weighted_f1 = []
    cfg_best_trees = []


    for fold in range(5):

        train_mask = (
            dev["acoustic_cv_fold"]
            .to_numpy()
            != fold
        )

        val_mask = (
            dev["acoustic_cv_fold"]
            .to_numpy()
            == fold
        )


        X_train = X_all[
            train_mask
        ]

        y_train = y_all[
            train_mask
        ]

        X_val = X_all[
            val_mask
        ]

        y_val = y_all[
            val_mask
        ]


        if set(np.unique(y_train)) != {0, 1, 2, 3}:
            raise RuntimeError(
                f"{cfg['config_id']} fold {fold}: "
                "training missing class"
            )

        if set(np.unique(y_val)) != {0, 1, 2, 3}:
            raise RuntimeError(
                f"{cfg['config_id']} fold {fold}: "
                "validation missing class"
            )


        model = CatBoostClassifier(
            loss_function="MultiClass",
            iterations=MAX_ITERATIONS,
            depth=cfg["depth"],
            learning_rate=cfg["learning_rate"],
            l2_leaf_reg=cfg["l2_leaf_reg"],
            random_strength=cfg["random_strength"],
            random_seed=SEED,
            allow_writing_files=False,
            verbose=False,
            thread_count=8,
        )


        model.fit(
            X_train,
            y_train,
            eval_set=(
                X_val,
                y_val,
            ),
            early_stopping_rounds=EARLY_STOPPING,
            verbose=False,
        )


        y_pred = (
            model.predict(
                X_val
            )
            .reshape(-1)
            .astype(int)
        )


        m = evaluate(
            y_val,
            y_pred,
        )


        best_iteration = int(
            model.get_best_iteration()
        )

        if best_iteration >= 0:
            best_trees = (
                best_iteration
                + 1
            )
        else:
            best_trees = int(
                model.tree_count_
            )


        cfg_macro_f1.append(
            m["macro_f1"]
        )

        cfg_uar.append(
            m["uar"]
        )

        cfg_accuracy.append(
            m["accuracy"]
        )

        cfg_weighted_f1.append(
            m["weighted_f1"]
        )

        cfg_best_trees.append(
            best_trees
        )


        fold_rows.append(
            {
                "config_id":
                    cfg["config_id"],

                "depth":
                    cfg["depth"],

                "learning_rate":
                    cfg["learning_rate"],

                "l2_leaf_reg":
                    cfg["l2_leaf_reg"],

                "random_strength":
                    cfg["random_strength"],

                "fold":
                    fold,

                "n_train":
                    int(train_mask.sum()),

                "n_val":
                    int(val_mask.sum()),

                "accuracy":
                    m["accuracy"],

                "macro_f1":
                    m["macro_f1"],

                "weighted_f1":
                    m["weighted_f1"],

                "uar":
                    m["uar"],

                "best_iteration_zero_based":
                    best_iteration,

                "best_trees":
                    best_trees,
            }
        )


        print(
            f"fold={fold} | "
            f"Ntrain={train_mask.sum()} | "
            f"Nval={val_mask.sum()} | "
            f"Macro-F1={m['macro_f1']:.6f} | "
            f"UAR={m['uar']:.6f} | "
            f"best_trees={best_trees}"
        )


    mean_macro_f1 = float(
        np.mean(
            cfg_macro_f1
        )
    )

    std_macro_f1 = float(
        np.std(
            cfg_macro_f1,
            ddof=1,
        )
    )

    mean_uar = float(
        np.mean(
            cfg_uar
        )
    )

    mean_accuracy = float(
        np.mean(
            cfg_accuracy
        )
    )

    mean_weighted_f1 = float(
        np.mean(
            cfg_weighted_f1
        )
    )

    median_best_trees = int(
        statistics.median(
            cfg_best_trees
        )
    )


    summary_rows.append(
        {
            "config_id":
                cfg["config_id"],

            "depth":
                cfg["depth"],

            "learning_rate":
                cfg["learning_rate"],

            "l2_leaf_reg":
                cfg["l2_leaf_reg"],

            "random_strength":
                cfg["random_strength"],

            "mean_accuracy":
                mean_accuracy,

            "mean_macro_f1":
                mean_macro_f1,

            "std_macro_f1":
                std_macro_f1,

            "mean_weighted_f1":
                mean_weighted_f1,

            "mean_uar":
                mean_uar,

            "median_best_trees":
                median_best_trees,

            "fold_best_trees":
                ",".join(
                    str(x)
                    for x in cfg_best_trees
                ),
        }
    )


    print(
        f"{cfg['config_id']} SUMMARY | "
        f"mean Macro-F1={mean_macro_f1:.6f} | "
        f"SD={std_macro_f1:.6f} | "
        f"mean UAR={mean_uar:.6f} | "
        f"median trees={median_best_trees}"
    )


# ============================================================
# SAVE ALL RESULTS
# ============================================================

fold_df = pd.DataFrame(
    fold_rows
)

summary_df = pd.DataFrame(
    summary_rows
)


fold_csv = (
    OUT_DIR
    / "saudi_catboost_cv_fold_results_v1.csv"
)

summary_csv = (
    OUT_DIR
    / "saudi_catboost_grid_summary_v1.csv"
)


fold_df.to_csv(
    fold_csv,
    index=False,
)

summary_df.to_csv(
    summary_csv,
    index=False,
)


# ============================================================
# SELECTION
#
# PRIMARY:
#   1. highest mean Macro-F1
#
# TIE-BREAK:
#   2. highest mean UAR
#   3. lower Macro-F1 SD
#   4. shallower depth
#   5. lower learning rate
#   6. deterministic config_id
# ============================================================

ranked = (
    summary_df
    .sort_values(
        by=[
            "mean_macro_f1",
            "mean_uar",
            "std_macro_f1",
            "depth",
            "learning_rate",
            "config_id",
        ],
        ascending=[
            False,
            False,
            True,
            True,
            True,
            True,
        ],
        kind="mergesort",
    )
    .reset_index(drop=True)
)


ranked_csv = (
    OUT_DIR
    / "saudi_catboost_grid_ranked_v1.csv"
)

ranked.to_csv(
    ranked_csv,
    index=False,
)


winner = ranked.iloc[0]


selected = {
    "stage":
        "saudi_catboost_within_corpus_tuning_v1",

    "status":
        "PASS",

    "test_used_for_model_selection":
        False,

    "development_rows":
        int(len(dev)),

    "locked_test_rows":
        int(len(locked_test)),

    "cv_folds":
        5,

    "search_configurations":
        24,

    "selection_metric":
        "mean 5-fold Macro-F1",

    "tie_break_order": [
        "higher mean UAR",
        "lower Macro-F1 SD",
        "shallower depth",
        "lower learning rate",
        "config_id deterministic order",
    ],

    "selected_config_id":
        str(winner["config_id"]),

    "selected_parameters": {
        "depth":
            int(winner["depth"]),

        "learning_rate":
            float(
                winner["learning_rate"]
            ),

        "l2_leaf_reg":
            float(
                winner["l2_leaf_reg"]
            ),

        "random_strength":
            float(
                winner["random_strength"]
            ),
    },

    "selected_cv_mean_macro_f1":
        float(
            winner["mean_macro_f1"]
        ),

    "selected_cv_macro_f1_sd":
        float(
            winner["std_macro_f1"]
        ),

    "selected_cv_mean_uar":
        float(
            winner["mean_uar"]
        ),

    "selected_cv_mean_accuracy":
        float(
            winner["mean_accuracy"]
        ),

    "selected_final_tree_budget":
        int(
            winner["median_best_trees"]
        ),

    "feature_sha256":
        actual_feature_sha,

    "max_iterations":
        MAX_ITERATIONS,

    "early_stopping_rounds":
        EARLY_STOPPING,

    "random_seed":
        SEED,
}


selected_json = (
    OUT_DIR
    / "saudi_catboost_selected_config_v1.json"
)

with open(
    selected_json,
    "w",
) as f:

    json.dump(
        selected,
        f,
        indent=2,
    )


complete_json = (
    OUT_DIR
    / "SAUDI_CATBOOST_TUNING_COMPLETE.json"
)

with open(
    complete_json,
    "w",
) as f:

    json.dump(
        {
            "status":
                "PASS",

            "stage":
                71,

            "locked_test_evaluated":
                False,

            "selected_config_id":
                selected[
                    "selected_config_id"
                ],

            "selected_final_tree_budget":
                selected[
                    "selected_final_tree_budget"
                ],
        },
        f,
        indent=2,
    )


# ============================================================
# FINAL PRINT
# ============================================================

print()
print("=" * 100)
print("SAUDI CATBOOST TUNING COMPLETE")
print("=" * 100)

print()
print("TOP 5 CONFIGURATIONS:")

print(
    ranked[
        [
            "config_id",
            "depth",
            "learning_rate",
            "l2_leaf_reg",
            "random_strength",
            "mean_macro_f1",
            "std_macro_f1",
            "mean_uar",
            "median_best_trees",
        ]
    ]
    .head(5)
    .to_string(
        index=False
    )
)

print()

print(
    "SELECTED CONFIG :",
    selected[
        "selected_config_id"
    ]
)

print(
    "Depth           :",
    selected[
        "selected_parameters"
    ]["depth"]
)

print(
    "Learning rate   :",
    selected[
        "selected_parameters"
    ]["learning_rate"]
)

print(
    "L2 leaf reg     :",
    selected[
        "selected_parameters"
    ]["l2_leaf_reg"]
)

print(
    "Random strength :",
    selected[
        "selected_parameters"
    ]["random_strength"]
)

print(
    "CV Macro-F1     :",
    f"{selected['selected_cv_mean_macro_f1']:.6f}"
)

print(
    "CV Macro-F1 SD  :",
    f"{selected['selected_cv_macro_f1_sd']:.6f}"
)

print(
    "CV mean UAR     :",
    f"{selected['selected_cv_mean_uar']:.6f}"
)

print(
    "FINAL TREE BUDGET:",
    selected[
        "selected_final_tree_budget"
    ]
)

print()

print(
    "LOCKED TEST EVALUATED:",
    False
)

print()

print("Artifacts:")
print(fold_csv)
print(summary_csv)
print(ranked_csv)
print(selected_json)
print(complete_json)

print()

print(
    "SAUDI CATBOOST TUNING GATE: PASS"
)
