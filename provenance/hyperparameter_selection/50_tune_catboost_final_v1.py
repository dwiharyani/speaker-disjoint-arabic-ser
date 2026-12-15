from pathlib import Path
import argparse
import itertools
import json
import hashlib

import numpy as np
import pandas as pd

from catboost import CatBoostClassifier

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    recall_score,
)


ROOT = Path("/workspace")

FEATURE_DIR = ROOT / "features/final_v1"
RESULT_ROOT = ROOT / "results/branch_a/final_v1"

FEATURE_FILES = {
    "KEDAS": FEATURE_DIR / "kedas_egemaps88_v1.csv",
    "YSED": FEATURE_DIR / "ysed_egemaps88_v1.csv",
    "ERD-MA": FEATURE_DIR / "erdma_egemaps88_v1.csv",
}

LABEL_ORDER = [
    "Angry",
    "Happy",
    "Neutral",
    "Sad",
]

LABEL_MAP = {
    label: i
    for i, label in enumerate(LABEL_ORDER)
}

SEED = 42
MAX_ITERATIONS = 2000
EARLY_STOPPING = 100


def sha256_file(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            h.update(block)

    return h.hexdigest()


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--corpus",
        required=True,
        choices=[
            "KEDAS",
            "YSED",
            "ERD-MA",
        ],
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=8,
    )

    args = parser.parse_args()

    corpus = args.corpus

    feature_file = FEATURE_FILES[
        corpus
    ]

    out_dir = (
        RESULT_ROOT
        / corpus.lower().replace("-", "")
        / "tuning"
    )

    out_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 90)
    print(
        f"BRANCH A FINAL CATBOOST TUNING — {corpus}"
    )
    print("=" * 90)

    # =====================================================
    # LOAD FROZEN FEATURES
    # =====================================================

    df = pd.read_csv(
        feature_file
    )

    feature_names = (
        FEATURE_DIR
        / "egemaps88_feature_names_v1.txt"
    ).read_text().splitlines()

    if len(feature_names) != 88:
        raise RuntimeError(
            f"Expected 88 features, "
            f"found {len(feature_names)}"
        )

    missing_features = [
        x
        for x in feature_names
        if x not in df.columns
    ]

    if missing_features:
        raise RuntimeError(
            f"Missing features: "
            f"{missing_features}"
        )

    # =====================================================
    # DEVELOPMENT ONLY
    # =====================================================

    dev = df[
        df["outer_split"]
        == "dev"
    ].copy()

    test = df[
        df["outer_split"]
        == "test"
    ].copy()

    print("\nDATA")
    print(
        "Total       :",
        len(df)
    )
    print(
        "Development :",
        len(dev)
    )
    print(
        "Locked test :",
        len(test),
        "(NOT USED)"
    )

    if len(dev) + len(test) != len(df):
        raise RuntimeError(
            "Unexpected outer_split values"
        )

    if (
        dev["acoustic_cv_fold"]
        < 0
    ).any():
        raise RuntimeError(
            "Development sample "
            "missing CV fold"
        )

    if (
        test["acoustic_cv_fold"]
        != -1
    ).any():
        raise RuntimeError(
            "Locked test entered CV"
        )

    folds = sorted(
        dev[
            "acoustic_cv_fold"
        ]
        .unique()
        .astype(int)
        .tolist()
    )

    if folds != [0, 1, 2, 3, 4]:
        raise RuntimeError(
            f"Unexpected folds: {folds}"
        )

    dev["label_id"] = (
        dev["emotion"]
        .map(LABEL_MAP)
    )

    if dev["label_id"].isna().any():
        raise RuntimeError(
            "Unknown emotion label"
        )

    # =====================================================
    # SEARCH SPACE
    # =====================================================

    search_space = {
        "depth": [
            4,
            6,
            8,
        ],

        "learning_rate": [
            0.03,
            0.05,
        ],

        "l2_leaf_reg": [
            3,
            10,
        ],

        "random_strength": [
            0,
            1,
        ],
    }

    configs = []

    for values in itertools.product(
        *search_space.values()
    ):

        config = dict(
            zip(
                search_space.keys(),
                values
            )
        )

        configs.append(
            config
        )

    print(
        "\nConfigurations:",
        len(configs)
    )

    print(
        "CV folds       :",
        len(folds)
    )

    print(
        "Total fits     :",
        len(configs)
        * len(folds)
    )

    # =====================================================
    # TUNING
    # =====================================================

    fold_results = []

    for config_idx, config in enumerate(
        configs,
        start=1
    ):

        config_id = (
            f"C{config_idx:02d}"
        )

        print(
            "\n"
            + "-" * 90
        )

        print(
            config_id,
            config
        )

        for fold in folds:

            train_df = dev[
                dev[
                    "acoustic_cv_fold"
                ] != fold
            ]

            val_df = dev[
                dev[
                    "acoustic_cv_fold"
                ] == fold
            ]

            X_train = (
                train_df[
                    feature_names
                ]
                .to_numpy(
                    dtype=np.float32
                )
            )

            y_train = (
                train_df[
                    "label_id"
                ]
                .to_numpy(
                    dtype=np.int64
                )
            )

            X_val = (
                val_df[
                    feature_names
                ]
                .to_numpy(
                    dtype=np.float32
                )
            )

            y_val = (
                val_df[
                    "label_id"
                ]
                .to_numpy(
                    dtype=np.int64
                )
            )

            model = CatBoostClassifier(
                iterations=MAX_ITERATIONS,
                depth=config[
                    "depth"
                ],
                learning_rate=config[
                    "learning_rate"
                ],
                l2_leaf_reg=config[
                    "l2_leaf_reg"
                ],
                random_strength=config[
                    "random_strength"
                ],

                loss_function="MultiClass",
                eval_metric="MultiClass",

                random_seed=SEED,

                task_type="CPU",
                thread_count=args.threads,

                od_type="Iter",
                od_wait=EARLY_STOPPING,

                use_best_model=True,
                verbose=False,

                allow_writing_files=False,
            )

            model.fit(
                X_train,
                y_train,
                eval_set=(
                    X_val,
                    y_val
                ),
            )

            pred = (
                model.predict(
                    X_val
                )
                .reshape(-1)
                .astype(int)
            )

            accuracy = accuracy_score(
                y_val,
                pred
            )

            macro_f1 = f1_score(
                y_val,
                pred,
                average="macro",
                zero_division=0,
            )

            weighted_f1 = f1_score(
                y_val,
                pred,
                average="weighted",
                zero_division=0,
            )

            uar = recall_score(
                y_val,
                pred,
                average="macro",
                zero_division=0,
            )

            best_iteration = (
                model.get_best_iteration()
            )

            # CatBoost best_iteration is
            # zero-based.
            best_trees = int(
                best_iteration + 1
            )

            row = {
                "corpus":
                    corpus,

                "config_id":
                    config_id,

                "fold":
                    int(fold),

                "n_train":
                    int(len(train_df)),

                "n_val":
                    int(len(val_df)),

                "depth":
                    config["depth"],

                "learning_rate":
                    config[
                        "learning_rate"
                    ],

                "l2_leaf_reg":
                    config[
                        "l2_leaf_reg"
                    ],

                "random_strength":
                    config[
                        "random_strength"
                    ],

                "best_iteration":
                    int(
                        best_iteration
                    ),

                "best_trees":
                    best_trees,

                "accuracy":
                    float(accuracy),

                "macro_f1":
                    float(macro_f1),

                "weighted_f1":
                    float(weighted_f1),

                "uar":
                    float(uar),
            }

            fold_results.append(
                row
            )

            print(
                f"  fold={fold} "
                f"n={len(val_df)} "
                f"Macro-F1={macro_f1:.4f} "
                f"UAR={uar:.4f} "
                f"Acc={accuracy:.4f} "
                f"trees={best_trees}"
            )

    # =====================================================
    # SAVE FOLD RESULTS
    # =====================================================

    fold_df = pd.DataFrame(
        fold_results
    )

    fold_path = (
        out_dir
        / "catboost_cv_fold_results.csv"
    )

    fold_df.to_csv(
        fold_path,
        index=False
    )

    # =====================================================
    # CONFIG SUMMARY
    # =====================================================

    summary_df = (
        fold_df
        .groupby(
            [
                "config_id",
                "depth",
                "learning_rate",
                "l2_leaf_reg",
                "random_strength",
            ],
            as_index=False,
        )
        .agg(
            mean_macro_f1=(
                "macro_f1",
                "mean",
            ),

            std_macro_f1=(
                "macro_f1",
                "std",
            ),

            mean_uar=(
                "uar",
                "mean",
            ),

            std_uar=(
                "uar",
                "std",
            ),

            mean_accuracy=(
                "accuracy",
                "mean",
            ),

            mean_weighted_f1=(
                "weighted_f1",
                "mean",
            ),

            median_best_trees=(
                "best_trees",
                "median",
            ),

            mean_best_trees=(
                "best_trees",
                "mean",
            ),
        )
    )

    # Primary selection:
    # 1. highest mean Macro-F1
    # 2. highest mean UAR
    # 3. lowest Macro-F1 variability
    # 4. shallower model
    summary_df = (
        summary_df
        .sort_values(
            [
                "mean_macro_f1",
                "mean_uar",
                "std_macro_f1",
                "depth",
                "learning_rate",
            ],
            ascending=[
                False,
                False,
                True,
                True,
                True,
            ],
        )
        .reset_index(
            drop=True
        )
    )

    summary_df[
        "rank"
    ] = (
        np.arange(
            len(summary_df)
        )
        + 1
    )

    summary_path = (
        out_dir
        / "catboost_config_summary.csv"
    )

    summary_df.to_csv(
        summary_path,
        index=False
    )

    # =====================================================
    # BEST CONFIG
    # =====================================================

    best = (
        summary_df.iloc[0]
    )

    best_config_id = str(
        best["config_id"]
    )

    best_fold_rows = fold_df[
        fold_df[
            "config_id"
        ] == best_config_id
    ]

    tree_budget = int(
        round(
            float(
                best[
                    "median_best_trees"
                ]
            )
        )
    )

    best_json = {
        "corpus":
            corpus,

        "selection_metric":
            "mean 5-fold development Macro-F1",

        "tie_breakers": [
            "mean UAR descending",
            "Macro-F1 SD ascending",
            "depth ascending",
            "learning rate ascending",
        ],

        "best_config_id":
            best_config_id,

        "hyperparameters": {
            "iterations_max_tuning":
                MAX_ITERATIONS,

            "depth":
                int(
                    best["depth"]
                ),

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

            "loss_function":
                "MultiClass",

            "random_seed":
                SEED,

            "early_stopping_rounds":
                EARLY_STOPPING,
        },

        "cv_mean_macro_f1":
            float(
                best[
                    "mean_macro_f1"
                ]
            ),

        "cv_std_macro_f1":
            float(
                best[
                    "std_macro_f1"
                ]
            ),

        "cv_mean_uar":
            float(
                best[
                    "mean_uar"
                ]
            ),

        "cv_mean_accuracy":
            float(
                best[
                    "mean_accuracy"
                ]
            ),

        "fold_best_trees":
            best_fold_rows[
                "best_trees"
            ]
            .astype(int)
            .tolist(),

        "final_refit_tree_budget":
            tree_budget,

        "development_rows":
            int(len(dev)),

        "locked_test_rows":
            int(len(test)),

        "locked_test_used_during_tuning":
            False,

        "feature_count":
            len(feature_names),

        "feature_file":
            str(feature_file),

        "feature_file_sha256":
            sha256_file(
                feature_file
            ),
    }

    best_path = (
        out_dir
        / "best_catboost_config.json"
    )

    with open(
        best_path,
        "w"
    ) as f:

        json.dump(
            best_json,
            f,
            indent=2
        )

    # =====================================================
    # REPORT
    # =====================================================

    print("\n" + "=" * 90)
    print(
        f"{corpus} CATBOOST TUNING COMPLETE"
    )
    print("=" * 90)

    print(
        "Best config :",
        best_config_id
    )

    print(
        "Depth       :",
        int(best["depth"])
    )

    print(
        "LR          :",
        float(
            best[
                "learning_rate"
            ]
        )
    )

    print(
        "L2          :",
        float(
            best[
                "l2_leaf_reg"
            ]
        )
    )

    print(
        "Random str. :",
        float(
            best[
                "random_strength"
            ]
        )
    )

    print(
        "CV Macro-F1 :",
        f"{best['mean_macro_f1']:.6f}"
    )

    print(
        "CV Macro-F1 SD:",
        f"{best['std_macro_f1']:.6f}"
    )

    print(
        "CV UAR      :",
        f"{best['mean_uar']:.6f}"
    )

    print(
        "Tree budget :",
        tree_budget
    )

    print()
    print(
        "LOCKED TEST ACCESSED: NO"
    )

    print(
        "BRANCH A TUNING GATE: PASS"
    )


if __name__ == "__main__":
    main()
