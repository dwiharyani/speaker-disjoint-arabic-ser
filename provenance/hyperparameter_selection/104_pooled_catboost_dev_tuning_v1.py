from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

from catboost import CatBoostClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
)

ROOT = Path("/workspace")

OUT = (
    ROOT
    / "results"
    / "pooled_catboost_v1"
)

TUNE_OUT = OUT / "tuning"
FINAL_OUT = OUT / "final"

TUNE_OUT.mkdir(parents=True, exist_ok=True)
FINAL_OUT.mkdir(parents=True, exist_ok=True)

AUDIT_FILE = (
    ROOT
    / "metadata/final_v1/pooled_catboost_v1/"
      "pooled_all_rows_with_audio_sha256.csv"
)

GRID_FILE = (
    ROOT
    / "results/external_saudi/within_corpus_v1/"
      "catboost/tuning/saudi_catboost_grid_summary_v1.csv"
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

FINAL_MODELS = {
    "SAUDI": (
        ROOT
        / "results/external_saudi/within_corpus_v1/"
          "catboost/final/catboost_final_model.cbm"
    ),
    "YSED": (
        ROOT
        / "results/branch_a/final_v1/ysed/"
          "final/catboost_final_model.cbm"
    ),
    "ERDMA": (
        ROOT
        / "results/branch_a/final_v1/erdma/"
          "final/catboost_final_model.cbm"
    ),
    "KEDAS": (
        ROOT
        / "results/branch_a/final_v1/kedas/"
          "final/catboost_final_model.cbm"
    ),
}

EXPECTED_DEV = {
    "SAUDI": 146,
    "YSED": 1009,
    "ERDMA": 1105,
    "KEDAS": 3400,
}

LABEL_MAP = {
    "Angry": 0,
    "Happy": 1,
    "Neutral": 2,
    "Sad": 3,
}

CORPUS_ORDER = [
    "SAUDI",
    "YSED",
    "ERDMA",
    "KEDAS",
]

MAX_ITERATIONS = 2000
EARLY_STOPPING = 100
SEED = 42
THREADS = 8


def sha256_file(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for b in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(b)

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
        "No sample_id/original_id in feature file.\n"
        f"Columns={df.columns.tolist()}"
    )


print("=" * 110)
print(
    "STAGE 104 — POOLED ALL-CORPUS CATBOOST "
    "DEVELOPMENT-ONLY TUNING"
)
print("=" * 110)

# ============================================================
# 1. PRECONDITIONS
# ============================================================

if not AUDIT_FILE.exists():
    raise FileNotFoundError(AUDIT_FILE)

if not GRID_FILE.exists():
    raise FileNotFoundError(GRID_FILE)

for corpus in CORPUS_ORDER:

    if not FEATURE_FILES[corpus].exists():
        raise FileNotFoundError(
            FEATURE_FILES[corpus]
        )

    if not FINAL_MODELS[corpus].exists():
        raise FileNotFoundError(
            FINAL_MODELS[corpus]
        )

# ============================================================
# 2. VERIFY ALL FOUR FINAL CATBOOST MODELS USE
#    IDENTICAL 88-FEATURE SCHEMA
# ============================================================

schemas = {}

for corpus in CORPUS_ORDER:

    m = CatBoostClassifier()
    m.load_model(
        str(FINAL_MODELS[corpus])
    )

    names = list(m.feature_names_)

    print(
        f"{corpus:7s} final feature count:",
        len(names),
    )

    if len(names) != 88:
        raise RuntimeError(
            f"{corpus}: expected 88 features, "
            f"got {len(names)}"
        )

    schemas[corpus] = names

canonical_features = schemas["SAUDI"]

for corpus in CORPUS_ORDER:

    if schemas[corpus] != canonical_features:

        first_diff = [
            (
                i,
                canonical_features[i],
                schemas[corpus][i],
            )
            for i in range(88)
            if schemas[corpus][i]
            != canonical_features[i]
        ]

        raise RuntimeError(
            f"Feature schema mismatch: "
            f"SAUDI vs {corpus}\n"
            f"First differences: "
            f"{first_diff[:10]}"
        )

print(
    "\nFEATURE SCHEMA PARITY: PASS "
    "(same 88 names and same order)"
)

# ============================================================
# 3. LOAD STAGE-103 AUDIT AND TAKE DEV ONLY
# ============================================================

audit = pd.read_csv(AUDIT_FILE)

required_audit_cols = [
    "corpus",
    "sample_id_original",
    "emotion",
    "outer_role",
    "cv_fold",
    "audio_sha256",
]

missing = [
    c for c in required_audit_cols
    if c not in audit.columns
]

if missing:
    raise RuntimeError(
        f"Stage103 audit missing columns: "
        f"{missing}"
    )

# CRITICAL: TEST REMOVED BEFORE MODEL TABLE BUILD
dev_meta = audit[
    audit["outer_role"].astype(str)
    .str.lower()
    .eq("dev")
].copy()

print("\nStage103 total rows :", len(audit))
print("DEV selected        :", len(dev_meta))
print(
    "TEST excluded       :",
    int(
        audit["outer_role"].astype(str)
        .str.lower()
        .eq("test")
        .sum()
    ),
)

if len(dev_meta) != 5660:
    raise RuntimeError(
        f"Expected DEV=5660, got "
        f"{len(dev_meta)}"
    )

# ============================================================
# 4. BUILD POOLED FEATURE TABLE
# ============================================================

parts = []

for corpus in CORPUS_ORDER:

    meta = dev_meta[
        dev_meta["corpus"] == corpus
    ].copy()

    expected = EXPECTED_DEV[corpus]

    if len(meta) != expected:
        raise RuntimeError(
            f"{corpus}: expected DEV "
            f"{expected}, got {len(meta)}"
        )

    feat = pd.read_csv(
        FEATURE_FILES[corpus]
    )

    id_col = feature_id_column(feat)

    missing_features = [
        c for c in canonical_features
        if c not in feat.columns
    ]

    if missing_features:
        raise RuntimeError(
            f"{corpus}: missing "
            f"{len(missing_features)} features\n"
            + "\n".join(
                missing_features[:30]
            )
        )

    if feat[id_col].astype(str).duplicated().any():
        raise RuntimeError(
            f"{corpus}: {id_col} duplicated "
            f"in feature file."
        )

    feat_small = feat[
        [id_col] + canonical_features
    ].copy()

    feat_small[id_col] = (
        feat_small[id_col].astype(str)
    )

    meta["sample_id_original"] = (
        meta["sample_id_original"].astype(str)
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
            f"{corpus}: merge changed N "
            f"{expected} -> {len(merged)}"
        )

    missing_rows = (
        merged[canonical_features]
        .isnull()
        .all(axis=1)
        .sum()
    )

    if missing_rows:
        raise RuntimeError(
            f"{corpus}: {missing_rows} DEV "
            f"rows missing features."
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
            + canonical_features
        ].copy()
    )

pooled = pd.concat(
    parts,
    ignore_index=True,
)

if len(pooled) != 5660:
    raise RuntimeError(
        f"Pooled DEV N != 5660: "
        f"{len(pooled)}"
    )

# Make folds numeric and verify exactly 0..4
pooled["cv_fold"] = (
    pd.to_numeric(
        pooled["cv_fold"],
        errors="raise",
    )
    .astype(int)
)

folds = sorted(
    pooled["cv_fold"]
    .unique()
    .tolist()
)

if folds != [0, 1, 2, 3, 4]:
    raise RuntimeError(
        f"Expected folds [0..4], got {folds}"
    )

# Recheck duplicate audio never crosses pooled folds
crossing = []

for sha, g in pooled.groupby(
    "audio_sha256"
):

    if len(g) > 1:

        f = set(
            g["cv_fold"].tolist()
        )

        if len(f) > 1:
            crossing.append(sha)

if crossing:
    raise RuntimeError(
        f"{len(crossing)} duplicate audio "
        f"groups cross CV folds."
    )

print("\nPOOLED DEV TABLE: PASS")
print("N =", len(pooled))

print("\nCorpus counts:")
print(
    pooled["corpus"]
    .value_counts()
    .sort_index()
)

print("\nFold counts:")
print(
    pooled["cv_fold"]
    .value_counts()
    .sort_index()
)

print("\nCorpus × fold:")
print(
    pd.crosstab(
        pooled["corpus"],
        pooled["cv_fold"],
    )
)

# Save metadata only, not 88-feature dump
pooled[
    [
        "corpus",
        "sample_id_original",
        "emotion",
        "label_id",
        "cv_fold",
        "audio_sha256",
    ]
].to_csv(
    TUNE_OUT / "pooled_dev_manifest.csv",
    index=False,
)

# ============================================================
# 5. LOAD THE ALREADY-DEFINED CATBOOST GRID
# ============================================================

grid_raw = pd.read_csv(GRID_FILE)

print("\nGRID FILE:")
print(GRID_FILE)

print("GRID columns:")
print(grid_raw.columns.tolist())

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
        f"Frozen grid missing columns: "
        f"{missing_grid}"
    )

grid = (
    grid_raw[required_grid]
    .drop_duplicates()
    .sort_values("config_id")
    .reset_index(drop=True)
)

print(
    "Unique frozen configurations:",
    len(grid),
)

if len(grid) != 24:
    raise RuntimeError(
        f"Expected frozen 24-config grid, "
        f"got {len(grid)}"
    )

grid.to_csv(
    TUNE_OUT
    / "pooled_catboost_frozen_grid.csv",
    index=False,
)

# ============================================================
# 6. 5-FOLD POOLED DEVELOPMENT CV
# ============================================================

X_all = pooled[
    canonical_features
].to_numpy(dtype=np.float32)

y_all = pooled[
    "label_id"
].to_numpy(dtype=int)

fold_all = pooled[
    "cv_fold"
].to_numpy(dtype=int)

corpus_all = pooled[
    "corpus"
].astype(str).to_numpy()

id_all = pooled[
    "sample_id_original"
].astype(str).to_numpy()

grid_rows = []
fold_rows = []

selected_oof_cache = {}

for gi, row in grid.iterrows():

    config_id = str(
        row["config_id"]
    )

    params = {
        "depth": int(
            row["depth"]
        ),
        "learning_rate": float(
            row["learning_rate"]
        ),
        "l2_leaf_reg": float(
            row["l2_leaf_reg"]
        ),
        "random_strength": float(
            row["random_strength"]
        ),
    }

    print(
        "\n" + "=" * 110
    )

    print(
        f"CONFIG {config_id} "
        f"({gi+1}/{len(grid)})"
    )

    print(params)

    oof_pred = np.full(
        len(pooled),
        -1,
        dtype=int,
    )

    best_trees = []

    for fold in range(5):

        tr = fold_all != fold
        va = fold_all == fold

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
            X_all[tr],
            y_all[tr],
            eval_set=(
                X_all[va],
                y_all[va],
            ),
            use_best_model=True,
            early_stopping_rounds=(
                EARLY_STOPPING
            ),
            verbose=False,
        )

        pred = (
            model.predict(
                X_all[va]
            )
            .reshape(-1)
            .astype(int)
        )

        oof_pred[va] = pred

        best_iter = (
            model.get_best_iteration()
        )

        if best_iter is None or best_iter < 0:
            trees = int(
                model.tree_count_
            )
        else:
            trees = int(
                best_iter + 1
            )

        best_trees.append(trees)

        fold_acc = accuracy_score(
            y_all[va],
            pred,
        )

        fold_mf1 = f1_score(
            y_all[va],
            pred,
            average="macro",
        )

        fold_uar = (
            balanced_accuracy_score(
                y_all[va],
                pred,
            )
        )

        fold_rows.append({
            "config_id": config_id,
            "fold": fold,
            "train_n": int(tr.sum()),
            "valid_n": int(va.sum()),
            "accuracy": float(fold_acc),
            "macro_f1": float(fold_mf1),
            "uar": float(fold_uar),
            "best_trees": trees,
            **params,
        })

        print(
            f"Fold {fold} | "
            f"train={tr.sum()} | "
            f"valid={va.sum()} | "
            f"Acc={fold_acc:.4f} | "
            f"MF1={fold_mf1:.4f} | "
            f"UAR={fold_uar:.4f} | "
            f"trees={trees}"
        )

    if (oof_pred < 0).any():
        raise RuntimeError(
            f"{config_id}: incomplete OOF "
            f"predictions."
        )

    # -----------------------------------------------
    # Pooled OOF metrics
    # -----------------------------------------------

    pooled_acc = accuracy_score(
        y_all,
        oof_pred,
    )

    pooled_mf1 = f1_score(
        y_all,
        oof_pred,
        average="macro",
    )

    pooled_uar = (
        balanced_accuracy_score(
            y_all,
            oof_pred,
        )
    )

    # -----------------------------------------------
    # Equal-corpus metrics
    # -----------------------------------------------

    corpus_mf1 = {}
    corpus_uar = {}
    corpus_acc = {}

    for corpus in CORPUS_ORDER:

        mask = corpus_all == corpus

        corpus_acc[corpus] = (
            accuracy_score(
                y_all[mask],
                oof_pred[mask],
            )
        )

        corpus_mf1[corpus] = (
            f1_score(
                y_all[mask],
                oof_pred[mask],
                average="macro",
            )
        )

        corpus_uar[corpus] = (
            balanced_accuracy_score(
                y_all[mask],
                oof_pred[mask],
            )
        )

    equal_corpus_mf1 = float(
        np.mean(
            list(
                corpus_mf1.values()
            )
        )
    )

    equal_corpus_uar = float(
        np.mean(
            list(
                corpus_uar.values()
            )
        )
    )

    corpus_mf1_sd = float(
        np.std(
            list(
                corpus_mf1.values()
            ),
            ddof=0,
        )
    )

    # Predeclared robust final-tree rule:
    # median best tree count across five DEV folds.
    final_tree_budget = int(
        np.median(
            np.array(
                best_trees,
                dtype=int,
            )
        )
    )

    result = {
        "config_id": config_id,

        **params,

        "equal_corpus_mean_macro_f1":
            equal_corpus_mf1,

        "equal_corpus_mean_uar":
            equal_corpus_uar,

        "corpus_macro_f1_sd":
            corpus_mf1_sd,

        "pooled_oof_accuracy":
            float(pooled_acc),

        "pooled_oof_macro_f1":
            float(pooled_mf1),

        "pooled_oof_uar":
            float(pooled_uar),

        "saudi_oof_accuracy":
            corpus_acc["SAUDI"],

        "saudi_oof_macro_f1":
            corpus_mf1["SAUDI"],

        "saudi_oof_uar":
            corpus_uar["SAUDI"],

        "ysed_oof_accuracy":
            corpus_acc["YSED"],

        "ysed_oof_macro_f1":
            corpus_mf1["YSED"],

        "ysed_oof_uar":
            corpus_uar["YSED"],

        "erdma_oof_accuracy":
            corpus_acc["ERDMA"],

        "erdma_oof_macro_f1":
            corpus_mf1["ERDMA"],

        "erdma_oof_uar":
            corpus_uar["ERDMA"],

        "kedas_oof_accuracy":
            corpus_acc["KEDAS"],

        "kedas_oof_macro_f1":
            corpus_mf1["KEDAS"],

        "kedas_oof_uar":
            corpus_uar["KEDAS"],

        "final_tree_budget":
            final_tree_budget,
    }

    grid_rows.append(result)

    # cache OOF so selected config can be
    # recovered without rerunning its CV
    selected_oof_cache[
        config_id
    ] = oof_pred.copy()

    print(
        "Equal-corpus Macro-F1:",
        f"{equal_corpus_mf1:.6f}",
    )

    print(
        "Equal-corpus UAR     :",
        f"{equal_corpus_uar:.6f}",
    )

    print(
        "Pooled OOF Macro-F1  :",
        f"{pooled_mf1:.6f}",
    )

    print(
        "Tree budget (median) :",
        final_tree_budget,
    )

# ============================================================
# 7. RANK CONFIGS — PREDECLARED RULE
# ============================================================

results = pd.DataFrame(
    grid_rows
)

results = results.sort_values(
    by=[
        "equal_corpus_mean_macro_f1",
        "equal_corpus_mean_uar",
        "pooled_oof_macro_f1",
        "corpus_macro_f1_sd",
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
).reset_index(drop=True)

results[
    "rank"
] = np.arange(
    1,
    len(results) + 1,
)

results.to_csv(
    TUNE_OUT
    / "pooled_catboost_grid_ranked.csv",
    index=False,
)

pd.DataFrame(
    fold_rows
).to_csv(
    TUNE_OUT
    / "pooled_catboost_cv_fold_results.csv",
    index=False,
)

best = results.iloc[0]

selected_id = str(
    best["config_id"]
)

selected_params = {
    "depth": int(best["depth"]),
    "learning_rate": float(
        best["learning_rate"]
    ),
    "l2_leaf_reg": float(
        best["l2_leaf_reg"]
    ),
    "random_strength": float(
        best["random_strength"]
    ),
}

final_tree_budget = int(
    best["final_tree_budget"]
)

print("\n" + "=" * 110)
print("SELECTED POOLED CONFIGURATION")
print("=" * 110)

print(
    best.to_string()
)

# ============================================================
# 8. SAVE SELECTED OOF PREDICTIONS
# ============================================================

selected_oof = (
    selected_oof_cache[
        selected_id
    ]
)

oof_df = pooled[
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

reverse_label = {
    v: k
    for k, v in LABEL_MAP.items()
}

oof_df[
    "predicted_emotion"
] = [
    reverse_label[int(x)]
    for x in selected_oof
]

oof_df.to_csv(
    TUNE_OUT
    / "selected_config_oof_predictions.csv",
    index=False,
)

# ============================================================
# 9. FINAL FIT ON ALL 5660 DEV ONLY
# ============================================================

print("\n" + "=" * 110)
print(
    "FINAL POOLED CATBOOST FIT "
    "— DEV ONLY"
)
print("=" * 110)

print(
    "Training N:",
    len(pooled),
)

print(
    "Test rows used:",
    0,
)

print(
    "Selected config:",
    selected_id,
)

print(
    "Selected parameters:",
    selected_params,
)

print(
    "Final tree budget:",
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
    X_all,
    y_all,
    verbose=False,
)

model_path = (
    FINAL_OUT
    / "pooled_catboost_final_model.cbm"
)

final_model.save_model(
    str(model_path)
)

model_sha = sha256_file(
    model_path
)

# Sanity-only train metrics
train_pred = (
    final_model.predict(
        X_all
    )
    .reshape(-1)
    .astype(int)
)

train_metrics = {
    "accuracy": float(
        accuracy_score(
            y_all,
            train_pred,
        )
    ),
    "macro_f1": float(
        f1_score(
            y_all,
            train_pred,
            average="macro",
        )
    ),
    "uar": float(
        balanced_accuracy_score(
            y_all,
            train_pred,
        )
    ),
}

selection = {
    "stage": 104,
    "status": "PASS",

    "experiment":
        "all_corpus_pooled_catboost",

    "development_rows": 5660,

    "test_rows_used_for_selection": 0,

    "test_predictions_generated": False,

    "selection_metric":
        "equal-corpus mean of per-corpus "
        "5-fold OOF Macro-F1",

    "selection_tie_break_order": [
        "higher equal-corpus mean UAR",
        "higher pooled OOF Macro-F1",
        "lower SD of corpus Macro-F1",
        "shallower depth",
        "lower learning rate",
        "config_id deterministic order",
    ],

    "training_weighting":
        "raw pooled; every DEV recording "
        "appears once; no corpus weights",

    "selected_config_id":
        selected_id,

    "selected_parameters":
        selected_params,

    "selected_equal_corpus_mean_macro_f1":
        float(
            best[
                "equal_corpus_mean_macro_f1"
            ]
        ),

    "selected_equal_corpus_mean_uar":
        float(
            best[
                "equal_corpus_mean_uar"
            ]
        ),

    "selected_pooled_oof_accuracy":
        float(
            best[
                "pooled_oof_accuracy"
            ]
        ),

    "selected_pooled_oof_macro_f1":
        float(
            best[
                "pooled_oof_macro_f1"
            ]
        ),

    "selected_pooled_oof_uar":
        float(
            best[
                "pooled_oof_uar"
            ]
        ),

    "final_tree_budget_rule":
        "median best tree count "
        "across the selected "
        "configuration's five DEV folds",

    "final_tree_budget":
        final_tree_budget,

    "max_cv_iterations":
        MAX_ITERATIONS,

    "early_stopping_rounds":
        EARLY_STOPPING,

    "random_seed":
        SEED,

    "feature_count":
        len(
            canonical_features
        ),

    "feature_schema":
        canonical_features,

    "feature_schema_parity":
        True,

    "stage103_global_dev_test_hash_overlap":
        0,

    "stage103_duplicate_groups_crossing_folds":
        0,

    "final_model_sha256":
        model_sha,

    "final_model_path":
        str(model_path),

    "development_train_metrics_sanity_only":
        train_metrics,

    "locked_test_evaluated_in_stage104":
        False,
}

with open(
    TUNE_OUT
    / "selected_pooled_config.json",
    "w",
) as f:

    json.dump(
        selection,
        f,
        indent=2,
    )

with open(
    FINAL_OUT
    / "STAGE104_COMPLETE.json",
    "w",
) as f:

    json.dump(
        selection,
        f,
        indent=2,
    )

print("\n" + "=" * 110)
print("STAGE 104 COMPLETE — PASS")
print("=" * 110)

print(
    json.dumps(
        selection,
        indent=2,
    )
)

print(
    "\nFINAL POOLED MODEL LOCKED."
)

print(
    "NO TEST PREDICTIONS GENERATED."
)
