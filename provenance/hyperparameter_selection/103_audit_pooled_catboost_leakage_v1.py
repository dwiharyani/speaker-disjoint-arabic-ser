from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import pandas as pd

ROOT = Path("/workspace")
OUT = ROOT / "metadata/final_v1/pooled_catboost_v1"
OUT.mkdir(parents=True, exist_ok=True)

CORPORA = {
    "SAUDI": ROOT / "metadata/final_v1/saudi_manifest_v1.csv",
    "YSED": ROOT / "metadata/final_v1/ysed_manifest_v1.csv",
    "ERDMA": ROOT / "metadata/final_v1/erdma_manifest_v1.csv",
    "KEDAS": ROOT / "metadata/final_v1/kedas_manifest_v1.csv",
}

EXPECTED = {
    "SAUDI": {"dev": 146, "test": 26},
    "YSED": {"dev": 1009, "test": 179},
    "ERDMA": {"dev": 1105, "test": 195},
    "KEDAS": {"dev": 3400, "test": 600},
}

def detect_col(df, candidates, desc):
    for c in candidates:
        if c in df.columns:
            return c
    raise RuntimeError(
        f"Cannot find {desc}. Candidates={candidates}\n"
        f"Columns={df.columns.tolist()}"
    )

def normalize_split(x):
    x = str(x).strip().lower()

    if "test" in x or "holdout" in x or "heldout" in x:
        return "test"

    if (
        "dev" in x
        or "train" in x
        or "development" in x
    ):
        return "dev"

    raise RuntimeError(f"Unknown outer split value: {x!r}")

def resolve_audio_path(raw):
    raw = str(raw)
    p = Path(raw)

    if p.exists():
        return p

    # Manifest paths may use host-side:
    # /project/$USER/xai_ser/...
    if "/xai_ser/" in raw:
        suffix = raw.split("/xai_ser/", 1)[1]
        q = ROOT / suffix
        if q.exists():
            return q

    if not p.is_absolute():
        q = ROOT / p
        if q.exists():
            return q

    raise FileNotFoundError(f"Audio file not found: {raw}")

def sha256_file(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(block)

    return h.hexdigest()

print("=" * 105)
print("STAGE 103 — GLOBAL POOLED CATBOOST LEAKAGE AUDIT")
print("=" * 105)

frames = []

for corpus, manifest_path in CORPORA.items():

    print("\n" + "=" * 105)
    print(corpus)
    print("=" * 105)

    df = pd.read_csv(manifest_path)

    id_col = detect_col(
        df,
        ["sample_id", "original_id"],
        "sample identifier",
    )

    path_col = detect_col(
        df,
        [
            "canonical_path",
            "audio_path",
            "wav_path",
            "path",
        ],
        "audio path",
    )

    split_col = detect_col(
        df,
        ["outer_split", "split", "set"],
        "outer split",
    )

    fold_col = detect_col(
        df,
        ["acoustic_cv_fold", "cv_fold", "fold"],
        "CV fold",
    )

    label_col = detect_col(
        df,
        ["emotion", "label"],
        "emotion label",
    )

    x = pd.DataFrame({
        "corpus": corpus,
        "sample_id_global": (
            corpus + "::" + df[id_col].astype(str)
        ),
        "sample_id_original": df[id_col].astype(str),
        "emotion": df[label_col].astype(str),
        "outer_role": df[split_col].map(normalize_split),
        "cv_fold": df[fold_col],
        "manifest_audio_path": df[path_col].astype(str),
    })

    counts = x["outer_role"].value_counts().to_dict()

    print("Manifest :", manifest_path)
    print("ID col   :", id_col)
    print("Path col :", path_col)
    print("Split col:", split_col)
    print("Fold col :", fold_col)
    print("Counts   :", counts)

    exp = EXPECTED[corpus]

    if counts.get("dev", 0) != exp["dev"]:
        raise RuntimeError(
            f"{corpus}: DEV count mismatch "
            f"{counts.get('dev', 0)} != {exp['dev']}"
        )

    if counts.get("test", 0) != exp["test"]:
        raise RuntimeError(
            f"{corpus}: TEST count mismatch "
            f"{counts.get('test', 0)} != {exp['test']}"
        )

    frames.append(x)

all_df = pd.concat(
    frames,
    ignore_index=True,
)

print("\n" + "=" * 105)
print("GLOBAL COUNTS")
print("=" * 105)

print(
    all_df.groupby(
        ["corpus", "outer_role"]
    ).size()
)

print("\nTotal rows :", len(all_df))
print(
    "DEV rows   :",
    int((all_df["outer_role"] == "dev").sum())
)
print(
    "TEST rows  :",
    int((all_df["outer_role"] == "test").sum())
)

if len(all_df) != 6660:
    raise RuntimeError(
        f"Expected total 6660 rows, got {len(all_df)}"
    )

if (all_df["outer_role"] == "dev").sum() != 5660:
    raise RuntimeError("Expected pooled DEV N=5660")

if (all_df["outer_role"] == "test").sum() != 1000:
    raise RuntimeError("Expected pooled TEST N=1000")

# ------------------------------------------------------------
# Resolve physical audio files
# ------------------------------------------------------------

print("\nResolving audio paths...")

all_df["resolved_audio_path"] = [
    str(resolve_audio_path(x))
    for x in all_df["manifest_audio_path"]
]

missing = [
    x for x in all_df["resolved_audio_path"]
    if not Path(x).exists()
]

if missing:
    raise RuntimeError(
        f"Missing resolved audio files: {len(missing)}"
    )

print("Resolved audio files:", len(all_df))

# ------------------------------------------------------------
# Compute SHA256 on actual audio bytes
# ------------------------------------------------------------

unique_paths = sorted(
    set(all_df["resolved_audio_path"])
)

print("Unique physical paths:", len(unique_paths))
print("Computing SHA256...")

def hash_pair(p):
    return p, sha256_file(Path(p))

with ThreadPoolExecutor(max_workers=8) as ex:
    hash_pairs = list(
        ex.map(hash_pair, unique_paths)
    )

hash_map = dict(hash_pairs)

all_df["audio_sha256"] = all_df[
    "resolved_audio_path"
].map(hash_map)

print(
    "Unique audio hashes:",
    all_df["audio_sha256"].nunique()
)

# ------------------------------------------------------------
# GLOBAL DEV ↔ TEST LEAKAGE
# ------------------------------------------------------------

dev = all_df[
    all_df["outer_role"] == "dev"
].copy()

test = all_df[
    all_df["outer_role"] == "test"
].copy()

dev_hashes = set(dev["audio_sha256"])
test_hashes = set(test["audio_sha256"])

overlap_hashes = sorted(
    dev_hashes & test_hashes
)

print("\n" + "=" * 105)
print("GLOBAL DEV ↔ TEST HASH AUDIT")
print("=" * 105)

print("DEV unique hashes :", len(dev_hashes))
print("TEST unique hashes:", len(test_hashes))
print(
    "DEV ↔ TEST overlap:",
    len(overlap_hashes),
)

if overlap_hashes:
    leakage = all_df[
        all_df["audio_sha256"].isin(
            overlap_hashes
        )
    ].sort_values(
        ["audio_sha256", "outer_role", "corpus"]
    )

    leakage.to_csv(
        OUT / "GLOBAL_DEV_TEST_LEAKAGE.csv",
        index=False,
    )

    print("\nLEAKAGE DETECTED.")
    print(
        leakage[
            [
                "corpus",
                "sample_id_original",
                "outer_role",
                "emotion",
                "audio_sha256",
            ]
        ].to_string(index=False)
    )

    raise RuntimeError(
        "GLOBAL DEV↔TEST AUDIO HASH LEAKAGE DETECTED"
    )

# ------------------------------------------------------------
# Within-corpus DEV ↔ TEST
# ------------------------------------------------------------

within_rows = []

for corpus in CORPORA:

    c = all_df[
        all_df["corpus"] == corpus
    ]

    cdev = set(
        c.loc[
            c["outer_role"] == "dev",
            "audio_sha256",
        ]
    )

    ctest = set(
        c.loc[
            c["outer_role"] == "test",
            "audio_sha256",
        ]
    )

    n = len(cdev & ctest)

    within_rows.append({
        "corpus": corpus,
        "dev_test_hash_overlap": n,
    })

within_df = pd.DataFrame(within_rows)

print("\nWITHIN-CORPUS DEV↔TEST:")
print(within_df.to_string(index=False))

# ------------------------------------------------------------
# Cross-corpus DEV ↔ TEST matrix
# ------------------------------------------------------------

cross_rows = []

for src in CORPORA:
    src_hash = set(
        all_df.loc[
            (all_df["corpus"] == src)
            & (all_df["outer_role"] == "dev"),
            "audio_sha256",
        ]
    )

    for tgt in CORPORA:

        tgt_hash = set(
            all_df.loc[
                (all_df["corpus"] == tgt)
                & (all_df["outer_role"] == "test"),
                "audio_sha256",
            ]
        )

        cross_rows.append({
            "dev_corpus": src,
            "test_corpus": tgt,
            "hash_overlap": len(
                src_hash & tgt_hash
            ),
        })

cross_df = pd.DataFrame(cross_rows)

print("\nCROSS-CORPUS DEV→TEST HASH MATRIX:")
print(
    cross_df.pivot(
        index="dev_corpus",
        columns="test_corpus",
        values="hash_overlap",
    ).to_string()
)

# ------------------------------------------------------------
# Pooled DEV duplicate groups across CV folds
# ------------------------------------------------------------

dev_dupes = dev[
    dev.duplicated(
        "audio_sha256",
        keep=False,
    )
].copy()

bad_fold_groups = []

if len(dev_dupes):

    for sha, g in dev_dupes.groupby(
        "audio_sha256"
    ):

        folds = set(
            g["cv_fold"].astype(str)
        )

        if len(folds) > 1:
            bad_fold_groups.append(sha)

print("\n" + "=" * 105)
print("POOLED DEV CV DUPLICATE-GROUP AUDIT")
print("=" * 105)

print(
    "DEV rows in duplicate-hash groups:",
    len(dev_dupes),
)

print(
    "Duplicate hash groups crossing CV folds:",
    len(bad_fold_groups),
)

if bad_fold_groups:

    bad = dev[
        dev["audio_sha256"].isin(
            bad_fold_groups
        )
    ].sort_values(
        ["audio_sha256", "corpus", "cv_fold"]
    )

    bad.to_csv(
        OUT / "POOLED_DEV_CROSS_FOLD_DUPLICATES.csv",
        index=False,
    )

    raise RuntimeError(
        "Duplicate audio hashes cross pooled CV folds."
    )

# ------------------------------------------------------------
# Save evidence
# ------------------------------------------------------------

all_df.to_csv(
    OUT / "pooled_all_rows_with_audio_sha256.csv",
    index=False,
)

within_df.to_csv(
    OUT / "within_corpus_dev_test_hash_audit.csv",
    index=False,
)

cross_df.to_csv(
    OUT / "cross_corpus_dev_test_hash_audit.csv",
    index=False,
)

summary = {
    "stage": 103,
    "status": "PASS",
    "total_n": int(len(all_df)),
    "pooled_dev_n": int(len(dev)),
    "pooled_test_n": int(len(test)),
    "expected_dev_n": 5660,
    "expected_test_n": 1000,
    "unique_audio_hashes": int(
        all_df["audio_sha256"].nunique()
    ),
    "global_dev_test_hash_overlap": 0,
    "pooled_dev_duplicate_hash_groups_crossing_cv_folds": 0,
    "corpus_counts": {
        corpus: {
            "dev": int(
                (
                    (all_df["corpus"] == corpus)
                    & (all_df["outer_role"] == "dev")
                ).sum()
            ),
            "test": int(
                (
                    (all_df["corpus"] == corpus)
                    & (all_df["outer_role"] == "test")
                ).sum()
            ),
        }
        for corpus in CORPORA
    },
}

with open(
    OUT / "STAGE103_COMPLETE.json",
    "w",
) as f:
    json.dump(
        summary,
        f,
        indent=2,
    )

print("\n" + "=" * 105)
print("STAGE 103 COMPLETE — PASS")
print("=" * 105)

print(json.dumps(summary, indent=2))

print(
    "\nSAFE TO PROCEED TO POOLED CATBOOST "
    "DEVELOPMENT-ONLY MODEL SELECTION."
)
