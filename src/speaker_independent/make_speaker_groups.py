#!/usr/bin/env python3
"""Step 0 - speaker/group id for every recording, recovered from the corpus file names.

  KEDAS  actor-<n>__<spk>-<g>-<grp>-E<emo>-<sent>   speaker = <spk>; sentence 1/2 within emotion;
         text = emotion + sentence (every speaker reads the same two sentences per emotion)
  YSED   <emo letter><code>-<p2>-<p3>-<p4>-<spk>     speaker = last field; text code = <p2>
  ERD-MA Emotion_Gender_Age_UserID_SampleNumber      speaker = gender + age + user id
         (Ouali & El Garouani, 2025, Data in Brief); unparseable names share one group per tag
  SAUDI  <Emotion>-<clip>-<emo code>[-f]             group = emotion + clip (no speaker ids released)

Also reports how many locked-test recordings of the original recording-level split share a speaker/group
with its development set.

Duplicate audit: recordings whose 88 descriptors are identical (rounded to 6 decimals) are grouped across all
four corpora. Within one corpus and one label, the first recording (by sample key) is kept and the copies are
excluded; if a set spans corpora or labels, every copy is excluded. The excluded recordings are listed in
excluded_recordings.csv and dropped by common.load_data in every later step.

Outputs: results/speaker_groups/group_manifest.csv, group_report.txt, excluded_recordings.csv
"""
import argparse
import re
from pathlib import Path

import pandas as pd

from common import CORPORA, EMOTIONS, EXCLUDED, FEATURE_FILES, GROUP_DIR, GROUP_MANIFEST, feature_names

KEDAS_E = {1: "Angry", 2: "Sad", 4: "Happy", 5: "Neutral"}
YSED_E = {"a": "Angry", "h": "Happy", "n": "Neutral", "s": "Sad"}
LOG = []


def log(msg=""):
    print(msg)
    LOG.append(str(msg))


def load_ids(root, corpus):
    path = root / FEATURE_FILES[corpus]
    head = pd.read_csv(path, nrows=0).columns.tolist()
    key = "sample_key" if "sample_key" in head else "sample_id"
    df = pd.read_csv(path, usecols=[key, "original_id", "emotion", "outer_split"], dtype=str)
    df = df.rename(columns={key: "sample_key"})
    df["corpus"] = corpus
    df["original_split"] = df.pop("outer_split").str.strip().str.lower().map(
        lambda s: "dev" if s.startswith("dev") else ("test" if s.startswith("test") else None))
    df["emotion"] = df["emotion"].str.strip().str.capitalize()
    if df.original_split.isna().any() or set(df.emotion) - set(EMOTIONS) or df.sample_key.duplicated().any():
        raise RuntimeError(f"{corpus}: unexpected split values, emotions or duplicated keys")
    return df


def fail_unparsed(corpus, df, bad):
    raise RuntimeError(f"{corpus}: unparsed ids:\n" + df.loc[bad, "original_id"].head(10).to_string())


def parse_kedas(df):
    rx = re.compile(r"^actor-(\d+)__(\d+)-([fm])-(\d+)-E(\d)-0?(\d)$", re.I)
    m = df["original_id"].str.replace(r"\s+", "", regex=True).str.extract(rx)
    if m.isna().any(axis=1).any():
        fail_unparsed("KEDAS", df, m.isna().any(axis=1))
    if (m[0].astype(int) != m[1].astype(int)).any() or (m[4].astype(int).map(KEDAS_E) != df.emotion).any():
        raise RuntimeError("KEDAS: actor/speaker code or emotion code inconsistent")
    df["group_id"] = "KEDAS_spk" + m[1].astype(int).astype(str).str.zfill(3)
    df["gender"] = m[2].str.lower()
    df["kedas_sentence"] = m[5].astype(int)
    df["text_id"] = "KEDAS_E" + m[4] + "_s" + m[5].astype(int).astype(str)
    per = df.groupby("group_id").size()
    if df.duplicated(["group_id", "emotion", "kedas_sentence"]).any():
        raise RuntimeError("KEDAS: duplicated speaker x emotion x sentence")
    log(f"KEDAS: {per.size} speakers; recordings per speaker {per.value_counts().to_dict()}")
    return df


def parse_ysed(df):
    m = df["original_id"].str.extract(re.compile(r"^([a-z])(\d)-(\d+)-(\d+)-(\d+)-(\d+)$"))
    if m.isna().any(axis=1).any():
        fail_unparsed("YSED", df, m.isna().any(axis=1))
    if (m[0].map(YSED_E) != df.emotion).any():
        raise RuntimeError("YSED: emotion letter does not match label")
    df["group_id"] = "YSED_spk" + m[5].astype(int).astype(str).str.zfill(2)
    df["text_id"] = "YSED_p2_" + m[2].astype(int).astype(str)
    log("YSED: position-2 code x emotion (a text code crossed with emotion carries no label information)")
    log(pd.crosstab(df["text_id"], df["emotion"]).to_string())
    per = df.groupby("group_id").size()
    log(f"YSED: {per.size} speakers; recordings per speaker min/median/max {per.min()}/{int(per.median())}/{per.max()}")
    return df


def parse_erdma(df):
    def group(oid):
        p = oid.split("_")
        if len(p) >= 5 and p[1] in {"female", "fmale", "male"} and p[2].isdigit() and p[3].isdigit():
            g = "female" if p[1] == "fmale" else p[1]
            return f"ERDMA_{g}_age{int(p[2])}_u{int(p[3])}"
        tag = re.sub(r"\d+$", "", p[1]) if len(p) > 1 else "x"
        return f"ERDMA_misc_{tag or 'x'}"

    df["group_id"] = df["original_id"].map(group)
    spk = df.loc[~df.group_id.str.contains("_misc_"), "group_id"]
    log(f"ERDMA: {spk.nunique()} speakers (gender + age + user id); "
        f"misc groups {df.loc[df.group_id.str.contains('_misc_'), 'group_id'].value_counts().to_dict()}")
    emo = df.groupby("group_id").emotion.nunique().value_counts().sort_index().to_dict()
    log(f"ERDMA: groups by number of emotions expressed {emo}")
    return df


def parse_saudi(df):
    m = df["original_id"].str.extract(re.compile(r"^(Angry|Happy|Neutral|Sad)-(\d+)-(\d+)(-[A-Za-z]*)?$"))
    if m[[0, 1, 2]].isna().any(axis=1).any():
        fail_unparsed("SAUDI", df, m[[0, 1, 2]].isna().any(axis=1))
    if (m[0] != df.emotion).any():
        raise RuntimeError("SAUDI: emotion prefix does not match label")
    df["group_id"] = "SAUDI_" + m[0] + "_clip" + m[1].astype(int).astype(str).str.zfill(2)
    log(f"SAUDI: {df.group_id.nunique()} clip groups (no speaker ids released)")
    return df


PARSERS = {"KEDAS": parse_kedas, "YSED": parse_ysed, "ERDMA": parse_erdma, "SAUDI": parse_saudi}


def duplicate_audit(root, man):
    feats = feature_names(root)
    parts = []
    for corpus in CORPORA:
        df = pd.read_csv(root / FEATURE_FILES[corpus])
        key = "sample_key" if "sample_key" in df.columns else "sample_id"
        df = df[[key] + feats].rename(columns={key: "sample_key"})
        df["sample_key"] = df.sample_key.astype(str)
        parts.append(man[man.corpus == corpus].merge(df, on="sample_key", how="left"))
    d = pd.concat(parts, ignore_index=True)
    d["vector"] = d[feats].round(6).astype(str).agg("|".join, axis=1)
    dup = d[d.duplicated("vector", keep=False)].sort_values(["vector", "corpus", "sample_key"])
    rows = []
    for _, g in dup.groupby("vector", sort=False):
        mixed = g.corpus.nunique() > 1 or g.emotion.nunique() > 1
        reason = ("copies across corpora" if g.corpus.nunique() > 1 else "copies with different labels") if mixed \
            else "exact copy"
        drop = g if mixed else g.iloc[1:]
        kept = "" if mixed else g.sample_key.iloc[0]
        for r in drop.itertuples():
            rows.append(dict(corpus=r.corpus, sample_key=r.sample_key, original_id=r.original_id, emotion=r.emotion,
                             group_id=r.group_id, original_split=r.original_split, reason=reason,
                             kept_sample_key=kept, set_size=len(g), set_groups=g.group_id.nunique(),
                             set_splits=g.original_split.nunique()))
    ex = pd.DataFrame(rows, columns=["corpus", "sample_key", "original_id", "emotion", "group_id", "original_split",
                                     "reason", "kept_sample_key", "set_size", "set_groups", "set_splits"])
    ex.to_csv(root / EXCLUDED, index=False)
    log("")
    log("Duplicate audit (identical 88-descriptor vectors, rounded to 6 decimals):")
    for corpus in CORPORA:
        g = dup[dup.corpus == corpus]
        sets = g.vector.nunique()
        e = ex[ex.corpus == corpus]
        spans_group = int(g.groupby("vector").group_id.nunique().gt(1).sum()) if sets else 0
        spans_split = int(g.groupby("vector").original_split.nunique().gt(1).sum()) if sets else 0
        log(f"{corpus}: {sets} duplicate sets ({len(g)} recordings); excluded {len(e)}; sets spanning speaker groups "
            f"{spans_group}; sets spanning the original development/locked-test split {spans_split}")
    cross = dup.groupby("vector").corpus.nunique().gt(1).sum()
    conflict = dup.groupby("vector").emotion.nunique().gt(1).sum()
    log(f"Sets across corpora: {cross}; sets with conflicting labels: {conflict}; "
        f"recordings excluded in total: {len(ex)} of {len(man)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    root = Path(ap.parse_args().root).resolve()
    (root / GROUP_DIR).mkdir(parents=True, exist_ok=True)
    parts = []
    for corpus in CORPORA:
        df = PARSERS[corpus](load_ids(root, corpus))
        dev = df[df.original_split == "dev"]
        test = df[df.original_split == "test"]
        shared = test.group_id.isin(set(dev.group_id))
        log(f"{corpus}: original recording-level split - {shared.sum()}/{len(test)} locked-test recordings "
            f"({100 * shared.mean():.1f}%) share a speaker/group with development")
        if "text_id" in df and df.text_id.notna().all():
            text = test.text_id.isin(set(dev.text_id))
            both = shared & text
            log(f"{corpus}: original recording-level split - {text.sum()}/{len(test)} ({100 * text.mean():.1f}%) "
                f"share a sentence/text with development; {both.sum()}/{len(test)} ({100 * both.mean():.1f}%) share "
                f"both a speaker and a sentence/text with development")
        parts.append(df)
    man = pd.concat(parts, ignore_index=True).reindex(
        columns=["corpus", "sample_key", "original_id", "emotion", "group_id", "original_split", "kedas_sentence",
                 "text_id", "gender"])
    man.to_csv(root / GROUP_MANIFEST, index=False)
    duplicate_audit(root, man)
    (root / GROUP_DIR / "group_report.txt").write_text("\n".join(LOG) + "\n")
    log(f"Wrote {root / GROUP_MANIFEST} ({len(man)} recordings)")


if __name__ == "__main__":
    main()
