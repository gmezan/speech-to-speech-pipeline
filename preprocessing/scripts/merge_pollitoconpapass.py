import argparse
import os

from datasets import Audio, DatasetDict, Features, Value, concatenate_datasets, load_dataset
from dotenv import load_dotenv

load_dotenv()

HF_USERNAME = os.environ.get("HF_USERNAME", "gmezan")
DEFAULT_SOURCE_DATASET = "pollitoconpapass/cuzco-quechua-translation-spanish"
DEFAULT_TARGET_DATASET = f"{HF_USERNAME}/quechua-spanish-parallel"
DEFAULT_SOURCE_VALUE = DEFAULT_SOURCE_DATASET
SAMPLING_RATE = 16000

# This source dataset recycles a meaningful chunk of JW300 religious text (same
# upstream as americasnlp2024/jw300, already in the target dataset) mixed in with
# real new general-domain content (Cusco history/culture/academic text). These
# markers catch the JW300-sourced rows so they don't get re-added under a
# different source label.
JW_MARKERS = ["jehov", "jw.org", "watch tower", "watchtower"]

SCHEMA = Features(
    {
        "id": Value("string"),
        "text_quz": Value("string"),
        "audio_quz": Audio(sampling_rate=SAMPLING_RATE),
        "text_spa": Value("string"),
        "audio_spa": Audio(sampling_rate=SAMPLING_RATE),
        "speaker_quz": Value("string"),
        "speaker_spa": Value("string"),
        "source": Value("string"),
    }
)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            f"Merge genuinely new, general-domain rows from {DEFAULT_SOURCE_DATASET} "
            f"into {DEFAULT_TARGET_DATASET}. Filters out JW300-marked rows, then "
            "dedupes the rest against the target dataset's existing (text_quz, "
            "text_spa) content, so only rows that are both non-religious and not "
            "already present get added. Pushes to the target's 'train' split only -- "
            "run preprocessing/scripts/assign_splits.py afterward to re-derive "
            "train/validation/test across the combined data."
        )
    )
    parser.add_argument("--source-dataset", default=DEFAULT_SOURCE_DATASET)
    parser.add_argument("--target-dataset", default=DEFAULT_TARGET_DATASET)
    parser.add_argument("--source-value", default=DEFAULT_SOURCE_VALUE, help="Value to tag merged rows' source column with")
    parser.add_argument("--private", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Report counts only, don't push")
    return parser.parse_args()


def normalize(text):
    return (text or "").strip().lower()


def is_jw_marked(example):
    text = f"{example.get('spa', '')} {example.get('quz', '')}".lower()
    return any(marker in text for marker in JW_MARKERS)


def main():
    args = parse_args()

    print(f"1. Loading source dataset ({args.source_dataset}, all splits)...")
    source = load_dataset(args.source_dataset)
    source_all = concatenate_datasets([source[s] for s in source])
    print(f"   {len(source_all)} total rows across splits {list(source.keys())}")

    print("2. Filtering out JW300-marked rows...")
    before = len(source_all)
    source_all = source_all.filter(lambda ex: not is_jw_marked(ex))
    print(f"   {before - len(source_all)} JW-marked rows dropped, {len(source_all)} remain")

    print(f"3. Loading target dataset ({args.target_dataset}, text columns only) to dedupe against...")
    target = load_dataset(args.target_dataset)
    existing_pairs = set()
    max_idx = -1
    for split in target:
        text_only = target[split].select_columns(["id", "text_quz", "text_spa"])
        for row in text_only:
            existing_pairs.add((normalize(row["text_quz"]), normalize(row["text_spa"])))
            max_idx = max(max_idx, int(row["id"].split("-")[1]))
    print(f"   {len(existing_pairs)} existing (quz, spa) pairs loaded; next id starts at quz-{max_idx + 1:06d}")

    print("4. Deduplicating remaining rows against the existing corpus...")
    before = len(source_all)
    seen_in_source = set()

    def is_new(example):
        key = (normalize(example["quz"]), normalize(example["spa"]))
        if key in existing_pairs or key in seen_in_source:
            return False
        seen_in_source.add(key)
        return True

    source_all = source_all.filter(is_new)
    print(f"   {before - len(source_all)} duplicate/already-present rows dropped, {len(source_all)} genuinely new rows remain")

    if args.dry_run:
        print("\nDry run -- not pushing. Re-run without --dry-run to merge these rows in.")
        return

    if len(source_all) == 0:
        print("\nNothing new to add -- not pushing.")
        return

    print("5. Mapping new rows onto the parallel schema...")
    start_idx = max_idx + 1

    def to_row(example, idx):
        return {
            "id": f"quz-{start_idx + idx:06d}",
            "text_quz": example["quz"],
            "audio_quz": None,
            "text_spa": example["spa"],
            "audio_spa": None,
            "speaker_quz": None,
            "speaker_spa": None,
            "source": args.source_value,
        }

    new_rows = source_all.map(to_row, with_indices=True, remove_columns=source_all.column_names, features=SCHEMA)

    print(f"6. Recombining all existing splits + new rows into one pool and pushing...")
    # assign_splits.py re-derives train/validation/test from scratch, reading only
    # --split train as the full input pool -- if we only appended new_rows onto the
    # existing "train" split here, re-running assign_splits.py next would silently
    # drop every row currently in "validation"/"test" (they'd never be read). So
    # recombine everything (old train + old validation + old test + new rows) into a
    # single "train" split now, same as the original bootstrap scripts push -- the
    # next assign_splits.py run re-derives a correct 3-way split from the full pool.
    all_existing = concatenate_datasets(
        [target[s].cast_column("audio_quz", Audio(decode=False)).cast_column("audio_spa", Audio(decode=False)) for s in target]
    )
    new_rows = new_rows.cast_column("audio_quz", Audio(decode=False)).cast_column("audio_spa", Audio(decode=False))
    combined = concatenate_datasets([all_existing, new_rows])
    DatasetDict({"train": combined}).push_to_hub(args.target_dataset, private=args.private)

    print(f"Done! Pushed {len(combined)} total rows ({len(new_rows)} new) to {args.target_dataset}'s train split.")
    print("Run preprocessing/scripts/assign_splits.py next to re-derive train/validation/test from the full pool.")


if __name__ == "__main__":
    main()
