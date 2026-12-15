import argparse
import os

import pandas as pd
from datasets import Audio, Dataset, DatasetDict, Features, Value
from dotenv import load_dotenv
from huggingface_hub import HfApi

load_dotenv()

DEFAULT_SOURCE_DIR = "../tmp/salida_preprocesamiento"
DEFAULT_TARGET_DATASET = "LosQuechuas/quechua-spanish-parallel-golden"
DEFAULT_SOURCE_VALUE = "LosQuechuas/diccionario_audios"
SAMPLING_RATE = 16000
SPLIT_NAMES = ("train", "validation", "test")

# See ../docs/dataset-schema.md -- same shape as gmezan/quechua-spanish-parallel, so
# every script that consumes that schema (eval_golden.py, etc.) works against this
# dataset unmodified.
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
            f"Rebuild {DEFAULT_TARGET_DATASET} from --source-dir's diccionario_audios.xlsx "
            "+ audio_16k/{quy,spa}/, REPLACING its contents entirely (not merging) with the "
            "full curated set including real audio, native train/validation/test splits "
            "(taken directly from the table's own 'split' column -- not recomputed), and "
            "this project's standard parallel-corpus schema."
        )
    )
    parser.add_argument("--source-dir", default=DEFAULT_SOURCE_DIR, help="Directory containing diccionario_audios.xlsx and audio_16k/")
    parser.add_argument("--target-dataset", default=DEFAULT_TARGET_DATASET)
    parser.add_argument("--source-value", default=DEFAULT_SOURCE_VALUE, help="Value to tag every row's source column with")
    parser.add_argument("--private", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Build and report row counts only, don't touch the Hub")
    return parser.parse_args()


def load_audio(path):
    with open(path, "rb") as f:
        return {"bytes": f.read(), "path": os.path.basename(path)}


def speaker_of(row):
    value = row.get("speaker")
    return None if pd.isna(value) else str(value)


def main():
    args = parse_args()

    table_path = os.path.join(args.source_dir, "diccionario_audios.xlsx")
    print(f"1. Loading table ({table_path})...")
    df = pd.read_excel(table_path)
    print(f"   {len(df)} rows, splits: {df['split'].value_counts().to_dict()}")

    unknown_splits = set(df["split"]) - set(SPLIT_NAMES)
    if unknown_splits:
        raise ValueError(f"Unexpected split value(s) in the table: {unknown_splits}")

    print("2. Loading audio and building rows per split...")
    splits = {}
    for name in SPLIT_NAMES:
        rows = df[df["split"] == name]
        records = [
            {
                "id": row["id"],
                "text_quz": row["texto_quy"],
                "audio_quz": load_audio(os.path.join(args.source_dir, "audio_16k", "quy", row["audio_mod_quy"])),
                "text_spa": row["texto_es"],
                "audio_spa": load_audio(os.path.join(args.source_dir, "audio_16k", "spa", row["audio_mod_es"])),
                # The table carries one speaker label per row (a recording block's
                # bilingual speaker reads both sides), so it fills both columns.
                "speaker_quz": speaker_of(row),
                "speaker_spa": speaker_of(row),
                "source": args.source_value,
            }
            for _, row in rows.iterrows()
        ]
        splits[name] = Dataset.from_list(records, features=SCHEMA)
        print(f"   {name}: {len(records)} rows")

    # Avoid decoding audio entirely -- just keep/move the original bytes untouched. Also
    # sidesteps this machine's torchcodec/ffmpeg ABI mismatch (see tts/README.md's
    # "Compatibility patches"), which only affects decoding, not encoding/storage.
    for name in SPLIT_NAMES:
        splits[name] = splits[name].cast_column("audio_quz", Audio(decode=False)).cast_column("audio_spa", Audio(decode=False))
    dataset = DatasetDict(splits)

    if args.dry_run:
        print("\nDry run -- not touching the Hub. Sample row (train[0], audio omitted):")
        text_cols = [c for c in dataset["train"].column_names if not c.startswith("audio_")]
        print(dataset["train"].select_columns(text_cols)[0])
        return

    print(f"3. Clearing existing content on {args.target_dataset}...")
    api = HfApi()
    for f in api.list_repo_files(args.target_dataset, repo_type="dataset"):
        if f == ".gitattributes":
            continue
        api.delete_file(f, args.target_dataset, repo_type="dataset", commit_message=f"Remove stale {f} before full golden dataset rebuild")
        print(f"   deleted {f}")

    print(f"4. Pushing rebuilt dataset to {args.target_dataset}...")
    dataset.push_to_hub(args.target_dataset, private=args.private)
    print("Done!")


if __name__ == "__main__":
    main()
