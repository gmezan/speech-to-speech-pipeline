"""Create the single-speaker QuEsT training set and pinned MMS-VITS base."""

import argparse
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

from datasets import Audio, load_dataset
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from huggingface_hub.errors import RemoteEntryNotFoundError

from run_collao_experiments import TTS_REVISION
from train_mms_collao import training_text

BASE_TTS = "facebook/mms-tts-quz"
CONVERTER = Path(__file__).resolve().parents[1] / "tts/finetune_hf_vits/convert_original_discriminator_checkpoint.py"


def prepare_voice(quest, golden, output):
    train = load_dataset(str(quest), split="train").cast_column("audio_quz", Audio(decode=False))
    dev = load_dataset(str(golden), split="validation").select_columns(["text_quz"])
    dev_texts = {training_text(row["text_quz"], "quest") for row in dev}
    metadata = train.select_columns(["id", "speaker_quz", "text_quz"])
    candidates = [(index, row) for index, row in enumerate(metadata)
                  if training_text(row["text_quz"], "quest") not in dev_texts]
    counts = Counter(row["speaker_quz"] for _, row in candidates)
    if not counts:
        raise ValueError("No eligible QuEsT speaker remains")
    speaker = min(counts, key=lambda voice: (-counts[voice], voice))
    indices = [index for index, row in candidates if row["speaker_quz"] == speaker]
    selected = train.select(indices).map(lambda text: {"text_quz": training_text(text, "quest")},
                                        input_columns=["text_quz"])
    data = output / "voice-data"
    data.mkdir(parents=True)
    parquet = data / "train.parquet"
    selected.to_parquet(parquet)
    with parquet.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "source": json.loads((quest / "prepare_report.json").read_text(encoding="utf-8")),
        "speaker": speaker, "clips_prepared": len(indices), "source_ids": selected["id"][:],
        "excluded_for_golden_validation_text_overlap": len(train) - len(candidates),
        "dataset_sha256": digest,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quest", type=Path, required=True)
    parser.add_argument("--golden", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    report = prepare_voice(args.quest, args.golden, args.output_dir)
    discriminator_repo = "facebook/mms-tts"
    discriminator_revision = HfApi().model_info(discriminator_repo).sha
    try:
        discriminator = hf_hub_download(discriminator_repo, "full_models/quz/D_100000.pth",
                                        revision=discriminator_revision)
        discriminator_args = ["--checkpoint_path", discriminator]
        initialization = "pretrained"
    except RemoteEntryNotFoundError:
        discriminator_args = ["--initialize_discriminator"]
        initialization = "random_seed_42"
        print("QuEsT VITS will use a freshly initialized discriminator with seed 42.", flush=True)
    base = snapshot_download(BASE_TTS, revision=TTS_REVISION,
                             allow_patterns=["*.json", "*.safetensors", "pytorch_model.bin"])
    subprocess.run([sys.executable, str(CONVERTER), *discriminator_args,
                    "--generator_checkpoint_path", base,
                    "--pytorch_dump_folder_path", str(args.output_dir / "base")], check=True)
    report.update({"generator": BASE_TTS, "generator_revision": TTS_REVISION,
                   "discriminator": discriminator_repo, "discriminator_revision": discriminator_revision,
                   "discriminator_initialization": initialization})
    (args.output_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
