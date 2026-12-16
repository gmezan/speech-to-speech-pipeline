"""Run the repository's VITS training recipe with a saved, local configuration."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer

TRAINER = Path(__file__).resolve().parents[1] / "tts/finetune_hf_vits/run_vits_finetuning.py"


def training_config(prepared, output, epochs, seed, smoke):
    return {
        "project_name": "collao-quest-vits",
        "model_name_or_path": str(prepared / "base"),
        "dataset_name": str(prepared / "voice-data"),
        "train_split_name": "train",
        "audio_column_name": "audio_quz",
        "text_column_name": "text_quz",
        "full_generation_sample_text": "Achikyaqta parayta qallarimun.",
        "min_duration_in_seconds": 1.0,
        "max_duration_in_seconds": 12.0,
        "max_tokens_length": 500,
        "output_dir": str(output / "model"),
        "do_train": True,
        "do_eval": False,
        "num_train_epochs": epochs,
        "per_device_train_batch_size": 2,
        "learning_rate": 2e-5,
        "adam_beta1": 0.8,
        "adam_beta2": 0.99,
        "do_step_schedule_per_epoch": True,
        "weight_disc": 3,
        "weight_fmaps": 1,
        "weight_gen": 1,
        "weight_kl": 1.5,
        "weight_duration": 1,
        "weight_mel": 35,
        "fp16": False,
        "bf16": False,
        "report_to": ["tensorboard"],
        "logging_steps": 1 if smoke else 10,
        "save_steps": 200,
        "save_total_limit": 1,
        "seed": seed,
        "push_to_hub": False,
        **({"max_steps": 1} if smoke else {}),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("VITS training requires CUDA for this run.")
    prepared, output = args.prepared.resolve(), args.output_dir.resolve()
    tokenizer = AutoTokenizer.from_pretrained(prepared / "base")
    if getattr(tokenizer, "is_uroman", False):
        raise ValueError("This recipe requires the original quz tokenizer without romanization.")
    output.mkdir(parents=True, exist_ok=True)
    config = training_config(prepared, output, args.epochs, args.seed, args.smoke)
    config_path = output / "training-config.json"
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    subprocess.run([sys.executable, "-u", str(TRAINER), str(config_path)], check=True)
    model = output / "model"
    if not any(model.glob("*.safetensors")):
        raise RuntimeError(f"VITS weights were not exported to {model}")
    (output / "metrics.json").write_text(json.dumps({
        "model": "MMS-TTS VITS quz", "requested_epochs": args.epochs, "seed": args.seed,
        "smoke": args.smoke, "training_loss": "model/logs (TensorBoard)", "device": torch.cuda.get_device_name(0),
        "checkpoint": str(model),
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
