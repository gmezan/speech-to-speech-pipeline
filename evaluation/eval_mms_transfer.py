"""Evaluate a QuEsT MMS adapter on independent golden Collao speech."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

from datasets import Audio, load_dataset
from transformers import AutoProcessor, Wav2Vec2ForCTC

from common import pick_device
from eval_stt import report_metrics
from run_collao_experiments import GOLDEN, resolve_dataset
from run_mms_ablation import paired_cer
from train_mms_collao import LANGUAGE, MODEL, REVISION, evaluate, load_trained_adapter, training_text


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--training-dataset", type=Path, required=True, help="Prepared local QuEsT dataset")
    parser.add_argument("--dataset", default=GOLDEN, help="Golden Hub dataset ID or a local directory")
    parser.add_argument("--dataset-revision", help="Defaults to the pinned golden revision")
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--noise-snr-db", type=float, nargs="+", default=[], help="Also evaluate seeded white noise at these SNRs")
    parser.add_argument("--noise-seed", type=int, default=42)
    args = parser.parse_args()
    if not args.adapter.is_file() or not (args.training_dataset / "prepare_report.json").is_file():
        parser.error("Use the saved MMS adapter and prepared QuEsT training directory")
    if args.output_dir.exists():
        parser.error("Choose a new output directory")
    if any(not math.isfinite(snr) or not -30 <= snr <= 60 for snr in args.noise_snr_db):
        parser.error("Noise SNR values must be between -30 and 60 dB")
    return args


def read_predictions(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for column in ("audio_seconds", "inference_seconds"):
            row[column] = float(row[column])
    return rows


def summarize(source_path, unseen_ids):
    rows = read_predictions(source_path)
    unseen = [row for row in rows if row["id"] in unseen_ids]
    return {
        "overall": report_metrics(rows),
        "speakers": {speaker: report_metrics([r for r in rows if r["speaker"] == speaker])
                     for speaker in dict.fromkeys(r["speaker"] for r in rows)},
        "unseen_reference_texts": report_metrics(unseen) if unseen else None,
    }


def write_comparison(path, conditions):
    rows = []
    for name, condition in conditions.items():
        base, fitted = condition["baseline"], condition["adapted"]
        base_groups = {"overall": base["overall"], **base["speakers"]}
        fitted_groups = {"overall": fitted["overall"], **fitted["speakers"]}
        for group, reference in base_groups.items():
            candidate = fitted_groups[group]
            row = {"condition": name, "speaker": group, "n": reference["n"]}
            for key in ("wer_with_apostrophes_pct", "cer_with_apostrophes_pct"):
                row[f"baseline_{key}"] = reference[key]
                row[f"adapted_{key}"] = candidate[key]
                row[f"delta_{key}"] = round(candidate[key] - reference[key], 2)
            rows.append(row)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    dataset_path, revision = resolve_dataset(args)
    golden = load_dataset(dataset_path, split=args.split).select_columns(["id", "text_quz", "audio_quz", "speaker_quz"])
    golden = golden.cast_column("audio_quz", Audio(decode=False))
    if not len(golden) or len(set(golden["id"])) != len(golden):
        raise ValueError("The golden split is empty or has duplicate IDs")

    # All eligible QuEsT train references count as possible exposure, even if a label was excluded.
    train = load_dataset(str(args.training_dataset.resolve()), split="train").select_columns(["text_quz"])
    train_refs = {training_text(text, "quest") for text in train["text_quz"]}
    overlapping_ids = [row["id"] for row in golden.select_columns(["id", "text_quz"])
                       if training_text(row["text_quz"], "quest") in train_refs]
    unseen_ids = set(golden["id"]) - set(overlapping_ids)

    device = pick_device()
    print(f"Evaluating {len(golden)} golden clips on {device}", flush=True)
    processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION, target_lang=LANGUAGE)
    model = Wav2Vec2ForCTC.from_pretrained(MODEL, revision=REVISION, use_safetensors=True)
    model.load_adapter(LANGUAGE, revision=REVISION, use_safetensors=True)
    model.to(device).eval()

    conditions = {"clean": (None, args.output_dir)}
    conditions.update({f"noise-{snr:g}db": (snr, args.output_dir / f"noise-{snr:g}db") for snr in args.noise_snr_db})
    for _, directory in conditions.values():
        directory.mkdir(parents=True)
    for checkpoint in ("baseline", "adapted"):
        if checkpoint == "adapted":
            load_trained_adapter(model, args.adapter)
        for name, (snr, directory) in conditions.items():
            print(f"Scoring {checkpoint} MMS-quz on {name}", flush=True)
            evaluate(model, processor, golden, device, directory / f"{checkpoint}.csv", snr, args.noise_seed)

    results = {}
    for name, (snr, directory) in conditions.items():
        baseline, adapted = (directory / filename for filename in ("baseline.csv", "adapted.csv"))
        results[name] = {
            "noise_snr_db": snr,
            "baseline": summarize(baseline, unseen_ids), "adapted": summarize(adapted, unseen_ids),
            "paired_cer_with_apostrophes": paired_cer(baseline, adapted),
        }
    report = {
        "model": MODEL, "revision": REVISION, "language": LANGUAGE, "device": device,
        "adapter": str(args.adapter), "dataset": args.dataset, "dataset_revision": revision, "split": args.split,
        "adapter_sha256": hashlib.sha256(args.adapter.read_bytes()).hexdigest(), "noise_seed": args.noise_seed,
        "training_source": json.loads((args.training_dataset / "prepare_report.json").read_text(encoding="utf-8")),
        "reference_overlap_ids": overlapping_ids, **results["clean"], "conditions": results,
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    write_comparison(args.output_dir / "comparison.csv", results)
    print(f"Results saved to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
