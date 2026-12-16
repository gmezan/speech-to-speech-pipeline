import argparse
import csv
import json
from pathlib import Path

import sacrebleu
from datasets import Audio, load_dataset
from transformers import pipeline

from common import compute_error_rates, pick_device
from eval_mt import DEFAULT_MAX_LENGTH, LANG_CODES, add_runtime_args, load_translator, normalize_text
from eval_stt import SAMPLING_RATE, decode_audio


def parse_args():
    parser = argparse.ArgumentParser(description="Compare Spanish reference text and ASR input for translation to Collao.")
    parser.add_argument("--dataset", required=True, help="Local dataset directory or Hub dataset ID")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--model", required=True, help="Translation checkpoint")
    parser.add_argument("--revision")
    parser.add_argument("--asr-model", default="openai/whisper-small")
    parser.add_argument("--asr-revision")
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument("--limit", type=int, help="Only use the first N rows for a smoke test")
    parser.add_argument("--output-dir", type=Path, required=True)
    add_runtime_args(parser)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    return args


def score(rows):
    references = [[normalize_text(row["text_quz"]) for row in rows]]
    wer, cer = compute_error_rates([row["text_spa"] for row in rows], [row["asr_spa"] for row in rows])
    scores = {"n": len(rows), "wer_spa": round(wer * 100, 2), "cer_spa": round(cer * 100, 2)}
    for field in ("translation_from_text", "translation_from_audio"):
        hypotheses = [normalize_text(row[field]) for row in rows]
        scores[f"chrf++_{field}"] = round(sacrebleu.corpus_chrf(hypotheses, references, word_order=2).score, 2)
    scores["chrf++_delta_audio_minus_text"] = round(
        scores["chrf++_translation_from_audio"] - scores["chrf++_translation_from_text"], 2
    )
    return scores


def main():
    args = parse_args()
    fields = ["id", "speaker_spa", "text_spa", "text_quz", "audio_spa"]
    dataset = load_dataset(args.dataset, split=args.split).select_columns(fields)
    dataset = dataset.cast_column("audio_spa", Audio(decode=False))
    if args.limit is not None:
        dataset = dataset.select(range(min(args.limit, len(dataset))))
    if not len(dataset):
        raise ValueError("The evaluation split is empty")

    device = pick_device()
    print(f"Transcribing {len(dataset)} Spanish recordings on {device}...", flush=True)
    asr = pipeline("automatic-speech-recognition", model=args.asr_model, revision=args.asr_revision, device=device)
    rows = []
    for example in dataset:
        raw_audio = example.pop("audio_spa")
        result = asr(
            {"array": decode_audio(raw_audio), "sampling_rate": SAMPLING_RATE},
            generate_kwargs={"language": "spanish", "task": "transcribe"},
        )
        rows.append({**example, "asr_spa": result["text"].strip()})
        print(f"  {len(rows)}/{len(dataset)}", flush=True)

    del asr
    translate, runtime = load_translator(args, device)
    print(f"Translating on {runtime}...", flush=True)
    for row in rows:
        row["translation_from_text"] = translate([row["text_spa"]], LANG_CODES["spa"], LANG_CODES["quz"])[0]
        row["translation_from_audio"] = (
            translate([row["asr_spa"]], LANG_CODES["spa"], LANG_CODES["quz"])[0] if row["asr_spa"] else ""
        )

    summary = {
        "settings": vars(args) | {"output_dir": str(args.output_dir)},
        "translation_runtime": runtime,
        "overall": score(rows),
        "speakers": {
            speaker: score([row for row in rows if row["speaker_spa"] == speaker])
            for speaker in dict.fromkeys(row["speaker_spa"] for row in rows)
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "predictions.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (args.output_dir / "metrics.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2)
    print(json.dumps(summary["overall"], indent=2))


if __name__ == "__main__":
    main()
