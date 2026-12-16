import argparse
import csv
import io
import json
import os
import time
import unicodedata
from pathlib import Path

import jiwer
import librosa
import numpy as np
import soundfile as sf
import torch
from datasets import Audio, load_dataset
from dotenv import load_dotenv

from common import compute_error_rates, pick_device

load_dotenv()

HF_USERNAME = os.environ.get("HF_USERNAME", "gmezan")
DEFAULT_DATASET = f"{HF_USERNAME}/quechua-spanish-parallel"
DEFAULT_SPLIT = "test"
DEFAULT_AUDIO_COLUMN = "audio_quz"
DEFAULT_TEXT_COLUMN = "text_quz"
DEFAULT_MODEL = f"{HF_USERNAME}/whisper-quechua"
SAMPLING_RATE = 16000


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a fine-tuned Whisper STT model with WER/CER. Loads the "
            "native 'test' split (see preprocessing/scripts/assign_splits.py) "
            "-- a fixed benchmark stt/main.py never trains or validates "
            "against, so this measures generalization, not memorized rows."
        )
    )
    parser.add_argument("--dataset", default=DEFAULT_DATASET, help="Raw HF dataset repo id (not the Whisper-ready one)")
    parser.add_argument("--split", default=DEFAULT_SPLIT)
    parser.add_argument("--audio-column", default=DEFAULT_AUDIO_COLUMN)
    parser.add_argument("--text-column", default=DEFAULT_TEXT_COLUMN)
    parser.add_argument("--model", default=DEFAULT_MODEL, help="STT model repo id to evaluate")
    parser.add_argument("--revision", help="Model commit, tag, or branch to load")
    parser.add_argument("--mms-language", help="Use MMS with this CTC language adapter, e.g. quz")
    parser.add_argument("--output-dir", type=Path, help="Write per-utterance predictions and metrics")
    parser.add_argument("--noise-snr-db", type=float, help="Add seeded white noise at this SNR to test robustness")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--language",
        default="spanish",
        help="Whisper decoder language anchor; must match what stt/ fine-tuned with",
    )
    parser.add_argument("--task", default="transcribe")
    parser.add_argument("--limit", type=int, default=None, help="Cap eval rows for a quick smoke test")
    return parser.parse_args()


def load_eval_split(args):
    dataset = load_dataset(args.dataset, split=args.split)
    dataset = dataset.cast_column(args.audio_column, Audio(decode=False))
    if args.limit:
        dataset = dataset.select(range(min(args.limit, len(dataset))))
    return dataset


def decode_audio(raw_audio):
    source = io.BytesIO(raw_audio["bytes"]) if raw_audio.get("bytes") else raw_audio["path"]
    array, sr = sf.read(source, dtype="float32")
    if array.ndim > 1:
        array = array.mean(axis=1)
    if sr != SAMPLING_RATE:
        array = librosa.resample(array, orig_sr=sr, target_sr=SAMPLING_RATE)
    return array


def add_white_noise(audio, snr_db, rng):
    if not np.isfinite(snr_db):
        raise ValueError("Noise SNR must be finite")
    noise = rng.standard_normal(len(audio), dtype=np.float32)
    signal_rms = np.sqrt(np.mean(audio ** 2))
    noise_rms = np.sqrt(np.mean(noise ** 2))
    noisy = audio + noise * (signal_rms / noise_rms) * 10 ** (-snr_db / 20)
    # Scale the mixture as a whole to preserve its SNR without clipping.
    return (noisy / max(1.0, float(np.max(np.abs(noisy))))).astype(np.float32)


def load_recognizer(args, device):
    from transformers import AutoProcessor, Wav2Vec2ForCTC, pipeline

    if args.mms_language:
        processor = AutoProcessor.from_pretrained(args.model, revision=args.revision, target_lang=args.mms_language)
        model = Wav2Vec2ForCTC.from_pretrained(args.model, revision=args.revision, use_safetensors=True)
        model.load_adapter(args.mms_language, revision=args.revision, use_safetensors=True)
        model.to(device).eval()

        def recognize(array):
            inputs = processor(array, sampling_rate=SAMPLING_RATE, return_tensors="pt").to(device)
            with torch.inference_mode():
                token_ids = model(**inputs).logits.argmax(dim=-1)
            return processor.batch_decode(token_ids.cpu())[0]

        return recognize

    asr = pipeline("automatic-speech-recognition", model=args.model, revision=args.revision, device=device)

    def recognize(array):
        return asr(
            {"array": array, "sampling_rate": SAMPLING_RATE},
            generate_kwargs={"language": args.language, "task": args.task},
        )["text"]

    return recognize


def normalize_collao(text):
    # Keep the apostrophe that marks glottalized consonants while ignoring sentence punctuation.
    text = unicodedata.normalize("NFC", text.casefold()).translate(str.maketrans("‘’ʼ", "'''"))
    return " ".join("".join(c for c in text if c == "'" or not unicodedata.category(c).startswith("P")).split())


def report_metrics(rows):
    refs = [row["reference"] for row in rows]
    hyps = [row["transcription"] for row in rows]
    wer, cer = compute_error_rates(refs, hyps)
    normalized_refs = [normalize_collao(text) for text in refs]
    normalized_hyps = [normalize_collao(text) for text in hyps]
    duration = sum(row["audio_seconds"] for row in rows)
    return {
        "n": len(rows),
        "wer_pct": round(100 * wer, 2),
        "cer_pct": round(100 * cer, 2),
        "wer_with_apostrophes_pct": round(100 * jiwer.wer(normalized_refs, normalized_hyps), 2),
        "cer_with_apostrophes_pct": round(100 * jiwer.cer(normalized_refs, normalized_hyps), 2),
        "audio_seconds": round(duration, 2),
        "real_time_factor": round(sum(row["inference_seconds"] for row in rows) / duration, 2) if duration else None,
    }


def write_report(args, device, rows):
    args.output_dir.mkdir(parents=True, exist_ok=True)
    settings = vars(args) | {"output_dir": str(args.output_dir), "device": device}
    by_speaker = {
        speaker: report_metrics([row for row in rows if row["speaker"] == speaker])
        for speaker in dict.fromkeys(row["speaker"] for row in rows)
    }
    with (args.output_dir / "metrics.json").open("w", encoding="utf-8") as stream:
        json.dump({"settings": settings, "overall": report_metrics(rows), "speakers": by_speaker}, stream, indent=2)
    with (args.output_dir / "predictions.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    device = pick_device()
    print(f"Device: {device}")

    print(f"1. Loading dataset ({args.dataset}, split={args.split})...")
    eval_dataset = load_eval_split(args)
    print(f"   {len(eval_dataset)} eval rows")

    print(f"2. Loading STT model ({args.model})...")
    recognize = load_recognizer(args, device)

    print("3. Transcribing eval set...")
    rows = []
    rng = np.random.default_rng(args.seed)
    speaker_column = args.audio_column.replace("audio_", "speaker_", 1)
    for example in eval_dataset:
        reference = example[args.text_column]
        if not reference or not reference.strip():
            continue
        array = decode_audio(example[args.audio_column])
        if args.noise_snr_db is not None:
            array = add_white_noise(array, args.noise_snr_db, rng)
        start = time.perf_counter()
        hypothesis = recognize(array)
        rows.append({
            "id": example.get("id", ""),
            "speaker": example.get(speaker_column) or "unknown",
            "reference": reference,
            "transcription": hypothesis,
            "audio_seconds": len(array) / SAMPLING_RATE,
            "inference_seconds": time.perf_counter() - start,
        })
        if args.output_dir:
            print(f"  {len(rows)}/{len(eval_dataset)}", flush=True)

    print("4. Computing WER/CER...")
    if not rows:
        raise ValueError("No audio examples with reference text were scored")
    wer, cer = compute_error_rates([row["reference"] for row in rows], [row["transcription"] for row in rows])

    print(f"\nModel:   {args.model}")
    print(f"Dataset: {args.dataset} (split={args.split}, {len(rows)} rows)")
    print(f"WER: {wer:.4f}")
    print(f"CER: {cer:.4f}")
    if args.output_dir:
        write_report(args, device, rows)
        print(f"Reports saved to {args.output_dir}")


if __name__ == "__main__":
    main()
