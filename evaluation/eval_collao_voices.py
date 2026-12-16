import argparse
import csv
import json
import random
import time
from pathlib import Path
from types import SimpleNamespace

import jiwer
import librosa
import numpy as np
import soundfile as sf
import torch
from datasets import Audio, load_dataset

from common import pick_device
from eval_stt import SAMPLING_RATE, decode_audio, load_recognizer, normalize_collao, report_metrics


MMS_ASR_REVISION = "3d33597edbdaaba14a8e858e2c8caa76e3cec0cd"


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Collao speech synthesis or inspect speech embeddings.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output-dir", type=Path, required=True)
    modes = parser.add_subparsers(dest="mode", required=True)

    tts = modes.add_parser("tts", help="Paired human/synthetic ASR scores and blinded listening set")
    tts.add_argument("--tts-model", default="facebook/mms-tts-quz")
    tts.add_argument("--tts-revision")
    tts.add_argument("--judge-model", default="facebook/mms-1b-all")
    tts.add_argument("--judge-revision", default=MMS_ASR_REVISION)
    tts.add_argument("--judge-language", default="quz", help="MMS adapter language. Use an empty value for Whisper.")
    tts.add_argument("--seed", type=int, default=42)

    embeddings = modes.add_parser("embeddings", help="Export XLS-R vectors and list acoustic neighbors")
    embeddings.add_argument("--model", default="facebook/wav2vec2-xls-r-300m")
    embeddings.add_argument("--revision")
    embeddings.add_argument("--asr-predictions", type=Path, help="Optionally add character edit counts for matching IDs")
    return parser.parse_args()


def load_rows(args):
    if args.limit is not None and args.limit < 1:
        raise ValueError("The sample limit must be positive")
    rows = load_dataset(args.dataset, split=args.split).select_columns(["id", "speaker_quz", "text_quz", "audio_quz"])
    rows = rows.cast_column("audio_quz", Audio(decode=False))
    if args.limit is not None:
        rows = rows.select(range(min(args.limit, len(rows))))
    if not len(rows):
        raise ValueError("The evaluation split is empty")
    return rows


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_summary(args, device, summary):
    settings = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    result = {"settings": settings, "device": device, **summary}
    (args.output_dir / "metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=True), flush=True)


def paired_scores(rows):
    scores = {}
    for condition in ("human", "synthetic"):
        condition_rows = [
            {"reference": row["reference"], "transcription": row[f"{condition}_transcription"],
             "audio_seconds": row[f"{condition}_seconds"], "inference_seconds": row[f"{condition}_asr_seconds"]}
            for row in rows
        ]
        scores[condition] = report_metrics(condition_rows)
    return scores


def run_tts(args, dataset, device):
    from transformers import AutoTokenizer, VitsModel

    tokenizer = AutoTokenizer.from_pretrained(args.tts_model, revision=args.tts_revision)
    model = VitsModel.from_pretrained(args.tts_model, revision=args.tts_revision).to(device).eval()
    rng = random.Random(args.seed)
    listening_dir = args.output_dir / "listening"
    listening_dir.mkdir(exist_ok=True)
    order = list(range(len(dataset)))
    rng.shuffle(order)
    rows, listening_key, form = [], [], []

    for index, row_index in enumerate(order, start=1):
        example = dataset[row_index]
        code = f"clip-{index:03d}"
        reference = example["text_quz"]
        torch.manual_seed(args.seed + row_index)
        inputs = tokenizer(reference, return_tensors="pt").to(device)
        with torch.inference_mode():
            synthetic = model(**inputs).waveform[0].float().cpu().numpy()
        if model.config.sampling_rate != SAMPLING_RATE:
            synthetic = librosa.resample(synthetic, orig_sr=model.config.sampling_rate, target_sr=SAMPLING_RATE)
        audio = {"human": decode_audio(example["audio_quz"]), "synthetic": synthetic}
        conditions = ["human", "synthetic"]
        rng.shuffle(conditions)
        files = {}
        for letter, condition in zip("AB", conditions):
            name = f"{code}-{letter}.wav"
            sf.write(listening_dir / name, audio[condition], SAMPLING_RATE, subtype="PCM_16")
            files[condition] = name
        rows.append({"id": example["id"], "speaker": example["speaker_quz"], "reference": reference})
        listening_key.append({"pair": code, "id": example["id"], **files})
        form.append({"pair": code, "reference_quz": reference, "audio_a": f"{code}-A.wav", "audio_b": f"{code}-B.wav",
                     "intelligibility_a_1_to_5": "", "intelligibility_b_1_to_5": "", "naturalness_a_1_to_5": "",
                     "naturalness_b_1_to_5": "", "notes": ""})
        print(f"Synthesized {index}/{len(dataset)}", flush=True)

    write_csv(listening_dir / "ratings.csv", form)
    write_csv(args.output_dir / "listening_key.csv", listening_key)
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    judge = load_recognizer(SimpleNamespace(model=args.judge_model, revision=args.judge_revision,
                                           mms_language=args.judge_language, language="spanish", task="transcribe"), device)
    for index, (row, key) in enumerate(zip(rows, listening_key), start=1):
        for condition in ("human", "synthetic"):
            audio = decode_audio({"path": str(listening_dir / key[condition])})
            start = time.perf_counter()
            row[f"{condition}_transcription"] = judge(audio)
            row[f"{condition}_asr_seconds"] = time.perf_counter() - start
            row[f"{condition}_seconds"] = len(audio) / SAMPLING_RATE
            row[f"{condition}_file"] = key[condition]
        print(f"Scored {index}/{len(rows)} pairs", flush=True)
    write_csv(args.output_dir / "predictions.csv", rows)
    write_summary(args, device, {
        "overall": paired_scores(rows),
        "speakers": {speaker: paired_scores([r for r in rows if r["speaker"] == speaker])
                     for speaker in dict.fromkeys(r["speaker"] for r in rows)},
    })


def read_asr_errors(path):
    if path is None:
        return {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return {row["id"]: (row["reference"], row["transcription"]) for row in csv.DictReader(stream)}


def run_embeddings(args, dataset, device):
    from transformers import AutoFeatureExtractor, Wav2Vec2Model

    extractor = AutoFeatureExtractor.from_pretrained(args.model, revision=args.revision)
    model = Wav2Vec2Model.from_pretrained(args.model, revision=args.revision).to(device).eval()
    asr_errors = read_asr_errors(args.asr_predictions)
    rows, vectors = [], []
    for index, example in enumerate(dataset, start=1):
        audio = decode_audio(example["audio_quz"])
        batch = extractor(audio, sampling_rate=SAMPLING_RATE, return_tensors="pt").to(device)
        with torch.inference_mode():
            pooled = model(**batch).last_hidden_state[0].float().mean(dim=0)
            vector = torch.nn.functional.normalize(pooled, dim=0).cpu().numpy()
        vectors.append(vector)
        ref = example["text_quz"]
        errors = asr_errors.get(example["id"])
        cer = ""
        if errors:
            if errors[0] != ref:
                raise ValueError(f"ASR text mismatch for sample {example['id']}")
            cer = round(100 * jiwer.cer(normalize_collao(ref), normalize_collao(errors[1])), 2)
        rows.append({"id": example["id"], "speaker": example["speaker_quz"], "reference": ref,
                     "audio_seconds": round(len(audio) / SAMPLING_RATE, 3),
                     "rms": round(float(np.sqrt(np.mean(audio ** 2))), 6),
                     "near_clipping_pct": round(100 * float(np.mean(np.abs(audio) >= 0.99)), 3),
                     "asr_cer_with_apostrophes_pct": cer})
        print(f"Embedded {index}/{len(dataset)}", flush=True)

    embeddings = np.stack(vectors)
    np.save(args.output_dir / "embeddings.npy", embeddings)
    if len(rows) > 1:
        for i, row in enumerate(rows):
            similarities = embeddings @ embeddings[i]
            similarities[i] = -np.inf
            neighbor = int(np.argmax(similarities))
            row["nearest_id"] = rows[neighbor]["id"]
            row["nearest_speaker"] = rows[neighbor]["speaker"]
            row["nearest_cosine"] = round(float(similarities[neighbor]), 5)
    write_csv(args.output_dir / "neighbors.csv", rows)
    write_summary(args, device, {"overall": {"n": len(rows), "embedding_dimensions": int(embeddings.shape[1])}})


def main():
    args = parse_args()
    device = pick_device()
    dataset = load_rows(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "tts":
        run_tts(args, dataset, device)
    else:
        run_embeddings(args, dataset, device)


if __name__ == "__main__":
    main()
