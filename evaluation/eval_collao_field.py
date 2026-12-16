"""Compare matched quiet and real-noise recordings for a recognizer."""

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from eval_stt import SAMPLING_RATE, decode_audio, load_recognizer, write_report
from run_collao_experiments import MMS, MMS_REVISION, WHISPER_REVISION
from run_mms_ablation import paired_cer


def read_pairs(manifest):
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    columns = ("id", "speaker_quz", "text_quz", "quiet_wav", "noise_wav")
    if not rows or any(not all(row.get(column, "").strip() for column in columns) for row in rows):
        raise ValueError(f"The manifest must contain nonempty values for {', '.join(columns)}")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Pair IDs must be unique.")
    for row in rows:
        quiet, noise = ((manifest.parent / row[f"{condition}_wav"]).resolve(strict=True)
                        for condition in ("quiet", "noise"))
        if quiet.samefile(noise):
            raise ValueError(f"Reuse of a WAV for both conditions in {row['id']}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model", choices=("mms", "whisper", "omni"), required=True)
    parser.add_argument("--adapter", type=Path, help="Selected QuEsT adapter for the MMS model")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.adapter and args.model != "mms":
        parser.error("--adapter is valid for MMS")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable.")
    pairs = read_pairs(args.manifest)
    device = "cuda"
    if args.model == "omni":
        from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline

        model, revision = "omniASR_LLM_1B_v2", None
        asr = ASRInferencePipeline(model_card=model, device=device, dtype=torch.bfloat16)

        def recognize(audio):
            return asr.transcribe([{"waveform": torch.from_numpy(audio), "sample_rate": SAMPLING_RATE}],
                                  lang=["quz_Latn"], batch_size=1)[0]
    elif args.adapter:
        from transformers import AutoProcessor, Wav2Vec2ForCTC
        from train_mms_collao import load_trained_adapter

        model, revision = MMS, MMS_REVISION
        processor = AutoProcessor.from_pretrained(model, revision=revision, target_lang="quz")
        asr = Wav2Vec2ForCTC.from_pretrained(model, revision=revision, use_safetensors=True).to(device).eval()
        asr.load_adapter("quz", revision=revision, use_safetensors=True)
        load_trained_adapter(asr, args.adapter)

        @torch.inference_mode()
        def recognize(audio):
            inputs = processor(audio, sampling_rate=SAMPLING_RATE, return_tensors="pt",
                               return_attention_mask=True).to(device)
            return processor.batch_decode(asr(**inputs).logits.argmax(dim=-1).cpu())[0]
    else:
        model, revision = (MMS, MMS_REVISION) if args.model == "mms" else ("gmezan/whisper-quechua", WHISPER_REVISION)
        recognize = load_recognizer(SimpleNamespace(model=model, revision=revision,
                                     mms_language="quz" if args.model == "mms" else None,
                                     language="spanish", task="transcribe"), device)
    args.output_dir.mkdir(parents=True)
    for condition in ("quiet", "noise"):
        rows = []
        for pair in pairs:
            path = args.manifest.parent / pair[f"{condition}_wav"]
            audio = decode_audio({"path": str(path)})
            if not len(audio):
                raise ValueError(f"Empty recording: {path}")
            torch.cuda.synchronize()
            started = time.perf_counter()
            transcription = recognize(audio)
            torch.cuda.synchronize()
            rows.append({"id": pair["id"], "speaker": pair["speaker_quz"], "reference": pair["text_quz"],
                         "transcription": transcription, "audio_seconds": len(audio) / SAMPLING_RATE,
                         "inference_seconds": time.perf_counter() - started})
        write_report(SimpleNamespace(output_dir=args.output_dir / condition, model=model, revision=revision,
                                      condition=condition, adapter=str(args.adapter) if args.adapter else None,
                                      manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest()),
                     torch.cuda.get_device_name(0), rows)
    score = paired_cer(args.output_dir / "quiet/predictions.csv", args.output_dir / "noise/predictions.csv")
    (args.output_dir / "paired-cer.json").write_text(json.dumps(score, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
