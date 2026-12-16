"""Score Omnilingual ASR under the same conditions as MMS-quz."""

import argparse
import time
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from eval_stt import SAMPLING_RATE, add_white_noise, decode_audio, write_report
from eval_collao_voices import load_rows

MODELS = ("omniASR_CTC_1B_v2", "omniASR_LLM_1B_v2", "omniASR_LLM_3B_v2")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline

    if not torch.cuda.is_available():
        raise SystemExit("Omnilingual ASR requires CUDA for this run.")
    dataset = load_rows(args)
    language = ["quz_Latn"] if "_LLM_" in args.model else None
    recognizer = ASRInferencePipeline(model_card=args.model, device="cuda", dtype=torch.bfloat16)
    for name, snr in (("clean", None), ("noise-15db", 15), ("noise-5db", 5)):
        rng = np.random.default_rng(42)
        rows = []
        for row in dataset:
            audio = decode_audio(row["audio_quz"])
            if snr is not None:
                audio = add_white_noise(audio, snr, rng)
            sample = {"waveform": torch.from_numpy(audio), "sample_rate": SAMPLING_RATE}
            torch.cuda.synchronize()
            start = time.perf_counter()
            (transcript,) = recognizer.transcribe([sample], lang=language, batch_size=1)
            torch.cuda.synchronize()
            rows.append({"id": row["id"], "speaker": row["speaker_quz"], "reference": row["text_quz"],
                         "transcription": transcript, "audio_seconds": len(audio) / SAMPLING_RATE,
                         "inference_seconds": time.perf_counter() - start})
        report_args = SimpleNamespace(**(vars(args) | {"output_dir": args.output_dir / name}),
                                      noise_seed=42, noise_snr_db=snr, language=language, dtype="bfloat16",
                                      omnilingual_asr=version("omnilingual-asr"), fairseq2=version("fairseq2"),
                                      torch=torch.__version__, torch_cuda=torch.version.cuda)
        write_report(report_args, torch.cuda.get_device_name(0), rows)
        print(f"{args.model} {name}: {len(rows)} clips", flush=True)


if __name__ == "__main__":
    main()
