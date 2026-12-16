import argparse
import json
import math
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path


GOLDEN = "LosQuechuas/quechua-spanish-parallel-golden"
GOLDEN_REVISION = "22f1b6fb4c89a25d838cf4e0cf3b79231b9b10fa"
MMS = "facebook/mms-1b-all"
MMS_REVISION = "3d33597edbdaaba14a8e858e2c8caa76e3cec0cd"
WHISPER_REVISION = "28533a7ef4ad551cb0f39e8e5f597fcd5dcf79c4"
SPANISH_WHISPER_REVISION = "973afd24965f72e36ca33b3055d56a652f456b4d"
TTS_REVISION = "c24fad4c936c65434b53c54239effbd34e5891aa"
XLSR_REVISION = "1a640f32ac3e39899438a2931f9924c02f080a54"
NLLB_FP16_REVISION = "0a3a1668e097881acd5e0d98a1fed548e8ba5fab"
NLLB_INT8_REVISION = "cadba47dda96962e2be58a8decbd8677b440465d"
EXPERIMENTS = ("stt", "robustness", "tts", "embeddings", "cascade")


def parse_args():
    parser = argparse.ArgumentParser(description="Run reproducible STT, TTS and embedding experiments for Collao.")
    parser.add_argument("--dataset", default=GOLDEN, help="Hub dataset ID or a local directory")
    parser.add_argument("--dataset-revision", help="Override the pinned golden revision or set a custom Hub revision")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--experiments", nargs="+", choices=EXPERIMENTS, default=list(EXPERIMENTS))
    parser.add_argument("--snr-db", nargs="+", type=float, default=[15, 5])
    parser.add_argument("--limit", type=int, help="Limit each run to N rows for a smoke test")
    parser.add_argument("--allow-cpu", action="store_true", help="Permit running without CUDA")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without downloads, GPU checks or writes")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if any(not math.isfinite(snr) or not -30 <= snr <= 60 for snr in args.snr_db):
        parser.error("Noise SNR values must be between -30 and 60 dB")
    return args


def build_plan(args, dataset, use_cuda):
    root = args.output_dir.resolve()
    here = Path(__file__).resolve().parent
    data_flags = ["--dataset", dataset, "--split", args.split]
    if args.limit is not None:
        data_flags += ["--limit", str(args.limit)]

    def job(name, script, flags, mode=None):
        cmd = [sys.executable, "-u", str(here / script), *data_flags, "--output-dir", str(root / name), *flags]
        if mode:
            cmd.append(mode)
        return name, cmd

    recognizers = {
        "whisper": ["--model", "gmezan/whisper-quechua", "--revision", WHISPER_REVISION],
        "mms": ["--model", MMS, "--revision", MMS_REVISION, "--mms-language", "quz"],
    }
    plan = []
    if "stt" in args.experiments or "robustness" in args.experiments:
        for name, flags in recognizers.items():
            plan.append(job(f"stt-{name}", "eval_stt.py", flags))
            if "robustness" in args.experiments:
                for snr in dict.fromkeys(args.snr_db):
                    plan.append(job(f"stt-{name}-noise-{snr:g}db", "eval_stt.py", flags + ["--noise-snr-db", str(snr)]))
    if "tts" in args.experiments:
        name, cmd = job("tts", "eval_collao_voices.py", [], "tts")
        plan.append((name, cmd + ["--tts-revision", TTS_REVISION]))
    if "embeddings" in args.experiments:
        name, cmd = job("embeddings", "eval_collao_voices.py", [], "embeddings")
        plan.append((name, cmd + ["--revision", XLSR_REVISION]))
    if "cascade" in args.experiments:
        backend_flags = (["--backend", "transformers", "--dtype", "float16", "--revision", NLLB_FP16_REVISION]
                         if use_cuda else ["--backend", "ct2", "--revision", NLLB_INT8_REVISION])
        plan.append(job("cascade", "eval_audio_translation.py", [
            "--model", "gmezan/nllb-1.3b-quechua-spanish", "--asr-revision", SPANISH_WHISPER_REVISION, *backend_flags,
        ]))
    return plan


def resolve_dataset(args):
    path = Path(args.dataset)
    if path.is_dir():
        if args.dataset_revision:
            raise ValueError("A local directory cannot be resolved to a Hub revision")
        return str(path.resolve()), None
    from huggingface_hub import HfApi, snapshot_download

    revision = args.dataset_revision or (GOLDEN_REVISION if args.dataset == GOLDEN else None)
    commit = HfApi().dataset_info(args.dataset, revision=revision).sha
    directory = snapshot_download(args.dataset, repo_type="dataset", revision=commit,
                                  allow_patterns=["README.md", "*.parquet", "**/*.parquet"])
    return directory, commit


def main():
    args = parse_args()
    if args.dry_run:
        print(json.dumps(dict(build_plan(args, args.dataset, not args.allow_cpu)), indent=2))
        return

    import torch
    from packaging.version import Version

    if "embeddings" in args.experiments and Version(torch.__version__) < Version("2.6"):
        raise SystemExit("The official XLS-R checkpoint uses .bin weights and requires PyTorch 2.6 or newer.")
    use_cuda = torch.cuda.is_available()
    if use_cuda:
        torch.zeros(1, device="cuda").sum().item()
    elif not args.allow_cpu:
        raise SystemExit("CUDA is unavailable. Install a CUDA-enabled PyTorch build or pass --allow-cpu.")
    dataset, revision = resolve_dataset(args)
    plan = build_plan(args, dataset, use_cuda)
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "dataset": args.dataset, "dataset_revision": revision, "split": args.split, "limit": args.limit,
        "device": torch.cuda.get_device_name(0) if use_cuda else "cpu", "torch_cuda": torch.version.cuda,
        "versions": {name: version(name) for name in ("torch", "transformers", "datasets", "sacrebleu", "jiwer")},
        "runs": {},
    }
    completed = set()
    for name, cmd in plan:
        if name == "embeddings" and "stt-mms" in completed:
            cmd += ["--asr-predictions", str(root / "stt-mms" / "predictions.csv")]
        print(f"\nRunning {name}", flush=True)
        result = subprocess.run(cmd, check=False)
        manifest["runs"][name] = {"returncode": result.returncode, "command": cmd}
        (root / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        if result.returncode == 0:
            completed.add(name)
    failed = [name for name, _ in plan if name not in completed]
    if failed:
        raise SystemExit(f"Jobs that failed: {', '.join(failed)}. Other results are in {root}")
    print(f"Results saved to {root}", flush=True)


if __name__ == "__main__":
    main()
