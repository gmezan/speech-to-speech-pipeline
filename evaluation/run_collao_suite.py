"""Run and register the Collao workstation experiment suite."""

import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import tarfile
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from run_collao_experiments import GOLDEN, GOLDEN_REVISION, MMS, MMS_REVISION, TTS_REVISION, WHISPER_REVISION, XLSR_REVISION

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = {"clean": None, "noise-15db": 15, "noise-5db": 5}
OMNI_MODELS = ("omniASR_CTC_1B_v2", "omniASR_LLM_1B_v2", "omniASR_LLM_3B_v2")
QUEST_REVISION = "5601b5ffd9b4e244db60bee4129d6d3c745da7fa"


@dataclass
class Job:
    name: str
    command: list[str]
    requires: tuple[str, ...] = ()
    result: str = "metrics.json"


def build_plan(args, golden):
    output, quest = args.output_dir, args.quest
    python = sys.executable
    omni_python = str(ROOT / ".venv-collao-omni/bin/python")
    tts_python = str(ROOT / ".venv-collao-tts/bin/python")
    jobs = []

    def add(name, script, *flags, requires=(), interpreter=python, result="metrics.json"):
        command = [interpreter, "-u", f"evaluation/{script}.py", "--output-dir", str(output / name),
                   *map(str, flags)]
        jobs.append(Job(name, command, requires, result))

    def setup(runtime):
        jobs.append(Job(f"setup-{runtime}", ["bash", "infra/setup_collao_runtime.sh", runtime], result=""))

    dev = ["--dataset", golden, "--split", "validation"]
    test = ["--dataset", golden, "--split", "validation" if args.smoke else "test"]
    limit = ["--limit", 2] if args.smoke else []
    if "stt" in args.tracks:
        for condition, snr in CONDITIONS.items():
            noise = ["--noise-snr-db", snr] if snr is not None else []
            for label, model, revision in (("mms", MMS, MMS_REVISION),
                                           ("whisper", "gmezan/whisper-quechua", WHISPER_REVISION)):
                language = ["--mms-language", "quz"] if label == "mms" else []
                add(f"stt-{label}-{condition}", "eval_stt", *test, *limit, *noise, *language,
                    "--model", model, "--revision", revision, "--seed", 42)
        settings = [(42, "1e-4")] if args.smoke else [(42, "1e-4"), (123, "1e-4"), (42, "3e-5")]
        for seed, rate in settings:
            train = f"stt-train-s{seed}-lr{rate}"
            epochs = 1 if args.smoke else args.stt_epochs
            budget = ["--save-best-at-epoch", 10] if epochs == 15 else []
            steps = ["--max-steps", 1] if args.smoke else []
            add(train, "train_mms_collao", "--dataset", quest, "--epochs", epochs, "--seed", seed,
                "--learning-rate", rate, "--label-policy", "quest", *budget, *steps)
            if args.smoke:
                continue
            checkpoints = {epochs: "adapter.quz.safetensors"}
            if budget:
                checkpoints[10] = "adapter-through-10.quz.safetensors"
            for through_epoch, filename in sorted(checkpoints.items()):
                checkpoint = output / train / filename
                label = f"s{seed}-lr{rate}-budget{through_epoch}"
                add(f"stt-quest-test-{label}", "train_mms_collao", "--dataset", quest,
                    "--eval-adapter", checkpoint, requires=(train,))
                add(f"stt-golden-test-{label}", "eval_mms_transfer", "--dataset", golden, "--split", "test",
                    "--adapter", checkpoint, "--training-dataset", quest, "--noise-snr-db", 15, 5,
                    "--noise-seed", 42, requires=(train,))
    if "omni" in args.tracks:
        setup("omni")
        models = ("omniASR_LLM_1B_v2",) if args.smoke else OMNI_MODELS
        for model in models:
            add(f"stt-{model}", "eval_omni_collao", *test, *limit, "--model", model, interpreter=omni_python,
                requires=("setup-omni",), result="noise-5db/metrics.json")
    if "tts" in args.tracks:
        add("tts-base", "eval_collao_voices", *dev, *limit, "tts", "--tts-revision", TTS_REVISION)
        setup("tts")
        add("tts-prepare", "prepare_collao_vits", "--quest", quest, "--golden", golden,
            interpreter=tts_python, requires=("setup-tts",))
        voices = ["tts-base"]
        for epoch in ((1,) if args.smoke else (10, 15)):
            train, voice = f"tts-train-{epoch}ep", f"tts-vits-{epoch}ep"
            add(train, "train_collao_vits", "--prepared", output / "tts-prepare", "--epochs", epoch,
                *(["--smoke"] if args.smoke else []), interpreter=tts_python, requires=("tts-prepare",))
            add(voice, "eval_collao_voices", *dev, *limit, "tts", "--tts-model", output / train / "model",
                requires=(train,))
            voices.append(voice)
        panel_flags = [value for label in voices for value in ("--run", label, output / label)]
        add("tts-listening", "build_collao_listening", *panel_flags, "--exclude-id", "ak-00188", requires=tuple(voices),
            result="clave-privada.csv")
    if "embeddings" in args.tracks:
        add("embeddings-xlsr", "eval_collao_voices", *dev, *limit, "embeddings", "--revision", XLSR_REVISION)
    if args.field_manifest:
        for label in ("mms", "whisper"):
            add(f"field-{label}", "eval_collao_field", "--manifest", args.field_manifest, "--model", label,
                result="paired-cer.json")
        if "omni" in args.tracks:
            add("field-omni", "eval_collao_field", "--manifest", args.field_manifest, "--model", "omni",
                interpreter=omni_python, requires=("setup-omni",), result="paired-cer.json")
    return jobs


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def now():
    return datetime.now(timezone.utc).isoformat()


def run_jobs(plan, output, registry):
    entries = registry["runs"]
    log_dir = output / "logs"
    log_dir.mkdir(exist_ok=True)
    registry_path = output / "run_manifest.json"
    write_json(registry_path, registry)
    for job in plan:
        run_dir = output / job.name
        prior = entries.get(job.name, {})
        if prior.get("status") == "completed" and (not job.result or (run_dir / job.result).is_file()):
            continue
        waiting = [name for name in job.requires if entries[name]["status"] != "completed"]
        if waiting:
            entries[job.name] = {"status": "blocked", "waiting_for": waiting}
            print(f"Blocked {job.name}: {', '.join(waiting)}", flush=True)
            write_json(registry_path, registry)
            continue
        attempt = prior.get("attempt", 0) + 1
        if run_dir.exists():
            history = output / ".attempts" / job.name
            history.mkdir(parents=True, exist_ok=True)
            run_dir.rename(history / f"before-{attempt}-{time.time_ns()}")
        log = log_dir / f"{job.name}.attempt-{attempt}.log"
        entry = {"status": "running", "attempt": attempt, "started_utc": now(),
                 "log": log.relative_to(output).as_posix()}
        entries[job.name] = entry
        write_json(registry_path, registry)
        print(f"Running {job.name}  [{log}]", flush=True)
        start = time.perf_counter()
        with log.open("w", encoding="utf-8") as stream:
            try:
                result = subprocess.run(job.command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=False)
                returncode = result.returncode
            except OSError as error:
                stream.write(f"{error}\n")
                returncode = 1
        if returncode == 0 and job.result and not (run_dir / job.result).is_file():
            returncode = 1
            with log.open("a", encoding="utf-8") as stream:
                stream.write(f"Missing expected result: {job.result}\n")
        entry.update(status="completed" if returncode == 0 else "failed", returncode=returncode,
                     finished_utc=now(), elapsed_seconds=round(time.perf_counter() - start, 2))
        write_json(registry_path, registry)


def summarize(output, registry):
    columns = ("experiment", "dataset", "split", "condition", "variant", "speaker", "epoch", "n",
               "wer_with_apostrophes_pct", "cer_with_apostrophes_pct", "real_time_factor")
    rows = []

    def add(name, dataset, split, condition, variant, score, speaker="overall", epoch=""):
        rows.append({"experiment": name, "dataset": dataset, "split": split, "condition": condition,
                     "variant": variant, "speaker": speaker, "epoch": epoch,
                     **{column: score.get(column) for column in columns[7:]}})

    for name, entry in registry["runs"].items():
        if entry["status"] != "completed":
            continue
        directory = output / name
        paths = (sorted(directory.glob("*/metrics.json"))
                 if name.startswith(("stt-omni", "field-")) else [directory / "metrics.json"])
        for path in paths:
            if not path.is_file():
                continue
            report = json.loads(path.read_text(encoding="utf-8"))
            settings = report.get("settings", {})
            if name.startswith("stt-golden-test-"):
                for condition, checkpoint in report["conditions"].items():
                    for variant in ("baseline", "adapted"):
                        scores = checkpoint[variant]
                        for speaker, score in {"overall": scores["overall"], **scores["speakers"]}.items():
                            add(name, "Golden", report["split"], condition, variant, score, speaker)
            elif name.startswith("stt-train-"):
                add(name, "QuEsT", "validation", "clean", "baseline", report["baseline"], epoch=0)
                for epoch in report["epochs"]:
                    add(name, "QuEsT", "validation", "clean", "adapted", epoch["validation"], epoch=epoch["epoch"])
            elif name.startswith("stt-quest-test-"):
                for variant in ("baseline", "adapted"):
                    add(name, "QuEsT", "test", "clean", variant, report[variant])
            elif name.startswith("field-"):
                for speaker, score in {"overall": report["overall"], **report["speakers"]}.items():
                    add(name, "Field", "paired", settings["condition"], "checkpoint", score, speaker)
            elif name.startswith("stt-"):
                snr = settings.get("noise_snr_db")
                condition = "clean" if snr is None else f"noise-{snr:g}db"
                for speaker, score in {"overall": report["overall"], **report["speakers"]}.items():
                    add(name, "Golden", settings["split"], condition, "checkpoint", score, speaker)
            elif name.startswith(("tts-base", "tts-vits-")):
                for speaker, scores in {"overall": report["overall"], **report["speakers"]}.items():
                    for variant, score in scores.items():
                        add(name, "Golden", "validation", "MMS-as-judge", variant, score, speaker)
    with (output / "metrics-summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def paired_comparisons(output, registry):
    from run_mms_ablation import paired_cer

    entries = registry["runs"]
    comparisons = {}
    for condition in CONDITIONS:
        mms = f"stt-mms-{condition}"
        if entries.get(mms, {}).get("status") != "completed":
            continue
        baseline = output / mms / "predictions.csv"
        for name, entry in entries.items():
            if entry["status"] != "completed":
                continue
            if name.startswith("stt-omni"):
                predictions = output / name / condition / "predictions.csv"
            elif name == f"stt-whisper-{condition}":
                predictions = output / name / "predictions.csv"
            else:
                continue
            comparisons.setdefault(condition, {})[name] = paired_cer(baseline, predictions)
    write_json(output / "stt-paired-cer.json", comparisons)


def package(output):
    reports = []
    for path in output.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(output)
        if {".attempts", "panel", "listening", "base", "voice-data"}.intersection(relative.parts):
            continue
        if any(part.startswith("checkpoint-") for part in relative.parts):
            continue
        if path.suffix in {".json", ".csv", ".log", ".npy"} or path.name.startswith("events.out.tfevents."):
            reports.append(path)
    archive = output.with_name(output.name + "-reports.tar.gz")
    temporary = archive.with_suffix(".tmp")
    with tarfile.open(temporary, "w:gz") as compressed:
        for path in sorted(reports):
            compressed.add(path, arcname=path.relative_to(output))
    temporary.replace(archive)
    print(f"Reports archive: {archive}", flush=True)
    panel = output / "tts-listening" / "panel"
    if (panel / "preferencia.csv").is_file() and (output / "tts-listening" / "clave-privada.csv").is_file():
        audio_archive = output.with_name(output.name + "-listening.tar.gz")
        temporary = audio_archive.with_suffix(".tmp")
        with tarfile.open(temporary, "w:gz") as compressed:
            compressed.add(panel, arcname="panel")
        temporary.replace(audio_archive)
        print(f"Blind listening archive: {audio_archive}", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--quest", type=Path, default=ROOT / "downloads/quest-collao-preparado")
    parser.add_argument("--golden-local", type=Path, help="Use an explicitly supplied local copy of the pinned Golden snapshot")
    parser.add_argument("--field-manifest", type=Path, help="Optional CSV of matched quiet and real-noise recordings")
    parser.add_argument("--tracks", choices=("stt", "omni", "tts", "embeddings"), nargs="+",
                        default=["stt", "omni", "tts", "embeddings"])
    parser.add_argument("--stt-epochs", type=int, choices=(10, 15), default=15)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Retry failed jobs using the same run directory and settings")
    parser.add_argument("--report-only", action="store_true", help="Rebuild archives from a finished run without running jobs")
    args = parser.parse_args()
    if args.report_only and (args.resume or args.dry_run):
        parser.error("--report-only cannot be combined with --resume or --dry-run")
    args.output_dir = args.output_dir.resolve()
    args.quest = args.quest.resolve()
    if args.field_manifest:
        args.field_manifest = args.field_manifest.resolve()
    return args


def main():
    args = parse_args()
    if args.dry_run:
        print(json.dumps([asdict(job) for job in build_plan(args, args.golden_local or GOLDEN)], indent=2))
        return
    if args.report_only:
        registry = json.loads((args.output_dir / "run_manifest.json").read_text(encoding="utf-8"))
        if any(run["status"] == "running" for run in registry["runs"].values()):
            raise SystemExit("Wait until all jobs in this directory have stopped.")
        summarize(args.output_dir, registry)
        paired_comparisons(args.output_dir, registry)
        package(args.output_dir)
        for name, run in registry["runs"].items():
            if run["status"] != "completed":
                print(f"{name}: {run['status']}")
        return

    import torch
    from huggingface_hub import snapshot_download

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable in the workstation's main Python environment.")
    torch.empty(1, device="cuda")
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=args.resume)
    if os.name == "posix":
        import fcntl
        lock = (output / ".lock").open("a")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Another process is already running this suite directory.") from None
    if args.golden_local:
        golden = args.golden_local.resolve(strict=True)
    else:
        golden = snapshot_download(GOLDEN, repo_type="dataset", revision=GOLDEN_REVISION,
                                   allow_patterns=["README.md", "data/*.parquet"])
    quest_report = args.quest / "prepare_report.json"
    quest_metadata = json.loads(quest_report.read_text(encoding="utf-8")) if quest_report.is_file() else None
    if not args.smoke and quest_metadata and (quest_metadata["repo_id"], quest_metadata["revision"]) != (
            "VoiceProfiler/QuEsT", QUEST_REVISION):
        raise SystemExit("Expected the prepared, pinned QuEsT split from the workstation.")
    plan = build_plan(args, golden)
    signature = json.loads(json.dumps([asdict(job) for job in plan]))
    support_files = {"evaluation/common.py", "evaluation/eval_stt.py", "evaluation/run_collao_experiments.py",
                     "evaluation/run_mms_ablation.py", "evaluation/run_collao_suite.py"}
    support_files.update(job.command[2] for job in plan if job.command[1] == "-u")
    if "tts" in args.tracks:
        vits = ROOT / "tts/finetune_hf_vits"
        support_files.update(path.relative_to(ROOT).as_posix()
                             for pattern in ("*.py", "utils/*.py", "monotonic_align/*.py", "monotonic_align/core.pyx")
                             for path in vits.glob(pattern))
    if "tts" in args.tracks or "omni" in args.tracks:
        support_files.add("infra/setup_collao_runtime.sh")
    sources = {path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest() for path in sorted(support_files)}
    provenance = {"gpu": torch.cuda.get_device_name(0), "gpu_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
                  "os": platform.platform(), "python": platform.python_version(), "torch_cuda": torch.version.cuda,
                  "main_environment": {name: version(name) for name in ("torch", "datasets", "transformers", "jiwer")},
                  "golden": {"repo": GOLDEN, "revision": None if args.golden_local else GOLDEN_REVISION,
                             "path": str(golden)}, "quest": quest_metadata, "source_sha256": sources,
                  "field_manifest_sha256": hashlib.sha256(args.field_manifest.read_bytes()).hexdigest()
                  if args.field_manifest else None,
                  "synthetic_noise_seed": 42, "mode": "smoke" if args.smoke else "full"}
    registry_path = output / "run_manifest.json"
    registry = {"created_utc": now(), "provenance": provenance, "plan": signature, "runs": {},
                "pending_data": {"tts_human": "completed blinded listener forms"},
                "exposure": {"whisper": "project baseline; prior audio/transcript exposure not verified"}}
    if not args.field_manifest:
        registry["pending_data"]["real_noise"] = "paired real recordings and transcripts"
    if registry_path.is_file():
        registry = json.loads(registry_path.read_text(encoding="utf-8"))
        if signature != registry["plan"] or provenance != registry["provenance"]:
            raise SystemExit("Run plan, source files or environment changed. Use a new output directory.")
    run_jobs(plan, output, registry)
    summarize(output, registry)
    paired_comparisons(output, registry)
    package(output)
    if any(run["status"] != "completed" for run in registry["runs"].values()):
        raise SystemExit("Some jobs failed or are blocked. See run_manifest.json and logs, then retry with --resume.")


if __name__ == "__main__":
    main()
