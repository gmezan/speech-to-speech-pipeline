"""Run controlled MMS-quz training comparisons on QuEsT validation."""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path


CONDITIONS = {
    "original": ("original", "1e-4"),
    "corrected": ("quest", "1e-4"),
    "corrected-low-lr": ("quest", "3e-5"),
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--conditions", nargs="+", choices=tuple(CONDITIONS), default=list(CONDITIONS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--steps", type=int, default=102, help="Matched optimizer steps within one pass over the data")
    parser.add_argument("--allow-cpu", action="store_true", help="Permit running a small smoke test without CUDA")
    parser.add_argument("--dry-run", action="store_true", help="Print planned commands")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    if not args.dry_run and args.output_dir.exists():
        parser.error("Choose a new output directory")
    return args


def make_plan(args):
    trainer = Path(__file__).resolve().with_name("train_mms_collao.py")
    for seed in dict.fromkeys(args.seeds):
        for condition in dict.fromkeys(args.conditions):
            policy, rate = CONDITIONS[condition]
            output = args.output_dir / f"{condition}-seed{seed}"
            command = [sys.executable, "-u", str(trainer), "--dataset", str(args.dataset), "--output-dir", str(output),
                       "--epochs", "1", "--batch-size", "2", "--max-steps", str(args.steps),
                       "--seed", str(seed), "--learning-rate", rate, "--label-policy", policy]
            if args.allow_cpu:
                command.append("--allow-cpu")
            yield condition, seed, output, command


def paired_cer(path_a, path_b):
    import jiwer
    import numpy as np

    from eval_stt import normalize_collao

    def read_errors(path):
        rows = {}
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                ref = normalize_collao(row["reference"])
                hyp = normalize_collao(row["transcription"])
                errors = jiwer.process_characters(ref, hyp)
                rows[row["id"]] = (ref, errors.substitutions + errors.deletions + errors.insertions)
        return rows

    before, after = read_errors(path_a), read_errors(path_b)
    if not before or before.keys() != after.keys() or any(before[k][0] != after[k][0] for k in before):
        raise ValueError("Paired predictions must share the same IDs and references")
    keys = sorted(before)
    edits = np.array([after[k][1] - before[k][1] for k in keys])
    chars = np.array([len(before[k][0]) for k in keys])
    rng = np.random.default_rng(2026)
    draw = rng.integers(0, len(keys), size=(2000, len(keys)))
    denominators = chars[draw].sum(axis=1)
    valid = denominators > 0
    values = 100 * edits[draw[valid]].sum(axis=1) / denominators[valid]
    return {"delta_pp": round(100 * float(edits.sum()) / int(chars.sum()), 2),
            "phrase_bootstrap_95_pp": [round(float(x), 2) for x in np.quantile(values, [0.025, 0.975])]}


def main():
    args = parse_args()
    plan = list(make_plan(args))
    if args.dry_run:
        print(json.dumps([entry[-1] for entry in plan], indent=2))
        return

    args.output_dir.mkdir(parents=True)
    status, rows, completed = {}, [], {}
    for condition, seed, output, command in plan:
        print(f"\nRunning {output.name}", flush=True)
        result = subprocess.run(command, check=False)
        status[output.name] = result.returncode
        (args.output_dir / "status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
        if result.returncode:
            continue
        report = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
        epoch = report["epochs"][-1]
        if epoch["optimizer_steps"] != args.steps:
            status[output.name] = "step budget not reached"
            continue
        baseline, final = report["baseline"], epoch["validation"]
        completed[(condition, seed)] = output
        rows.append({"condition": condition, "seed": seed, "optimizer_steps": epoch["optimizer_steps"],
                     "eligible_clips": report["train_clips_used"], "unique_clips_seen": epoch["unique_train_clips_seen"],
                     "baseline_cer_pct": baseline["cer_with_apostrophes_pct"],
                     "validation_cer_pct": final["cer_with_apostrophes_pct"],
                     "validation_wer_pct": final["wer_with_apostrophes_pct"]})

    paired = {}
    for (condition, seed), output in completed.items():
        fitted = output / "epoch-1.csv"
        paired[output.name] = {"vs_base": paired_cer(output / "baseline.csv", fitted)}
        if condition != "original" and (original := completed.get(("original", seed))) is not None:
            paired[output.name]["vs_original_labels"] = paired_cer(original / "epoch-1.csv", fitted)
    if rows:
        with (args.output_dir / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (args.output_dir / "status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    (args.output_dir / "paired_cer.json").write_text(json.dumps(paired, indent=2), encoding="utf-8")
    if any(value != 0 for value in status.values()):
        raise SystemExit(f"Some runs failed or missed the step budget. Check {args.output_dir / 'status.json'}")
    print(f"Results saved to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
