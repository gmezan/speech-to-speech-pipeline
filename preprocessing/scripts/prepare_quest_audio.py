"""Materialize an audited QuEsT split as local Parquet with embedded audio."""

import argparse
import csv
import hashlib
import io
import json
import tempfile
from collections import Counter
from itertools import combinations
from pathlib import Path, PurePosixPath

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf
from datasets import Audio, Features, Value
from huggingface_hub import snapshot_download


SPLITS = ("train", "validation", "test")
TEXT_COLUMNS = ("id", "speaker_quz", "text_quz", "prompt_id", "prompt_group", "source_path")
FEATURES = Features({**{column: Value("string") for column in TEXT_COLUMNS},
                     "audio_quz": Audio(decode=False), "source": Value("string")})


def read_plan(audit_path, manifest_path):
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    with manifest_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    split_rows = {name: [row for row in rows if row["proposed_split"] == name] for name in SPLITS}
    counts = {name: len(items) for name, items in split_rows.items()}
    if counts != audit["proposed_split_counts"] or not all(counts.values()):
        raise ValueError("Manifest and audit split counts disagree or a split is empty")
    selected = [row for split in SPLITS for row in split_rows[split]]
    for field in ("id", "source_path"):
        if len({row[field] for row in selected}) != len(selected):
            raise ValueError(f"Duplicate {field} in selected rows")
    for row in selected:
        path = PurePosixPath(row["source_path"])
        if (len(path.parts) != 4 or path.parts[0] != "train" or path.parts[2] != "qu"
                or path.suffix.lower() != ".wav" or ".." in path.parts or "\\" in str(path)):
            raise ValueError(f"Unexpected QuEsT path: {path}")
        if not all(row[column].strip() for column in ("id", "speaker_quz", "prompt_group", "text_quz")):
            raise ValueError(f"Empty field for recording {row['id']}")
    for first, second in combinations(SPLITS, 2):
        for field in ("speaker_quz", "prompt_group"):
            if {row[field] for row in split_rows[first]} & {row[field] for row in split_rows[second]}:
                raise ValueError(f"{field} shared between {first} and {second}")
    return audit, split_rows


def inspect_audio(path):
    payload = path.read_bytes()
    samples, rate = sf.read(io.BytesIO(payload), dtype="float32", always_2d=True)
    if len(samples) == 0 or not np.isfinite(samples).all() or not np.any(samples):
        raise ValueError(f"Empty, silent, or non-finite audio: {path.name}")
    digest = hashlib.sha256(str(rate).encode("ascii"))
    digest.update(str(samples.shape).encode("ascii"))
    digest.update(samples.astype("<f4", copy=False).tobytes())
    return payload, rate, len(samples) / rate, digest.hexdigest()


def prepare_split(rows, name, source_dir, repo_id, destination, seen_hashes):
    durations = []
    sample_rates = Counter()
    records = []
    for row in rows:
        path = source_dir / row["source_path"]
        payload, rate, seconds, fingerprint = inspect_audio(path)
        prior_split, prior_id = seen_hashes.setdefault(fingerprint, (name, row["id"]))
        if prior_split != name:
            raise ValueError(f"Identical waveform crosses splits: {prior_id} ({prior_split}) and {row['id']} ({name})")
        records.append({**{column: row[column] for column in TEXT_COLUMNS},
                        "audio_quz": {"path": path.name, "bytes": payload}, "source": repo_id})
        sample_rates[rate] += 1
        durations.append(seconds)
    # Preserve the original WAV bytes and HF Audio metadata without re-encoding them.
    table = pa.Table.from_pylist(records, schema=FEATURES.arrow_schema)
    pq.write_table(table, destination / f"{name}-00000-of-00001.parquet", compression="zstd")
    return {"n": len(rows), "minutes": round(sum(durations) / 60, 3), "max_seconds": round(max(durations), 3),
            "sample_rates": dict(sample_rates), "speakers": dict(Counter(row["speaker_quz"] for row in rows))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-dir", type=Path, required=True, help="Contains audit.json and manifest.csv")
    parser.add_argument("--output-dir", type=Path, required=True, help="A new local dataset directory")
    parser.add_argument("--audio-root", type=Path, help="Use an existing QuEsT snapshot instead of downloading")
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("--output-dir already exists. Use a new directory for this preparation.")

    audit, split_rows = read_plan(args.audit_dir / "audit.json", args.audit_dir / "manifest.csv")
    repo_id, revision = audit["repo_id"], audit["revision"]
    source_dir = args.audio_root
    if source_dir is None:
        files = [row["source_path"] for rows in split_rows.values() for row in rows]
        print(f"Downloading {len(files)} selected WAV files from {repo_id}@{revision}", flush=True)
        source_dir = Path(snapshot_download(repo_id, repo_type="dataset", revision=revision, allow_patterns=files))

    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    report = {"repo_id": repo_id, "revision": revision, "splits": {}}
    with tempfile.TemporaryDirectory(prefix="quest-prep-", dir=args.output_dir.parent) as temporary:
        staged = Path(temporary) / "dataset"
        data_dir = staged / "data"
        data_dir.mkdir(parents=True)
        seen_hashes = {}
        for name, rows in split_rows.items():
            print(f"Checking {name} waveforms", flush=True)
            report["splits"][name] = prepare_split(rows, name, source_dir, repo_id, data_dir, seen_hashes)
        card = ["---", "configs:", "- config_name: default", "  data_files:"]
        for split in SPLITS:
            card.extend((f"  - split: {split}", f"    path: data/{split}-*.parquet"))
        card.extend(("---", f"Local preparation of {repo_id} at revision {revision}.", ""))
        (staged / "README.md").write_text("\n".join(card), encoding="utf-8")
        (staged / "prepare_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        staged.rename(args.output_dir)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
