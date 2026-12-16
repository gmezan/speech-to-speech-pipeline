"""Audit the QuEsT Spanish–Collao repository and plan speaker-disjoint splits."""

import argparse
import csv
import json
import re
import unicodedata
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path, PurePosixPath

from huggingface_hub import HfApi, hf_hub_download


REPO_ID = "VoiceProfiler/QuEsT"
REVISION = "5601b5ffd9b4e244db60bee4129d6d3c745da7fa"


def reference_key(text):
    text = unicodedata.normalize("NFC", text.casefold()).translate(str.maketrans("‘’ʼ", "'''"))
    return " ".join(re.sub(r"[^\w\s']", " ", text).split())


def parse_transcripts(path):
    texts = {}
    rejected = []
    repeated_ids = set()
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        # Parse physical lines independently so a malformed quote cannot swallow following rows.
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = next(csv.reader([line], delimiter="|", strict=True))
            except csv.Error:
                rejected.append(number)
                continue
            if len(row) != 3 or not row[0].strip().isascii() or not row[0].strip().isdigit():
                rejected.append(number)
                continue
            sentence_id, quz, _ = (value.strip() for value in row)
            if not reference_key(quz):
                rejected.append(number)
            elif sentence_id in texts or sentence_id in repeated_ids:
                texts.pop(sentence_id, None)
                repeated_ids.add(sentence_id)
                rejected.append(number)
            else:
                texts[sentence_id] = quz
    return texts, rejected, sorted(repeated_ids)


def plan_splits(rows, min_heldout_clips):
    by_speaker = defaultdict(list)
    for row in rows:
        by_speaker[row["speaker_quz"]].append(row)
    candidates = []
    for first, second in combinations(sorted(by_speaker), 2):
        for valid_speaker, test_speaker in ((first, second), (second, first)):
            test = by_speaker[test_speaker]
            test_keys = {row["prompt_group"] for row in test}
            validation = [row for row in by_speaker[valid_speaker] if row["prompt_group"] not in test_keys]
            if min(len(validation), len(test)) < min_heldout_clips:
                continue
            heldout_keys = test_keys | {row["prompt_group"] for row in validation}
            train = [row for row in rows if row["speaker_quz"] not in (valid_speaker, test_speaker)
                     and row["prompt_group"] not in heldout_keys]
            if len({row["speaker_quz"] for row in train}) < 2:
                continue
            parts = {"train": train, "validation": validation, "test": test}
            score = (len({row["prompt_group"] for row in train}), len(train), min(len(validation), len(test)))
            candidates.append((score, parts))
    return max(candidates, key=lambda candidate: candidate[0])[1] if candidates else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--min-heldout-clips", type=int, default=20)
    args = parser.parse_args()
    if args.min_heldout_clips < 1:
        parser.error("--min-heldout-clips must be positive")

    api = HfApi()
    revision = api.dataset_info(REPO_ID, revision=args.revision).sha
    paths = api.list_repo_files(REPO_ID, repo_type="dataset", revision=revision)
    by_folder = defaultdict(list)
    for name in paths:
        file = PurePosixPath(name)
        if len(file.parts) == 4 and file.parts[0] == "train" and file.parts[2] == "qu" and file.suffix == ".wav":
            by_folder[file.parts[1]].append(file)
    if not by_folder:
        raise ValueError("No QuEsT recordings under train/<speaker>/qu/")

    rows = []
    speakers = {}
    for i, folder in enumerate(sorted(by_folder), start=1):
        key = f"quest-s{i:02d}"
        path = hf_hub_download(REPO_ID, f"train/{folder}/transcripts.txt", repo_type="dataset", revision=revision)
        texts, rejected, repeated_ids = parse_transcripts(path)
        matched_rows = []
        unmatched = []
        for audio in sorted(by_folder[folder]):
            sentence_id = audio.stem.rsplit("_", 1)[-1]
            if sentence_id not in texts:
                unmatched.append(sentence_id)
                continue
            # The publisher's numbered sentence IDs are shared across speakers.
            matched_rows.append({"id": f"{key}-{audio.stem}", "speaker_quz": key,
                                 "source_path": audio.as_posix(), "prompt_id": sentence_id,
                                 "text_quz": texts[sentence_id]})
        rows.extend(matched_rows)
        speakers[key] = {"clips": len(by_folder[folder]), "usable": len(matched_rows),
                         "unmatched_prompt_ids": unmatched, "rejected_transcript_lines": rejected,
                         "ambiguous_transcript_ids": repeated_ids}

    # Merge prompt IDs that carry identical normalized references. Matching either ID or text
    # puts the clips in the same group, including transitive matches across speakers.
    groups = {row["prompt_id"]: row["prompt_id"] for row in rows}

    def root(prompt):
        while groups[prompt] != prompt:
            prompt = groups[prompt]
        return prompt

    known_text = {}
    for row in rows:
        text = reference_key(row["text_quz"])
        previous = known_text.setdefault(text, row["prompt_id"])
        groups[root(row["prompt_id"])] = root(previous)
    for row in rows:
        row["prompt_group"] = root(row["prompt_id"])

    plan = plan_splits(rows, args.min_heldout_clips)
    counts = {}
    speaker_counts = {}
    assignment = {}
    if plan:
        for split, subset in plan.items():
            counts[split] = len(subset)
            speaker_counts[split] = dict(Counter(row["speaker_quz"] for row in subset))
            assignment.update({row["id"]: split for row in subset})
    for row in rows:
        row["proposed_split"] = assignment.get(row["id"], "excluded" if plan else "unassigned")

    group_speakers = defaultdict(set)
    for row in rows:
        group_speakers[row["prompt_group"]].add(row["speaker_quz"])
    report = {
        "repo_id": REPO_ID,
        "revision": revision,
        "scope": "Metadata audit of train/<speaker>/qu. Audio content and duration have not been checked.",
        "source_audio_files": sum(s["clips"] for s in speakers.values()), "matched_audio_files": len(rows),
        "prompt_groups_shared_across_speakers": sum(len(s) > 1 for s in group_speakers.values()),
        "speakers": speakers, "proposed_split_counts": counts, "proposed_speaker_counts": speaker_counts,
        "excluded_by_split_plan": len(rows) - len(assignment) if plan else None,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if rows:
        with (args.output_dir / "manifest.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps(report, indent=2, ensure_ascii=True))
    if plan is None:
        raise SystemExit("No proposed split meets the minimum. Review audit.json before training.")


if __name__ == "__main__":
    main()
