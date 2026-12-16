"""Distribute blinded WAVs and forms for listening and transcription."""

import argparse
import csv
import json
import random
import shutil
from pathlib import Path


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build_panel(runs, output, seed, exclude_ids=()):
    from eval_stt import normalize_collao

    inputs = {
        label: (directory, {row["id"]: row for row in read_csv(directory / "predictions.csv")})
        for label, directory in runs.items()
    }
    first_dir, first = next(iter(inputs.values()))
    if not first or any(set(rows) != set(first) for _, rows in inputs.values()):
        raise ValueError("All TTS runs must cover the same nonempty set of utterances")
    rng = random.Random(seed)
    ids = []
    seen = set()
    duplicates = []
    for clip_id in sorted(set(first) - set(exclude_ids)):
        reference = normalize_collao(first[clip_id]["reference"])
        if reference in seen:
            duplicates.append(clip_id)
            continue
        seen.add(reference)
        ids.append(clip_id)
    if not ids:
        raise ValueError("No listening prompts remain after filtering")
    rng.shuffle(ids)
    key, preference = [], []
    audio_dir = output / "panel" / "audio"
    audio_dir.mkdir(parents=True)
    for index, clip_id in enumerate(ids, 1):
        example = first[clip_id]
        choices = [("human", first_dir / "listening" / example["human_file"])]
        for label, (directory, rows) in inputs.items():
            row = rows[clip_id]
            if row["reference"] != example["reference"]:
                raise ValueError(f"Mismatched reference for {clip_id} in {label}")
            choices.append((label, directory / "listening" / row["synthetic_file"]))
        rng.shuffle(choices)
        group = f"grupo-{index:03d}"
        cards = {"grupo": group}
        for position, (label, source) in enumerate(choices):
            letter = chr(ord("A") + position)
            name = f"{group}-{letter}.wav"
            shutil.copyfile(source, audio_dir / name)
            cards[f"opcion_{letter}"] = f"audio/{name}"
            key.append({"archivo": name, "grupo": group, "id": clip_id, "modelo": label,
                        "referencia_quz": example["reference"]})
        cards.update({"mas_natural": "", "menos_natural": "", "comentarios": ""})
        preference.append(cards)
        # One sample per prompt per listener avoids hearing alternate renditions before transcribing.
        # Rotate assignments across lists so each voice is rated on every prompt across listeners.
    width = len(runs) + 1
    for offset in range(width):
        transcription = [{"archivo": f"audio/{key[index * width + (index + offset) % width]['archivo']}",
                          "transcripcion_quz": "", "comentarios": ""} for index in range(len(ids))]
        rng.shuffle(transcription)
        write_csv(output / "panel" / f"transcripcion-lista-{offset + 1}.csv", transcription)
    write_csv(output / "panel" / "preferencia.csv", preference)
    write_csv(output / "clave-privada.csv", key)
    (output / "metrics.json").write_text(json.dumps({
        "seed": seed, "prompts": len(ids), "excluded_ids": sorted(set(first).intersection(exclude_ids)),
        "duplicate_prompt_ids_excluded": duplicates, "conditions": ["human", *runs],
    }, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", nargs=2, action="append", metavar=("LABEL", "DIRECTORY"), required=True)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--exclude-id", action="append", default=[])
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    build_panel({label: Path(path) for label, path in args.run}, args.output_dir, args.seed, args.exclude_id)


if __name__ == "__main__":
    main()
