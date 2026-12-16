"""Score completed human listening forms using the evaluator's private key."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import jiwer

from build_collao_listening import read_csv
from eval_stt import normalize_collao


def summarize_listeners(key, transcription_forms, preference_forms):
    samples = {row["archivo"]: row for row in key}
    groups = {(row["grupo"], Path(row["archivo"]).stem.rsplit("-", 1)[1]): row for row in key}
    answers, preference = defaultdict(list), defaultdict(Counter)
    for form in transcription_forms:
        for row in form:
            answer = row["transcripcion_quz"].strip()
            if not answer:
                continue
            sample = samples[Path(row["archivo"]).name]
            # A filled bracket marker denotes an attempted transcription with zero understood words.
            answer = "" if answer == "[inaudible]" else normalize_collao(answer)
            answers[sample["modelo"]].append((normalize_collao(sample["referencia_quz"]), answer))
    for form in preference_forms:
        for row in form:
            best, worst = (row[column].strip().upper() for column in ("mas_natural", "menos_natural"))
            if not best and not worst:
                continue
            if not best or not worst or best == worst:
                raise ValueError(f"Invalid preference for {row['grupo']}")
            for choice, outcome in ((best, "best"), (worst, "worst")):
                sample = groups[(row["grupo"], choice)]
                preference[sample["modelo"]][outcome] += 1
            for (group, _), sample in groups.items():
                if group == row["grupo"]:
                    preference[sample["modelo"]]["shown"] += 1
    results = {}
    for label in sorted({row["modelo"] for row in key}):
        pairs = answers[label]
        refs, hyps = zip(*pairs) if pairs else ([], [])
        counts = preference[label]
        results[label] = {
            "transcriptions": len(pairs),
            "wer_with_apostrophes_pct": round(100 * jiwer.wer(list(refs), list(hyps)), 2) if pairs else None,
            "cer_with_apostrophes_pct": round(100 * jiwer.cer(list(refs), list(hyps)), 2) if pairs else None,
            "best": counts["best"], "worst": counts["worst"], "shown": counts["shown"],
            "best_minus_worst_rate": round((counts["best"] - counts["worst"]) / counts["shown"], 4)
            if counts["shown"] else None,
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--transcriptions", type=Path, nargs="*", default=[])
    parser.add_argument("--preferences", type=Path, nargs="*", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.transcriptions and not args.preferences:
        parser.error("Supply completed listener forms")
    results = summarize_listeners(read_csv(args.key), [read_csv(path) for path in args.transcriptions],
                                  [read_csv(path) for path in args.preferences])
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump({"transcription_forms": len(args.transcriptions), "preference_forms": len(args.preferences),
                   "voices": results}, stream, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
