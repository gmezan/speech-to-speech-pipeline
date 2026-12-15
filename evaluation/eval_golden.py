import argparse

import eval_mt

DEFAULT_DATASET = "LosQuechuas/quechua-spanish-parallel-golden"
# Rebuilt via preprocessing/scripts/rebuild_golden_dataset.py: 284 rows, real audio, and
# native train/validation/test splits (curator-assigned for whoever might train on this
# dataset directly -- we never do, we only use it as a golden out-of-domain check). Since
# this project doesn't train on it, there's no held-out-split discipline to preserve here
# -- default to scoring the whole 284-row set as one pooled measure ("+"-joined split
# names load pre-concatenated via the datasets library), not broken down by split. Pass
# --split train / --split validation+test / etc. to score a subset instead.
DEFAULT_SPLIT = "train+validation+test"
DEFAULT_TEXT_COLUMN_QUZ = "text_quz"
DEFAULT_TEXT_COLUMN_SPA = "text_spa"
DEFAULT_RESULTS_PATH = "golden_results.jsonl"


def build_args(
    model,
    revision=None,
    split=DEFAULT_SPLIT,
    limit=None,
    results_path=DEFAULT_RESULTS_PATH,
    batch_size=16,
    max_length=eval_mt.DEFAULT_MAX_LENGTH,
    backend="transformers",
    dtype="auto",
    ct2_compute_type="default",
):
    """Builds the args namespace eval_mt.run() expects, pre-filled with this golden
    dataset's shape -- the knobs callers (this script's CLI, or
    compare_models_golden.py looping over several models) need are which model/revision
    to score, which split, and how to cap/log the run."""
    return argparse.Namespace(
        dataset=DEFAULT_DATASET,
        split=split,
        text_column_quz=DEFAULT_TEXT_COLUMN_QUZ,
        text_column_spa=DEFAULT_TEXT_COLUMN_SPA,
        source_column="source",
        model=model,
        revision=revision,
        max_length=max_length,
        batch_size=batch_size,
        limit=limit,
        results_path=results_path,
        backend=backend,
        dtype=dtype,
        ct2_compute_type=ct2_compute_type,
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            f"Evaluate a translation model against the small (284-row) hand-curated "
            f"medical-domain golden set ({DEFAULT_DATASET}), using the same BLEU/chrF++ "
            f"scoring as eval_mt.py. This measures out-of-domain generalization -- the "
            f"model's training data is mostly JW300 religious-register text, so a quality "
            f"drop here relative to the main test-split scores is expected, not a bug."
        )
    )
    parser.add_argument("--model", default=eval_mt.DEFAULT_MODEL, help="Translation model repo id or local path to evaluate")
    parser.add_argument(
        "--revision",
        default=None,
        help="Specific Hub revision of --model to load (tag/branch/commit sha), e.g. 'epoch-1' -- defaults to the latest commit on main",
    )
    parser.add_argument(
        "--split",
        default=DEFAULT_SPLIT,
        help="Which split(s) to score -- 'train', 'validation', 'test', or any '+'-joined combination (default: all three pooled as one)",
    )
    eval_mt.add_runtime_args(parser)
    parser.add_argument("--max-length", type=int, default=eval_mt.DEFAULT_MAX_LENGTH)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int, default=None, help="Cap eval rows per direction for a quick smoke test")
    parser.add_argument("--results-path", default=DEFAULT_RESULTS_PATH, help="JSONL file to append this run's scores to")
    return parser.parse_args()


def main():
    cli_args = parse_args()
    args = build_args(
        model=cli_args.model,
        revision=cli_args.revision,
        split=cli_args.split,
        limit=cli_args.limit,
        results_path=cli_args.results_path,
        batch_size=cli_args.batch_size,
        max_length=cli_args.max_length,
        backend=cli_args.backend,
        dtype=cli_args.dtype,
        ct2_compute_type=cli_args.ct2_compute_type,
    )
    eval_mt.run(args)


if __name__ == "__main__":
    main()
