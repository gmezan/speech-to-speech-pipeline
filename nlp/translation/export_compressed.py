"""Export a fine-tuned NLLB checkpoint as smaller inference-only variants and,
optionally, publish each one as its own tag on the same Hub repo.

  fp16      -- same transformers checkpoint, weights stored in float16 (half the
               size, drop-in for AutoModelForSeq2SeqLM.from_pretrained).
  ct2-int8  -- CTranslate2 conversion with int8 weights (~quarter size, and faster
               inference, especially on CPU). Load with ctranslate2.Translator, not
               transformers; see evaluation/eval_mt.py's --backend ct2.

Each variant is pushed to its own branch (export/<tag>), branched from the exact
commit --revision resolves to, then tagged <revision>-<variant>. main is never
touched, so existing tags and anything loading main keep working unchanged.

    uv run --with ctranslate2 translation/export_compressed.py \\
        --model gmezan/nllb-1.3b-quechua-spanish --revision 1.3b-diversified-epoch-2 --push
"""

import argparse
import os
import shutil
import tempfile

import torch
from dotenv import load_dotenv
from huggingface_hub import HfApi, snapshot_download
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

load_dotenv()

VARIANTS = ("fp16", "ct2-int8")
# Tokenizer files to ship alongside the CTranslate2 model, so the same Hub revision
# serves both the converted weights and the tokenizer that matches them.
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "sentencepiece.bpe.model")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="Hub repo id of the fine-tuned (merged) NLLB model")
    parser.add_argument("--revision", required=True, help="Tag/branch/commit to export, e.g. 1.3b-diversified-epoch-2")
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--output-dir", default="exports", help="Local directory the variants are written under")
    parser.add_argument("--push", action="store_true", help="Push each variant to an export/<tag> branch and tag it on --model")
    return parser.parse_args()


def export_fp16(src_dir, out_dir):
    model = AutoModelForSeq2SeqLM.from_pretrained(src_dir, dtype=torch.float16)
    model.save_pretrained(out_dir)
    AutoTokenizer.from_pretrained(src_dir).save_pretrained(out_dir)


def export_ct2_int8(src_dir, out_dir):
    import ctranslate2

    copy_files = [f for f in TOKENIZER_FILES if os.path.exists(os.path.join(src_dir, f))]
    converter = ctranslate2.converters.TransformersConverter(src_dir, copy_files=copy_files)
    converter.convert(out_dir, quantization="int8", force=True)


EXPORTERS = {"fp16": export_fp16, "ct2-int8": export_ct2_int8}

CARD_NOTES = {
    "fp16": (
        "Same weights as `{revision}`, stored in **float16** (half the download/memory). "
        "Load it exactly like the original:\n\n"
        "```python\n"
        "from transformers import AutoModelForSeq2SeqLM, AutoTokenizer\n"
        "tok = AutoTokenizer.from_pretrained(\"{model}\", revision=\"{tag}\")\n"
        "model = AutoModelForSeq2SeqLM.from_pretrained(\"{model}\", revision=\"{tag}\", dtype=\"float16\")\n"
        "```\n"
        "On CPU, prefer `dtype=\"bfloat16\"` (float16 matmuls are slow on most CPUs)."
    ),
    "ct2-int8": (
        "`{revision}` converted to **CTranslate2** with **int8** weights (~4x smaller than "
        "float32, and faster, especially on CPU). This is *not* a transformers checkpoint:\n\n"
        "```python\n"
        "import ctranslate2\n"
        "from huggingface_hub import snapshot_download\n"
        "from transformers import AutoTokenizer\n"
        "path = snapshot_download(\"{model}\", revision=\"{tag}\")\n"
        "translator = ctranslate2.Translator(path, device=\"cpu\")  # compute_type defaults to int8\n"
        "tok = AutoTokenizer.from_pretrained(path)\n"
        "tok.src_lang = \"spa_Latn\"\n"
        "src = tok.convert_ids_to_tokens(tok(\"¿Tienes fiebre?\")[\"input_ids\"])\n"
        "out = translator.translate_batch([src], target_prefix=[[\"quy_Latn\"]], beam_size=1)\n"
        "print(tok.decode(tok.convert_tokens_to_ids(out[0].hypotheses[0][1:])))\n"
        "```"
    ),
}


def write_card(out_dir, src_dir, variant, model, revision, tag):
    note = CARD_NOTES[variant].format(model=model, revision=revision, tag=tag)
    header = f"> **Compressed variant `{tag}`** -- exported from `{revision}` by `nlp/translation/export_compressed.py`.\n>\n"
    header += "\n".join(f"> {line}" if line else ">" for line in note.splitlines()) + "\n\n"
    original = ""
    src_card = os.path.join(src_dir, "README.md")
    if os.path.exists(src_card):
        original = open(src_card).read()
    # Keep the YAML front matter (if any) at the very top so the Hub still parses it.
    if original.startswith("---"):
        end = original.index("---", 3) + 3
        card = original[:end] + "\n\n" + header + original[end:].lstrip("\n")
    else:
        card = header + original
    with open(os.path.join(out_dir, "README.md"), "w") as f:
        f.write(card)


def push_variant(api, out_dir, model, base_commit, tag):
    branch = f"export/{tag}"
    api.create_branch(model, branch=branch, revision=base_commit, exist_ok=True)
    commit = api.upload_folder(
        repo_id=model,
        folder_path=out_dir,
        revision=branch,
        # Replace the original checkpoint's weights/config on this branch with the
        # variant's own; README/.gitattributes come from the upload too.
        delete_patterns=["*.safetensors", "*.bin", "config.json", "generation_config.json", "shared_vocabulary.*"],
        commit_message=f"Add {tag} ({os.path.basename(out_dir)} export of base commit {base_commit[:8]})",
    )
    # Re-running moves the tag to the new commit instead of failing on "already exists".
    if tag in {t.name for t in api.list_repo_refs(model).tags}:
        api.delete_tag(model, tag=tag)
    api.create_tag(model, tag=tag, revision=commit.oid, tag_message=f"{tag}: exported from {base_commit}")
    print(f"   pushed {model}@{branch} ({commit.oid[:8]}), tagged {tag}")


def main():
    args = parse_args()
    api = HfApi()
    base_commit = api.model_info(args.model, revision=args.revision).sha
    print(f"Exporting {args.model}@{args.revision} (commit {base_commit})")
    src_dir = snapshot_download(args.model, revision=base_commit)

    for variant in args.variants:
        tag = f"{args.revision}-{variant}"
        out_dir = os.path.join(args.output_dir, tag)
        print(f"\n== {variant} -> {out_dir} ==")
        # Build into a temp dir first so a failed export never leaves a half-written folder behind.
        os.makedirs(args.output_dir, exist_ok=True)
        tmp_dir = tempfile.mkdtemp(dir=args.output_dir)
        try:
            EXPORTERS[variant](src_dir, tmp_dir)
            write_card(tmp_dir, src_dir, variant, args.model, args.revision, tag)
            shutil.rmtree(out_dir, ignore_errors=True)
            os.replace(tmp_dir, out_dir)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
        size = sum(os.path.getsize(os.path.join(out_dir, f)) for f in os.listdir(out_dir))
        print(f"   {size / 1e9:.2f} GB: {sorted(os.listdir(out_dir))}")

        if args.push:
            push_variant(api, out_dir, args.model, base_commit, tag)


if __name__ == "__main__":
    main()
