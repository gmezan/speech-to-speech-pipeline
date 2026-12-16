"""Compare MMS-quz before and after adapter-only fine-tuning on QuEsT."""

import argparse
import shutil
import csv
import json
import random
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from safetensors.torch import load_file, save_file
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoProcessor, Wav2Vec2ForCTC

from eval_stt import SAMPLING_RATE, add_white_noise, decode_audio, normalize_collao, report_metrics


MODEL = "facebook/mms-1b-all"
REVISION = "3d33597edbdaaba14a8e858e2c8caa76e3cec0cd"
LANGUAGE = "quz"
QUEST_LABEL_MAP = str.maketrans({"ń": "ñ", "´": "'"})


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Local dataset prepared from the QuEsT audit")
    parser.add_argument("--output-dir", type=Path, required=True, help="A new directory for the pilot results")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--max-steps", type=int, help="Total optimizer steps across all epochs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-best-at-epoch", type=int, help="Keep a copy of the best validation adapter through this epoch")
    parser.add_argument("--label-policy", choices=("original", "quest"), default="quest",
                        help="Use the original labels or the QuEsT-specific orthographic corrections")
    parser.add_argument("--eval-adapter", type=Path, help="Compare this selected adapter with original MMS on QuEsT test")
    parser.add_argument("--allow-cpu", action="store_true", help="Permit a small wiring test on CPU")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or (args.max_steps is not None and args.max_steps < 1):
        parser.error("Epochs, batch size and any step limit must be positive")
    if args.save_best_at_epoch is not None and not 1 <= args.save_best_at_epoch <= args.epochs:
        parser.error("--save-best-at-epoch must be within the training budget")
    if not args.dataset.is_dir() or not (args.dataset / "prepare_report.json").is_file():
        parser.error("Use the local dataset directory produced by prepare_quest_audio.py")
    if args.output_dir.exists():
        parser.error("Choose a new output directory for this run")
    if args.eval_adapter is not None and not args.eval_adapter.is_file():
        parser.error("The selected adapter file does not exist")
    return args


def training_text(text, policy):
    normalized = normalize_collao(text)
    return normalized.translate(QUEST_LABEL_MAP) if policy == "quest" else normalized


def select_training_labels(dataset, tokenizer, policy):
    labels = {}
    excluded = []
    changed = []
    for index, row in enumerate(dataset.select_columns(["id", "text_quz"])):
        original = normalize_collao(row["text_quz"])
        text = training_text(row["text_quz"], policy)
        if text != original:
            changed.append(row["id"])
        tokens = tokenizer(text, add_special_tokens=False)["input_ids"]
        if not tokens or tokenizer.unk_token_id in tokens or tokenizer.pad_token_id in tokens:
            excluded.append(row["id"])
        else:
            labels[index] = torch.tensor(tokens, dtype=torch.long)
    if not labels:
        raise ValueError("No usable training labels with the MMS-quz tokenizer")
    return labels, excluded, changed


@torch.inference_mode()
def evaluate(model, processor, dataset, device, output_path, noise_snr_db=None, noise_seed=42):
    model.eval()
    rows = []
    rng = np.random.default_rng(noise_seed)
    for example in dataset:
        audio = decode_audio(example["audio_quz"])
        if noise_snr_db is not None:
            audio = add_white_noise(audio, noise_snr_db, rng)
        inputs = processor(audio, sampling_rate=SAMPLING_RATE, return_tensors="pt",
                           return_attention_mask=True).to(device)
        start = time.perf_counter()
        ids = model(**inputs).logits.argmax(dim=-1).cpu()
        transcript = processor.batch_decode(ids)[0]
        rows.append({"id": example["id"], "speaker": example["speaker_quz"], "reference": example["text_quz"],
                     "transcription": transcript, "audio_seconds": len(audio) / SAMPLING_RATE,
                     "inference_seconds": time.perf_counter() - start})
    with output_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return report_metrics(rows)


def write_summary(path, summary):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def require_disjoint(first, second, first_name, second_name):
    for column in ("speaker_quz", "prompt_group"):
        if set(first[column]) & set(second[column]):
            raise ValueError(f"{first_name} and {second_name} overlap in {column}")


def load_trained_adapter(model, path):
    weights = load_file(str(path))
    expected = model._get_adapters()
    if weights.keys() != expected.keys() or any(weights[k].shape != expected[k].shape for k in weights):
        raise ValueError("The saved adapter is not compatible with this MMS-quz base model")
    model.load_state_dict(weights, strict=False)


def compare_heldout(args, model, processor, train, validation, device, prepared_report):
    test = load_dataset(str(args.dataset.resolve()), split="test")
    if not len(test):
        raise ValueError("Test split is empty")
    require_disjoint(train, test, "Train", "test")
    require_disjoint(validation, test, "Validation", "test")
    args.output_dir.mkdir(parents=True)
    baseline = evaluate(model, processor, test, device, args.output_dir / "baseline.csv")
    load_trained_adapter(model, args.eval_adapter)
    adapted = evaluate(model, processor, test, device, args.output_dir / "adapted.csv")
    write_summary(args.output_dir / "metrics.json", {
        "model": args.model, "revision": args.revision, "language": LANGUAGE, "split": "test",
        "dataset": prepared_report, "adapter": str(args.eval_adapter.resolve()),
        "baseline": baseline, "adapted": adapted,
    })
    print(f"Held-out metrics saved to {args.output_dir}", flush=True)


def main():
    args = parse_args()
    use_cuda = torch.cuda.is_available()
    if not use_cuda and not args.allow_cpu:
        raise SystemExit("CUDA is unavailable. Run this on the workstation with GPU support.")
    device = torch.device("cuda" if use_cuda else "cpu")
    use_bf16 = use_cuda and torch.cuda.is_bf16_supported()
    random_order = random.Random(args.seed)
    torch.manual_seed(args.seed)
    train = load_dataset(str(args.dataset.resolve()), split="train")
    validation = load_dataset(str(args.dataset.resolve()), split="validation")
    if not len(validation):
        raise ValueError("Validation split is empty")
    require_disjoint(train, validation, "Train", "validation")
    prepared_report = json.loads((args.dataset / "prepare_report.json").read_text(encoding="utf-8"))
    if args.label_policy == "quest" and prepared_report.get("repo_id") != "VoiceProfiler/QuEsT":
        raise ValueError("The quest label policy applies only to the QuEsT corpus")

    print(f"Loading MMS {LANGUAGE} on {device}", flush=True)
    processor = AutoProcessor.from_pretrained(args.model, revision=args.revision, target_lang=LANGUAGE)
    model = Wav2Vec2ForCTC.from_pretrained(args.model, revision=args.revision, use_safetensors=True)
    model.load_adapter(LANGUAGE, revision=args.revision, use_safetensors=True)
    model.config.ctc_loss_reduction = "mean"
    model.config.ctc_zero_infinity = True
    model.config.layerdrop = 0.0
    model.config.apply_spec_augment = False
    model.to(device).requires_grad_(False)
    if args.eval_adapter is not None:
        compare_heldout(args, model, processor, train, validation, device, prepared_report)
        return
    adapter = model._get_adapters()
    if not any(name.startswith("wav2vec2.") for name in adapter):
        raise ValueError("No language-adapter tensors found")
    for parameter in adapter.values():
        parameter.requires_grad_(True)
    if use_cuda:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    labels, excluded, changed = select_training_labels(train, processor.tokenizer, args.label_policy)
    indices = list(labels)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in adapter.values())
    print(f"Trainable parameters: {trainable_params:,}/{total_params:,}. Usable clips: {len(labels)}/{len(train)}.", flush=True)
    args.output_dir.mkdir(parents=True)
    summary_path = args.output_dir / "metrics.json"
    summary = {
        "model": args.model, "revision": args.revision, "language": LANGUAGE,
        "device": torch.cuda.get_device_name(0) if use_cuda else "cpu",
        "training_precision": "bf16 autocast" if use_bf16 else "fp32", "seed": args.seed,
        "learning_rate": args.learning_rate, "batch_size": args.batch_size,
        "dataset": prepared_report, "label_policy": args.label_policy, "train_labels_changed": len(changed),
        "trainable_parameters": trainable_params, "total_parameters": total_params,
        "train_clips_used": len(labels), "train_clips_excluded_for_labels": excluded,
        "validation_clips": len(validation), "epochs": [],
    }
    summary["baseline"] = evaluate(model, processor, validation, device, args.output_dir / "baseline.csv")
    write_summary(summary_path, summary)
    print(f"Baseline validation: {summary['baseline']}", flush=True)

    optimizer = torch.optim.AdamW(adapter.values(), lr=args.learning_rate)
    step = 0
    seen_indices = set()
    best_cer = float("inf")
    for epoch in range(1, args.epochs + 1):
        random_order.shuffle(indices)
        model.train()
        loss_sum = 0.0
        updates = 0
        for start in range(0, len(indices), args.batch_size):
            batch_ids = indices[start:start + args.batch_size]
            audio = [decode_audio(train[i]["audio_quz"]) for i in batch_ids]
            inputs = processor(audio, sampling_rate=SAMPLING_RATE, padding=True, return_tensors="pt",
                               return_attention_mask=True).to(device)
            targets = pad_sequence([labels[i] for i in batch_ids], batch_first=True, padding_value=-100).to(device)
            optimizer.zero_grad(set_to_none=True)
            with (torch.autocast(device_type="cuda", dtype=torch.bfloat16) if use_bf16 else nullcontext()):
                loss = model(**inputs, labels=targets).loss
            if not torch.isfinite(loss).item():
                raise RuntimeError(f"Non-finite CTC loss at step {step + 1}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.values(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            seen_indices.update(batch_ids)
            step += 1
            updates += 1
            loss_sum += loss.item()
            if step == 1 or step % 10 == 0:
                print(f"Epoch {epoch}, step {step}, CTC loss {loss.item():.4f}", flush=True)
            if args.max_steps is not None and step >= args.max_steps:
                break

        metrics = evaluate(model, processor, validation, device, args.output_dir / f"epoch-{epoch}.csv")
        summary["epochs"].append({"epoch": epoch, "optimizer_steps": step, "mean_training_loss": loss_sum / updates,
                                  "unique_train_clips_seen": len(seen_indices), "validation": metrics})
        cer = metrics["cer_with_apostrophes_pct"]
        if cer < best_cer:
            best_cer = cer
            path = args.output_dir / f"adapter.{LANGUAGE}.safetensors"
            temp_adapter = path.with_suffix(".tmp")
            save_file({k: p.detach().cpu().contiguous() for k, p in adapter.items()}, str(temp_adapter))
            temp_adapter.replace(path)
            summary["best_trained_epoch"] = epoch
            summary["best_trained_cer_delta_pp"] = round(cer - summary["baseline"]["cer_with_apostrophes_pct"], 2)
        if epoch == args.save_best_at_epoch:
            checkpoint = args.output_dir / f"adapter-through-{epoch}.{LANGUAGE}.safetensors"
            shutil.copyfile(args.output_dir / f"adapter.{LANGUAGE}.safetensors", checkpoint)
            summary["budget_checkpoint"] = {"through_epoch": epoch, "selected_epoch": summary["best_trained_epoch"],
                                            "filename": checkpoint.name}
        write_summary(summary_path, summary)
        print(f"Epoch {epoch} validation: {metrics}", flush=True)
        if args.max_steps is not None and step >= args.max_steps:
            break
    print(f"Results saved to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
