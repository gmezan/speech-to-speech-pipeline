# Translation model results so far

Status as of 2026-11-18. Covers `nlp/translation/`'s NLLB-200 LoRA fine-tune
for Quechua Collao (`quz`, tagged as the real pretrained `quy_Latn`/
Ayacucho-Chanka code — see "The `quy_Latn` fix" below) ↔ Spanish.

## Timeline / key events

1. **Initial 3 epochs (`epoch-1/2/3`), trained on JW300 only** — but tagged
   Quechua as `quz_Latn`, which isn't a real pretrained NLLB code (verified:
   it resolves to the tokenizer's UNK token id). Every "Quechua" example was
   effectively tagged with UNK instead of a real language marker.
2. **The `quy_Latn` fix** — switched the project's language-code constant
   from the fictitious `quz_Latn` to the real pretrained code `quy_Latn`
   (Ayacucho/Chanka Quechua, the closest available). `epoch-1` and
   `epoch-2` were retrained from scratch with the fix and their tags moved
   to the new commits. **`epoch-3` was never retrained — it's still the
   original broken run and is excluded from the results below.**
3. **Training data diversified** — merged 45,686 genuinely new, non-JW300
   rows (Cusco general-domain history/culture/folklore text, from
   `pollitoconpapass/cuzco-quechua-translation-spanish`, after filtering out
   rows recycled from JW300 and deduping against the existing corpus) into
   the training set, alongside clean-text normalization. Corpus grew from
   136,589 → 182,275 rows (~75% JW300 / ~25% general-domain by row count).
   A new `diversified-epoch-1/2` tag series was trained on this mix,
   starting fresh from the base model (not continuing from `epoch-2`), so
   it's directly comparable to the original JW300-only run.
4. **Golden (medical-domain, out-of-domain) eval set rebuilt** — from 61
   text-only rows to 199 rows with real 16kHz audio and native
   `train`/`validation`/`test` splits
   ([`LosQuechuas/quechua-spanish-parallel-golden`](https://huggingface.co/datasets/LosQuechuas/quechua-spanish-parallel-golden)).
   All golden-set numbers below use the full 199 rows pooled across all
   three splits (not broken down by split — this project never trains on
   this dataset, so there's no held-out discipline to preserve).

## Model sizes

| model | params | disk (fp32 / fp16) |
|---|---:|---|
| `facebook/nllb-200-distilled-600M` (current base) | ~615M | 2.46GB / 1.23GB |
| `facebook/nllb-200-distilled-1.3B` (candidate next step) | ~1.37B | 5.48GB / 2.74GB |

Every fine-tuned checkpoint below (`epoch-*`, `diversified-epoch-*`) is
LoRA-merged back into `distilled-600M`, so it's byte-for-byte the same
size/architecture as that base — only the weights differ. None of this
project's fine-tunes use the 1.3B base yet (see "Next steps").

## In-domain results (JW300 `test` split, 12,671-17,242 rows depending on corpus version)

Source: [`gmezan/nllb-quechua-spanish`](https://huggingface.co/gmezan/nllb-quechua-spanish)'s
model card, published per-tag by `evaluation/publish_model_card.py`.

| model | train data | spa→quy BLEU / chrF++ | quy→spa BLEU / chrF++ |
|---|---|---|---|
| `epoch-1` | JW300 only (136,589 rows) | 7.39 / 32.08 | 12.78 / 31.21 |
| `epoch-2` | JW300 only (136,589 rows) | 8.99 / 33.35 | 14.46 / 32.30 |
| `diversified-epoch-1` | JW300 + Cusco general-domain (182,275 rows) — ALL | 7.16 / 28.47 | 11.54 / 28.39 |
| `diversified-epoch-1` | — JW300 subset only (12,742 rows) | 8.97 / 33.26 | 14.35 / 32.25 |
| `diversified-epoch-2` | JW300 + Cusco general-domain (182,275 rows) — ALL | 7.54 / 29.27 | 11.98 / 28.78 |
| `diversified-epoch-2` | — JW300 subset only (12,742 rows) | 9.49 / 34.22 | 14.84 / 32.66 |

`epoch-3` omitted — never retrained with the `quy_Latn` fix, not a valid
data point (its own model card entry literally shows `quz_Latn` direction
labels, confirming it's the original broken run).

**Takeaway:** both tracks improve steadily epoch over epoch. The
diversified track's JW300-subset score (e.g. `diversified-epoch-2`:
9.49/34.22 spa→quy) now **exceeds** the JW300-only track's equivalent-epoch
score (`epoch-2`: 8.99/33.35) — one epoch of the 75/25 mix already matches
or beats two epochs of pure JW300, despite seeing less raw JW300 volume.
The diverse data isn't just adding a new domain, it appears to improve
in-domain performance too.

## Out-of-domain results (golden medical set, 199 rows, all splits pooled)

Source: `evaluation/compare_models_golden.py`, run 2026-11-17.

| model | spa→quy BLEU / chrF++ | quy→spa BLEU / chrF++ |
|---|---|---|
| `nllb-200-distilled-600M` (untrained base) | 3.72 / 28.02 | 14.75 / 35.17 |
| **`nllb-200-distilled-1.3B` (untrained base)** | 3.35 / **31.17** | **18.25** / **38.93** |
| `epoch-1` | 1.89 / 27.72 | 13.32 / 34.25 |
| `epoch-2` | 3.00 / 28.73 | 14.38 / 35.05 |
| `diversified-epoch-1` | 3.55 / 28.18 | 14.56 / 35.22 |
| `diversified-epoch-2` | 4.01 / 29.78 | 14.89 / 35.41 |

**Takeaways:**
- Within fine-tunes, the diversified track beats the JW300-only track on
  every number here too — the general-domain data is helping
  generalization, not just adding noise.
- **The untrained `distilled-1.3B` base beats every 600M fine-tune on
  chrF++ in both directions**, and on `quy→spa` BLEU too. Scaling up the
  base model generalizes further out-of-domain than any amount of 600M
  fine-tuning tried so far — a bigger lever than more epochs or more data
  at the current model size.

## 1.3B VRAM feasibility (Colab T4 smoke test)

Confirmed via `infra/colab_vram_smoketest_1.3b.ipynb` on a real T4 (same
chip as each of Kaggle's two) — 10 training steps + a forced eval/
`generate()` pass, LoRA config and training args identical to the real
recipe:

| `--per-device-train-batch-size` | peak reserved | headroom (of 15.6GB) | `train_samples_per_second` |
|---:|---:|---:|---:|
| 8 | 11.20GB | 4.44GB | 11.4 |
| 12 | 11.23GB | 4.41GB | 18.4 |
| 16 | 15.38GB | 0.25GB | 11.1 |

**Memory doesn't scale linearly with batch size here** — flat from 8→12,
then a steep jump 12→16 (PyTorch's caching allocator and cuDNN/cuBLAS
kernel selection can have threshold-like behavior; not worth predicting
analytically, test empirically instead, same as this).

**Decision: use `--per-device-train-batch-size 12`.** It's a strict
improvement over 8 — same safety margin (~4.4GB headroom either way), but
~62% higher throughput and less noisy gradients from the larger batch.
16 is ruled out — 0.25GB headroom is too thin to trust over a real
multi-hour run (longer exposure to worst-case batch compositions and
allocator fragmentation than this 10-step test had). No reason to probe
13-15 — 12 already delivers the two things that matter (speed, gradient
stability) without gambling near the observed cliff.

**Correction — batch=12 still OOM'd on Kaggle's real 2-GPU box.** The
Colab test above is single-GPU; Kaggle gives 2 T4s, and `Trainer`
auto-wraps multiple visible GPUs with legacy `DataParallel`, which makes
**GPU 0 the gather destination** for every other GPU's forward outputs and
backward gradients — it structurally uses *more* memory than GPU 1, not
the same amount (confirmed from the OOM traceback:
`torch/nn/parallel/_functions.py`'s `reduce_add_coalesced`, and the error
specifically naming GPU 0). A single-GPU test can't catch this asymmetry
— there's nothing to gather from with only one GPU. **Fix: force
single-GPU training** (`CUDA_VISIBLE_DEVICES=0`, set before any `import
torch`) in `infra/kaggle_train_1.3b_diversified.ipynb`, reusing the
already-validated-safe single-GPU config exactly rather than guessing an
untested 2-GPU batch size on real Kaggle quota. Trade-off: no
`DataParallel` speedup, so expect this run to take longer per epoch than
the param-count ratio to 600M alone would suggest — losing the second GPU
on top of the bigger model and smaller batch size.

## 1.3B golden-set results (284-row set) and compressed `1.3b-diversified-epoch-2`

Source: `infra/kaggle_eval_golden_1.3b.ipynb` (T4), run 2026-12-15, after the
golden set grew 199 -> 284 rows -- not comparable to the 199-row table above.

| model | spa→quy BLEU / chrF++ | quy→spa BLEU / chrF++ |
|---|---|---|
| `nllb-200-distilled-1.3B` (untuned base) | 2.70 / 28.94 | **15.79** / **35.24** |
| `1.3b-diversified-epoch-1` | 3.66 / 31.06 | 14.95 / 34.35 |
| **`1.3b-diversified-epoch-2`** | **4.42** / **31.80** | 15.57 / 34.26 |
| `1.3b-diversified-epoch-3` | 4.33 / 31.77 | 15.57 / 34.22 |

**Chosen: `1.3b-diversified-epoch-2`** -- best spa→quy (+2.9 chrF++ over the
base), within noise of the base on quy→spa, and epoch 3 adds nothing.

Compressed variants of it, exported by `nlp/translation/export_compressed.py`
and published as their own tags (each on an `export/<tag>` branch; `main`
untouched). Scored locally with `compare_models_golden.py` (Mac, 2026-12-15):

| tag | size | spa→quy BLEU / chrF++ | quy→spa BLEU / chrF++ |
|---|---:|---|---|
| `1.3b-diversified-epoch-2` (fp32) | 5.48GB | 4.42 / 31.80 | 15.57 / 34.26 |
| `1.3b-diversified-epoch-2-fp16` | 2.74GB | 4.42 / 31.79 | 15.25 / 34.10 |
| `1.3b-diversified-epoch-2-ct2-int8` (CTranslate2) | 1.38GB | 4.44 / 31.53 | 15.63 / 34.68 |

All within ±0.4 of fp32 -- noise at 284 rows; no measurable quality loss.
Speed on 64 sentences, separate processes (M-series Mac): fp32 MPS 7.5
sent/s, fp16 MPS 11.4 sent/s, int8 CTranslate2 **CPU** 6.8 sent/s -- the
int8 variant makes CPU-only serving about as fast as fp32 on the Apple GPU.
(Scoring several 1.3B models in one `compare_models_golden.py` process on a
19GB Mac swaps heavily and slows everything ~5-30x -- trust the scores from
such a run, not its speeds.) `app/playground.py` now defaults to the fp16 tag.

## Next steps

- **Fine-tune `distilled-1.3B`** on the diversified dataset, single-GPU,
  at `--per-device-train-batch-size 12` (confirmed to fit on one T4, see
  above — the first 2-GPU attempt OOM'd, see the correction above) — the
  untrained-1.3B result earlier suggests this combination could beat
  everything tried so far.
- **No medical-domain training data exists anywhere** (checked HF Hub,
  OPUS, AmericasNLP) — the golden set is likely the only `quz` medical
  text in existence. Closing this gap would need original data collection,
  not another dataset search.
- `epoch-3` should either be retrained with the fix or have its tag
  removed/relabeled to avoid future confusion with a stale, invalid
  checkpoint.
