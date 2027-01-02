# Estimate: GPT-5.5 via OpenRouter on the test set (Phase 4 baseline)

**Status: estimate only. Nothing has been sent.** A paid run needs your approval of a budget (TRAINING_PLAN.md).

**What would be sent:**
- **Images:** the same 150 held-out test images the v0 trained model was graded on (1,024 px long side).
- **Prompt:** the same system and user prompt (`src/floorgraph/prompts.py`).
- **Grading:** the same grader (region grade first, one-to-one second; strict and format repaired), so GPT-5.5 lands in the same tables as the trained and untrained Qwen3.5-4B.

## Prices (OpenRouter, checked 2027-01-01)

| | Input | Output |
|---|---|---|
| `openai/gpt-5.5` | $5 / M tokens | $30 / M tokens |
| `openai/gpt-5.5:batch` (asynchronous) | $2.50 / M | $15 / M |

- **Images:** billed as input, in 32×32-pixel patches times 1.2 for GPT-5.5, at "high" detail.
- **Reasoning tokens** count as output.

## Tokens per image

| Part | Tokens | How it's counted |
|---|---|---|
| Image (1,024 × ~760 px) | ~920 | 32 × 24 patches × 1.2 |
| System + user prompt (~2,000 characters) | ~520 | ~4 characters per token |
| **Input total** | **~1,450** | |
| Answer (the JSON) | ~1,200 on average; ~2,000 on large plans | From our answers: 2,900 characters on average, coordinate-heavy JSON at ~2.5 characters per token |
| Reasoning (hidden, billed as output) | 0 to 15,000+ | Depends on the reasoning setting; the biggest unknown |

## Cost for the 150 test images

Input: 150 × 1,450 ≈ 0.22 M tokens ≈ **$1.10**, whatever the setting.

| Reasoning setting | Output per image (answer + reasoning) | Output total | **Total, standard** | Total, batch |
|---|---|---|---|---|
| None / minimal | ~1,200 | 0.18 M | **≈ $6.50** | ≈ $3.30 |
| Low | ~3,200 | 0.48 M | **≈ $15.50** | ≈ $7.80 |
| Medium (default) | ~7,200 | 1.08 M | **≈ $33.50** | ≈ $16.80 |
| High | ~16,000 | 2.43 M | **≈ $74** | ≈ $37 |

The reasoning lengths are assumptions, not measurements. A 5-image pilot would measure them.

## Proposed plan and budget

1. **Pilot:** 5 test images at medium reasoning. About $1–2; it measures real input, answer and reasoning tokens, and checks that answers parse.
2. **Full test set:** one reasoning setting (medium suggested), standard endpoint, resumable like `predict.py`. Answers that are cut off or fail are retried once.
3. **Grade** with the existing scripts and add GPT-5.5 to the before/after tables and the inspector.

**Suggested cap: $50** for the pilot plus the full test set at medium reasoning, including about 30% for retries and longer reasoning than assumed.
- The pilot's measurement would be reported back before the full run.
- The run would stop itself if spending passed the cap.
- Adding the 60 validation images would cost about 40% more; it isn't needed, since test is the held-out set.

## Before sending

- **Data:** CubiCasa5K is CC BY-NC 4.0 (research use). Sending test images to OpenAI for inference is a research use. I'd set OpenRouter's data policy to exclude providers that train on inputs or retain them.
- **Key:** an OpenRouter API key with a spending limit set on the key itself, as a second guard.
- **No model choice is made here:** this estimate covers only GPT-5.5. Other Phase 4 models would each need their own line.

Sources:
- [OpenRouter: GPT-5.5](https://openrouter.ai/openai/gpt-5.5)
- [OpenRouter: GPT-5.5 (batch)](https://openrouter.ai/openai/gpt-5.5-20260423:batch)
- [OpenAI: Images and vision (image token counting)](https://developers.openai.com/api/docs/guides/images-vision)

## Pilot results (run 2027-01-01, approved cap $5)

Five test images, one per size and style, each with the median room count of its group: 19, 44, 54, 79 and 116. Model: GPT-5.5 via OpenRouter, pinned to OpenAI, data collection denied, medium reasoning, output capped at 24,000 tokens, sent one at a time with the cost checked after each.

**Spent: $0.97 in total** ($0.17–0.24 per image). OpenRouter's reported costs are in `runs/test/out_gpt55_pilot.csv.costs.csv`.

| Image | Plan | Input tokens | Output tokens (reasoning) | Seconds | Cost |
|---|---|---|---|---|---|
| 19 | small, original | 1,334 | 6,142 (5,629) | 71 | $0.19 |
| 44 | small, clean | 1,334 | 5,416 (5,126) | 69 | $0.17 |
| 54 | medium, original | 988 | 5,807 (5,030) | 68 | $0.18 |
| 79 | medium, clean | 988 | 7,880 (7,201) | 95 | $0.24 |
| 116 | large, original | 1,564 | 6,051 (3,601) | 60 | $0.19 |

**Quality on these 5 images** (region grade; indicative only, 5 images):

| | GPT-5.5 | Trained Qwen3.5-4B (3080) |
|---|---|---|
| Valid JSON, format as asked | 5 of 5 | 5 of 5 |
| Rooms F1 | 0.40 | 0.74 |
| Room types correct | 58% | 86% |
| Connections F1 | 0.32 | 0.64 |

- GPT-5.5 follows the format perfectly, but places rooms less accurately. Its matched rooms overlap the true outlines by 0.73 on average, against 0.90 for the trained model on the whole test set.
- On image 54 it scored zero: none of its rooms landed on the true ones.
- For reference, the untrained Qwen3.5-4B scores rooms F1 0.10 on the full test set (format repaired).

**Updated projection for the full test set** (150 images, medium reasoning): about $0.19 per image, so **about $29**, or about $35 with retries. This is within the suggested $50 cap. Not started: it needs your go-ahead.

## Second batch: 10 images stratified by plan complexity (run 2027-01-01, new cap $5)

Ten more test images, one from each of ten equal bins of room count (5 to 25 rooms), with styles alternating: 18, 38, 16, 78, 56, 94, 64, 137, 101 and 134. Same settings as the first batch.

**Spent: $2.21** ($0.12–0.29 per image); costs are in `runs/test/out_gpt55_pilot2.csv.costs.csv`.

**Both batches:** 15 images, **$3.18 in total**, $0.21 per image on average.
- Full test set projection: **about $32**, or about $38 with retries. Not started.
- Results are in the main report's new section, "A frontier model for comparison: GPT-5.5": rooms F1 0.66 against 0.87 for the trained model, and connections F1 0.52 against 0.80.
