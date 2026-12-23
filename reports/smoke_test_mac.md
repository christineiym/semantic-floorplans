# Smoke test on the Mac (Phase 5)

**Date:** 2026-12-22. **Machine:** Apple M3 Pro (18-core GPU), 36 GB. **Stack:** MLX 0.33.0, mlx-vlm 0.8.6. **Model:** `Qwen/Qwen3.5-4B` (Apache-2.0), downloaded to `checkpoints/qwen3.5-4b/`. **Setup:** LoRA rank 64 / alpha 128 on the language model, vision tower frozen, loss on the answer only, gradient checkpointing, batch 1, `max_seq_length` 6144.

**Verdict:** the pipeline works end to end and can learn. Training here is far too slow for a real run, and two settings need to change for the GPU run.

## Results

| Run | Setting | Outcome |
|---|---|---|
| 20 steps, 51 records (`runs/smoke_mlx/config.yaml`) | lr 1e-4, warmup 2, default clipping | Ran fine; peak memory 24.6 GB. Training loss noisy (0.31–0.51, no clear trend at batch 1); validation loss 0.368 → 0.355 from step 10 to 20. |
| Overfit 4 records, 30 steps (`overfit/`) | lr 2e-4, no warmup | **Diverged:** loss spikes to 7.6 at step 4 and to 19.8 at step 18. |
| Overfit 4 records, 40 steps (`overfit2/`) | lr 5e-5, warmup 3, **grad clip 1.0** | **Learns cleanly:** training loss 0.42 → 0.01; validation on the same records 0.173 → 0.012, token accuracy 99.7%. |

**Masking is right.** Training covers the answer only: in step 1, 3,249 tokens were processed and 1,779 trained, which is the total minus 864 image tokens and the 604-token prompt.

## Speed and memory

**Training:** about 75–90 processed tokens per second end to end, and 20–55 s per example.
- One epoch of the full set (41,450 records × about 2,700 tokens ≈ 112M tokens) would take **about 16 days** here. Three epochs would take about 7 weeks.
- This is slower than my earlier estimate of about 1.5 weeks per epoch, so the Mac is ruled out for real training.

**Memory:** 24.6 GB peak for a sequence of about 4,000 tokens. The longest records (about 6,000 tokens) would come close to the 36 GB limit.

**Generation:** about 13 tokens per second with greedy decoding. Grading the 150-image test set here would take about 5 hours. On a GPU with vLLM, it's minutes.

## Generation check

| Model | Validation images | Result |
|---|---|---|
| Base Qwen3.5-4B, thinking off | 3 | Valid JSON in the requested format, about 1,000 tokens, stops on its own. Geometry is poor: room F1 0.18 / 0 / 0, edge F1 0. Uses 8 sides on rectangles. |
| After 20 steps | 3 | Has learned the minified format and confidence 1.0, but invents a grid of rooms (`bedroom_1` … `bedroom_51`) until the 5,000-token cap, so the JSON never closes and nothing parses. |
| After overfitting 4 records | 2 of its training images (9 and 13 rooms) | Both reproduce the first few rooms almost exactly. Then one wrong vertex sends the model into a loop of side entries until the token cap. |

**The loop is a real risk for this output format.** Each room needs one side per polygon corner, which is a long, repetitive structure. With greedy decoding, one slip can turn into an endless side list. Fuller training should make it rare, but evaluation should guard against it:
1. **Partial-JSON salvage in the grader.** Score the complete rooms before a truncated tail, and count truncations separately. This changes scoring, so it's your call.
2. **Generation length cap.** `max_tokens` around 5,000 already bounds the cost.
3. **Constrained JSON decoding at serving time.** vLLM supports guided JSON, for example. It keeps the output well-formed but doesn't stop a model from repeating sides.
4. **Count in the reward.** Stage 2 (GRPO) can penalise a wrong side count directly.

## Settings to carry into the GPU config

- **Learning rate:** 5e-5, with gradient clipping at 1.0 and 3% warmup. The plan's 1e-4 without clipping was unstable here.
- **Effective batch:** 16 via gradient accumulation, instead of the 1 used here. Batch 1 is very noisy.
- **Epochs:** 1 over the augmented set (each plan 10 times), evaluating on `runs/val` with the grader every quarter epoch, and keeping the best checkpoint by `edge_f1` and `room_f1`.
- **Chat format:** the base model's own template with thinking off. Train and serve with the same empty `<think></think>` block. MLX does this, and the LLaMA-Factory config must match.
