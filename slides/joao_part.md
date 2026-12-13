# Joao's part: Implementation + Experiment 1 (~2 min 30 s, 3 slides)

Assets in `slides/figures/`. GIFs are toy examples (made-up logits): label them so.

## Slide 1: Implementation (~45 s)

- Cached AR: target only, one token per pass.
- Cached SD: draft guesses γ tokens, target checks them in one pass.
- Rollback: rejected guesses are cut from both KV caches.
- Setup: RTX 2060, batch 1, FP16 weights / FP32 probabilities.

```text
draft: on | the | roof | of   ->  target: ✓ ✓ ✓ ✗  ->  correction "and"
```

## Slide 2: The question (~45 s)

- Visual: `temperature_sweep_overconfident.gif`.
- Paper uses the same temperature for both models.
- Idea: tune only the draft temperature to match the target.
- Free (no training) and safe (output distribution unchanged).
- Risk: temperature cannot fix a wrong token ranking.

## Slide 3: Results (~60 s)

- Visual: `exp1_overlap_tau.png` + `exp1_speedup_gamma.png`.
- SD works: ~1.35× faster than cached AR (~26% lower latency).
- τ = 1 is best: DistilGPT2 already matches GPT-2 Large.
- Larger γ: fewer target calls, but not faster (draft is expensive).
- Hand-off to Salva: draft cost limits the gain.

## Likely questions

- Correction: sample from `max(0, p − q)` normalized, so the output is exactly `p`.
- Theory vs measured: α ≈ 0.6, c ≈ 0.2 predicts ~1.4×; we measured 1.35×.
- Paper gets 2–3× because its draft costs ~2% of the target, ours ~20%.
