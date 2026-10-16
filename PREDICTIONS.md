# Predictions (written before running)
- On AE test, token F1 (tuned threshold) ~84%, EM ~54% (paper numbers), xVerify-0.5B zero-shot ~85-88%,
  a LoRA-tuned Qwen3-0.6B ~88-90% (BEM 89.4%).
- Gaming probes (programmatic): hedged "A, B, or C" containing gold and verbose answers containing gold:
  F1 gives partial credit (gameable); EM rejects; xVerify likely accepts some hedges (I guess 20-50% accept rate).
- Kill if: xVerify-0.5B already >=89% on AE test AND rejects >=95% of gaming probes (then the tiny-judge contribution is gone),
  or if GRPO on the laptop is infeasible (>3 min/step at the 2609.28765 config scaled down) so the downstream RL
  result can't be produced before the deadline.
