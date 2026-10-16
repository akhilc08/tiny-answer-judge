# Tiny answer judge as the RL reward for search agents (Phase 1 idea 6)
~0.6B answer-equivalence judge trained on Google AE (+PEDANTS), hardened against reward gaming (hedged
multi-candidate answers, verbose answers containing gold), used as GRPO reward for a small search agent
(2609.28765 setup: Qwen3.5-0.8B, MuSiQue). Compare EM / F1 / F1+format / tiny judge / off-the-shelf xVerify-0.5B.
Small-model reason: reward is computed inside every GRPO step (hundreds of calls per step), next to the policy.
Prior work: novelty medium-low (TinyV 2505.14625-ish, 2505.22203 small verifiers get gamed). See prior_work.md.
