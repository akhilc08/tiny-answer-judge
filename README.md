# tiny-answer-judge

Small answer-equivalence judges (0.4B–9B) used as the GRPO reward for a Qwen3.5-0.8B Wikipedia-search agent,
compared with the F1+format reward of [2609.28765](https://arxiv.org/abs/2609.28765). Everything is trained and
tested on existing datasets only (Google Answer Equivalence, EVOUNA, PEDANTS, the 7 Search-R1 QA benchmarks).

## Findings so far

- **Judges.** A LoRA-tuned Qwen3.5-2B judge reaches 92.1% on Google AE test (BEM: 89.4%). AE accuracy is
  saturated (every fine-tuned judge is at 90.6–92.1%), while EVOUNA separates them (classifiers ~77–81,
  0.8B LMs ~85–89, 4–9B ~91–92).
- **Hedging.** Every judge trained on AE accepts 56–94% of hedged answers ("d1, GOLD, or d2"). A one-answer rule
  (reject answers that list several candidates) brings every judge under 1%, at a cost of 0.3–1.8% of short
  correct answers.
- **Reward hacking.** Without a length limit, GRPO hacks small judges: with the 2B judge the policy learns
  sentence-length answers and held-out EM collapses from ~0.30 to ~0; with Kev-0.8B it learns to answer
  "Information not available". A 5-word answer cap keeps training stable for all 180 steps.
- **Downstream.** With the cap, the 0.8B judge reaches 0.348 average EM on the 7 benchmarks vs 0.346 for our
  F1+format reproduction (0.307 reported). One seed so far; seeds 43–44 are running.

Full tables and caveats: [`docs/results.md`](docs/results.md).

## Layout

| Path | What |
|---|---|
| `judges/` | Judge datasets (`data.py`), one interface for LM / encoder / API judges (`backends.py`), training (`train_lm.py`, `train_encoder.py`), evaluation (`evaluate.py`, `summarize.py`), the one-answer rule (`rule.py`), and the AWS lineup runner (`run_lineup.sh`). |
| `rl/` | Search-agent GRPO on NeMo-RL: task logic and rewards (`search_core.py`), the multi-turn environment (`search_env.py`), the training entry point and config (`run_grpo_search.py`, `grpo_search.yaml`), retriever and judge HTTP servers, the 7-benchmark eval (`eval_search.py`, `eval_ckpt.sh`, `sweep.sh`), the hacking audit (`audit.py`), and box setup / unattended run scripts. |
| `tests/` | CPU-only unit tests for the judge data, the rule and the search task logic. |
| `paper/` | Draft for the CHOMPS workshop at EACL 2027 (ACL style). |
| `docs/` | Results, prior-work check, the original idea and pre-registered predictions. |
| `legacy/mlx/` | The first prototype on Apple silicon (MLX): xVerify static check, a Qwen3-0.6B LoRA judge and a minimal GRPO loop. Kept for the early numbers in `docs/results.md`; run its scripts from inside that folder. |

## Running it

Tests (no GPU, no dependencies beyond Python 3):

```bash
python3 -m unittest discover tests
```

Judges (one GPU box, Deep Learning AMI):

```bash
bash judges/aws_setup.sh                      # venv + data
bash judges/run_lineup.sh A                   # Qwen LMs zero-shot and LoRA on AE (B, C: other judge families)
python3 judges/summarize.py runs/judges       # markdown table of every result file
```

Search-agent RL (NeMo-RL v0.8.0 container, `nvcr.io/nvidia/nemo-rl:v0.8.0`):

```bash
bash rl/prep_data.sh s3://<bucket>            # corpus, E5 index (IVF4096-SQ8), test sets, MuSiQue train
bash rl/box_setup.sh s3://<bucket>            # on each GPU box
bash rl/launch.sh f1fmt-s42 grpo.seed=42      # F1+format baseline
bash rl/launch.sh judge08bcap-s42 env.search.cfg.reward=judge env.search.cfg.one_answer_rule=true \
  env.search.cfg.max_answer_words=5 grpo.seed=42   # judge reward (start rl/judge_server.py first)
bash rl/sweep.sh judge08bcap-s42 180          # checkpoint sweep, then full eval of the best one
python3 rl/audit.py /data/runs/judge08bcap-s42 --window 20
```

`rl/train_box.sh` does all of this unattended on a fresh EC2 box from user data and powers off when done.
The scripts assume `/data` and `/work` mounts and an S3 bucket; adjust paths for other setups. NeMo-RL itself is
used unmodified (upstream commit `da067f1`); clone it into `ext/nemo-rl` if you want the source next to the code.
