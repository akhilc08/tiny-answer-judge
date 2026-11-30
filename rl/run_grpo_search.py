"""GRPO for a Wikipedia-search agent on MuSiQue train (2609.28765 setup) with a pluggable reward, on NeMo-RL.

  uv run python /work/rl/run_grpo_search.py --config /work/rl/grpo_search.yaml env.search.cfg.reward=f1fmt grpo.seed=42
Mirrors NeMo-RL's examples/run_grpo_sliding_puzzle.py; only the data and the environment differ.
"""
import argparse, json, os, pprint, sys, time
from pathlib import Path

from omegaconf import OmegaConf
from torch.utils.data import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
import search_core as sc  # noqa: E402
from search_env import SearchEnv  # noqa: E402

from nemo_rl.algorithms.grpo import MasterConfig, grpo_train, setup  # noqa: E402
from nemo_rl.algorithms.utils import get_tokenizer, set_seed  # noqa: E402
from nemo_rl.distributed.virtual_cluster import init_ray  # noqa: E402
from nemo_rl.models.generation import configure_generation_config  # noqa: E402
from nemo_rl.utils.config import load_config, parse_hydra_overrides, register_omegaconf_resolvers  # noqa: E402
from nemo_rl.utils.logger import get_next_experiment_dir  # noqa: E402
from nemo_rl.utils.outdated_config_checks import check_outdated_config  # noqa: E402
from nemo_rl.data_plane.factory import maybe_configure_data_plane_env  # noqa: E402

TASK = "search"


class SearchDataset(Dataset):
    def __init__(self, path, tok, prompt, thinking, limit=None):
        self.rows = [json.loads(l) for l in open(path)][:limit]
        self.tok, self.prompt, self.thinking = tok, prompt, thinking

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        text = sc.render_prompt(self.tok, r["question"], self.prompt, self.thinking)
        ids = self.tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
        return {"message_log": [{"role": "user", "content": text, "token_ids": ids}], "length": len(ids),
                "extra_env_info": {"question": r["question"], "golds": list(r["golden_answers"]), "turn": 0},
                "loss_multiplier": 1.0, "idx": i, "task_name": TASK, "stop_strings": None}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True)
    args, overrides = ap.parse_known_args()
    register_omegaconf_resolvers()
    config = load_config(args.config)
    if overrides:
        config = parse_hydra_overrides(config, overrides)
    config = OmegaConf.to_container(config, resolve=True)
    env_cfg = dict(config["env"][TASK]["cfg"])
    train_path = config.pop("search_data")["train"]
    check_outdated_config(config)
    config = MasterConfig(**config)
    pprint.pprint(config); pprint.pprint(env_cfg)
    config.logger["log_dir"] = get_next_experiment_dir(config.logger["log_dir"])
    maybe_configure_data_plane_env(config.data_plane)
    init_ray(); set_seed(config.grpo.seed)
    tok = get_tokenizer(config.policy["tokenizer"])
    config.policy["generation"] = configure_generation_config(config.policy["generation"], tok)
    env_cfg.setdefault("audit_log", os.path.join(config.logger["log_dir"], "episodes.jsonl"))
    env = SearchEnv.options(num_gpus=0).remote(env_cfg)
    ds = SearchDataset(train_path, tok, env_cfg.get("prompt", sc.DEFAULT_PROMPT), bool(env_cfg.get("thinking", False)))
    print(f"train rows {len(ds)}; example prompt:\n{ds[0]['message_log'][0]['content']}", flush=True)
    (policy, gen, _gym, cluster, dl, val_dl, loss_fn, logger, ckpt, state, master, *_rest) = setup(config, tok, ds, None)
    grpo_train(policy, gen, dl, val_dl, tok, loss_fn, {TASK: env}, None, logger, ckpt, state, master)


if __name__ == "__main__":
    main()
