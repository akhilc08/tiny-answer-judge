"""Plain single-turn Claude calls through the local CLI (subscription; no API key).

ask(prompt, system, model) -> text. Backs off on rate/usage limits (60 s doubling,
cap 30 min). batch(prompts, ...) runs up to 8 in parallel and caches results to a
JSONL file keyed by (model, system, prompt) so reruns are free.
"""
import hashlib, json, subprocess, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

LIMIT_WORDS = ("rate limit", "usage limit", "overloaded", "429", "529", "limit reached", "quota")


def ask(prompt, system="You are a helpful assistant.", model="sonnet", timeout=600, max_wait=1800):
    cmd = ["claude", "-p", "--setting-sources", "", "--model", model, "--system-prompt", system,
           "--tools", "", "--no-session-persistence", "--output-format", "json"]
    wait = 60
    for attempt in range(12):
        try:
            p = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=timeout)
            out = json.loads(p.stdout) if p.stdout.strip().startswith("{") else {}
            if out and not out.get("is_error"):
                return out.get("result") or ""
            msg = (out.get("result") or p.stderr or p.stdout or "").lower()
        except subprocess.TimeoutExpired:
            msg = "timeout"
        if any(w in msg for w in LIMIT_WORDS) or attempt < 2:
            time.sleep(min(wait, max_wait)); wait *= 2
            continue
        return f"__ERROR__ {msg[:300]}"
    return "__ERROR__ gave up"


def _key(model, system, prompt):
    return hashlib.sha1(f"{model}\x00{system}\x00{prompt}".encode()).hexdigest()


def batch(prompts, system="You are a helpful assistant.", model="sonnet", cache=None, workers=8):
    cache = Path(cache) if cache else None
    done = {}
    if cache and cache.exists():
        for line in cache.read_text().splitlines():
            r = json.loads(line); done[r["k"]] = r["out"]
    lock = threading.Lock()

    def one(p):
        k = _key(model, system, p)
        if k in done:
            return done[k]
        out = ask(p, system, model)
        if cache and not out.startswith("__ERROR__"):
            with lock, cache.open("a") as f:
                f.write(json.dumps({"k": k, "out": out}) + "\n")
        return out

    with ThreadPoolExecutor(min(workers, 8)) as ex:
        return list(ex.map(one, prompts))
