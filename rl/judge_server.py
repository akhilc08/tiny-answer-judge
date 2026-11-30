"""Serve any judge from judges/backends.py over HTTP for the GRPO reward, micro-batching concurrent requests.

  python rl/judge_server.py --judge lm:Qwen/Qwen3.5-2B@/data/judges/qwen35-2B --port 8200
  POST /judge {"rows": [{"question": ..., "refs": [...], "candidate": ...}]} -> {"p": [P(equivalent), ...]}
"""
import argparse, json, queue, sys, threading, time, traceback
from concurrent.futures import Future
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "judges"))
from backends import make_judge  # noqa: E402


def score_robust(judge, rows, tries=4):
    """Score rows; on failure (e.g. CUDA OOM while the trainer shares the GPU) log it, free cached memory,
    wait, and retry in smaller chunks, so one memory spike doesn't kill a GRPO run."""
    for k in range(tries):
        try:
            if k == 0:
                return judge.score(rows)
            n = max(1, len(rows) // 2 ** k)
            return [p for i in range(0, len(rows), n) for p in judge.score(rows[i:i + n])]
        except Exception:
            traceback.print_exc(); sys.stderr.flush()
            if k == tries - 1:
                raise
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:
                pass
            time.sleep(5 * 2 ** k)


def batcher(judge, q, max_batch, wait, stats):
    while True:
        items = [q.get()]
        t = time.time() + wait
        while len(items) < max_batch and (rem := t - time.time()) > 0:
            try:
                items.append(q.get(timeout=rem))
            except queue.Empty:
                break
        rows = [r for rs, _ in items for r in rs]
        try:
            t0 = time.time(); ps = score_robust(judge, rows); stats["n"] += len(rows); stats["s"] += time.time() - t0
            pos = 0
            for rs, f in items:
                f.set_result(ps[pos:pos + len(rs)]); pos += len(rs)
        except Exception as e:
            for _, f in items:
                f.set_exception(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", required=True); ap.add_argument("--port", type=int, default=8200)
    ap.add_argument("--max_batch", type=int, default=64); ap.add_argument("--wait", type=float, default=0.02)
    a = ap.parse_args()
    judge = make_judge(a.judge)
    q, stats = queue.Queue(), {"n": 0, "s": 0.0}
    threading.Thread(target=batcher, args=(judge, q, a.max_batch, a.wait, stats), daemon=True).start()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

        def do_GET(self):
            self._send(200, {"judge": a.judge, **stats, "api_cost_usd": getattr(judge, "cost", 0.0)})

        def do_POST(self):
            try:
                d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                f = Future(); q.put((d["rows"], f))
                self._send(200, {"p": f.result(timeout=600)})
            except Exception as e:
                self._send(500, {"error": repr(e)})

    print(f"judge ready on {a.port}: {a.judge}", flush=True)
    class Server(ThreadingHTTPServer):
        request_queue_size = 4096  # many concurrent rollouts; the default backlog of 5 resets connections
        daemon_threads = True
    Server(("0.0.0.0", a.port), H).serve_forever()


if __name__ == "__main__":
    main()
