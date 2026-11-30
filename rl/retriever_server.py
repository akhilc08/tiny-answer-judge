"""Dense Wikipedia-2018 retriever as in 2609.28765: E5-base-v2 queries, IVF4096-SQ8 FAISS index, top-5.

Concurrent requests are micro-batched for the encoder. Passages are read from the decompressed corpus by byte offset.
  python rl/retriever_server.py --index /data/wiki18/e5_IVF4096_SQ8.index --corpus /data/wiki18/wiki-18.jsonl --port 8100
  POST /search {"queries": ["..."], "k": 5} -> {"passages": [["Title: ...\\n...", ...], ...]}
"""
import argparse, json, mmap, os, queue, threading, time
from concurrent.futures import Future
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np


def line_offsets(path):
    cache = path + ".offsets.npy"
    if os.path.exists(cache):
        return np.load(cache)
    offs, pos = [], 0
    with open(path, "rb") as f:
        for line in f:
            offs.append(pos); pos += len(line)
    offs = np.array(offs, dtype=np.int64); np.save(cache, offs)
    return offs


class Retriever:
    def __init__(self, index, corpus, nprobe, device, threads):
        import faiss, torch
        from transformers import AutoModel, AutoTokenizer
        faiss.omp_set_num_threads(threads); torch.set_num_threads(threads)
        self.torch = torch
        self.index = faiss.read_index(index)
        faiss.extract_index_ivf(self.index).nprobe = nprobe
        self.offs = line_offsets(corpus)
        assert len(self.offs) == self.index.ntotal, (len(self.offs), self.index.ntotal)
        self.fh = open(corpus, "rb")
        self.mm = mmap.mmap(self.fh.fileno(), 0, access=mmap.ACCESS_READ)
        self.tok = AutoTokenizer.from_pretrained("intfloat/e5-base-v2")
        self.enc = AutoModel.from_pretrained("intfloat/e5-base-v2").to(device).eval()
        if device != "cpu":
            self.enc = self.enc.half()
        self.device = device

    def encode(self, queries):
        torch = self.torch
        b = self.tok([f"query: {q}" for q in queries], padding=True, truncation=True, max_length=256,
                     return_tensors="pt").to(self.device)
        with torch.no_grad():
            h = self.enc(**b).last_hidden_state
            m = b["attention_mask"].unsqueeze(-1).to(h.dtype)
            e = (h * m).sum(1) / m.sum(1)
            e = torch.nn.functional.normalize(e.float(), dim=-1)
        return e.cpu().numpy()

    def doc(self, i):
        start = int(self.offs[i]); end = int(self.offs[i + 1]) if i + 1 < len(self.offs) else len(self.mm)
        return json.loads(self.mm[start:end])["contents"]

    def search(self, queries, k):
        _, ids = self.index.search(self.encode(queries), k)
        return [[self.doc(int(i)) for i in row if i >= 0] for row in ids]


def batcher(ret, q, max_batch, wait):
    while True:
        items = [q.get()]
        t = time.time() + wait
        while len(items) < max_batch and (rem := t - time.time()) > 0:
            try:
                items.append(q.get(timeout=rem))
            except queue.Empty:
                break
        flat = [s for qs, k, f in items for s in qs]
        kmax = max(k for _, k, _ in items)
        try:
            res = ret.search(flat, kmax); pos = 0
            for qs, k, f in items:
                f.set_result([r[:k] for r in res[pos:pos + len(qs)]]); pos += len(qs)
        except Exception as e:
            for _, _, f in items:
                f.set_exception(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True); ap.add_argument("--corpus", required=True)
    ap.add_argument("--port", type=int, default=8100); ap.add_argument("--nprobe", type=int, default=64)
    ap.add_argument("--device", default="cpu"); ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--max_batch", type=int, default=64); ap.add_argument("--wait", type=float, default=0.01)
    a = ap.parse_args()
    ret = Retriever(a.index, a.corpus, a.nprobe, a.device, a.threads)
    q = queue.Queue()
    threading.Thread(target=batcher, args=(ret, q, a.max_batch, a.wait), daemon=True).start()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

        def do_GET(self):
            self._send(200, {"ok": True, "ntotal": ret.index.ntotal})

        def do_POST(self):
            try:
                d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                f = Future(); q.put((list(d["queries"]), int(d.get("k", 5)), f))
                self._send(200, {"passages": f.result(timeout=300)})
            except Exception as e:
                self._send(500, {"error": repr(e)})

    print(f"retriever ready on {a.port}: {ret.index.ntotal} passages, nprobe {a.nprobe}", flush=True)
    class Server(ThreadingHTTPServer):
        request_queue_size = 4096  # many concurrent rollouts; the default backlog of 5 resets connections
        daemon_threads = True
    Server(("0.0.0.0", a.port), H).serve_forever()


if __name__ == "__main__":
    main()
