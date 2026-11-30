"""Build the 2609.28765 retrieval index: E5-base-v2 over Wikipedia-2018 (21M 100-word passages), IVF4096-SQ8 (inner product).

Starts from Search-R1's released E5 flat index of the same corpus and re-quantizes it; reports recall@5 of the
IVF index against the flat index on held-out stored vectors.
  python rl/build_index.py /data/wiki18/e5_Flat.index /data/wiki18/e5_IVF4096_SQ8.index
"""
import sys, time
import numpy as np, faiss

src, dst = sys.argv[1], sys.argv[2]
t0 = time.time()
flat = faiss.read_index(src)
n, d = flat.ntotal, flat.d
print(f"flat {n} x {d} metric {flat.metric_type} loaded {time.time()-t0:.0f}s", flush=True)
xb = faiss.rev_swig_ptr(faiss.downcast_index(flat).get_xb(), n * d).reshape(n, d)
rng = np.random.default_rng(0)
train = np.ascontiguousarray(xb[np.sort(rng.choice(n, 1_000_000, replace=False))])
quant = faiss.IndexFlatIP(d)
ivf = faiss.IndexIVFScalarQuantizer(quant, d, 4096, faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_INNER_PRODUCT)
ivf.train(train); print(f"trained {time.time()-t0:.0f}s", flush=True)
for s in range(0, n, 1_000_000):
    ivf.add(np.ascontiguousarray(xb[s:s + 1_000_000])); print(f"added {min(n, s+1_000_000)} {time.time()-t0:.0f}s", flush=True)
faiss.write_index(ivf, dst)
# recall@5 vs exact search, perturbed stored vectors as stand-in queries
q = np.ascontiguousarray(xb[rng.choice(n, 500, replace=False)] + rng.normal(0, 0.02, (500, d)).astype("float32"))
_, gt = flat.search(q, 5)
for nprobe in (16, 32, 64, 128):
    ivf.nprobe = nprobe; t = time.time(); _, I = ivf.search(q, 5)
    rec = np.mean([len(set(a) & set(b)) / 5 for a, b in zip(I, gt)])
    print(f"nprobe {nprobe} recall@5 {rec:.3f} {1000*(time.time()-t)/500:.1f} ms/q", flush=True)
print("INDEX_OK", flush=True)
