import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import cm_analyze as A

CACHE = f"{HERE}/metrics_{{inp}}.json"


def load(inp):
    p = CACHE.format(inp=inp)
    return json.load(open(p)) if os.path.exists(p) else {}


def save(inp, d):
    p = CACHE.format(inp=inp)
    json.dump(d, open(p + ".tmp", "w"))
    os.replace(p + ".tmp", p)


def run(inp, budget):
    t0 = time.time()
    d = load(inp)
    for seed in range(1, 11):
        info = None
        for m in A.RBMS + A.BASES:
            key = f"{m}|{seed}"
            if key in d:
                continue
            E = A.emb(inp, "all", m, seed)
            if E is None:
                continue
            if time.time() - t0 > budget:
                save(inp, d)
                return
            if info is None:
                info = A.split_info(seed, inp)
            df, tr, te = info
            d[key] = {**A.h1_probe(E, df, tr, te), **A.h2_probe(E, df, tr, te), **A.h4_probe(E, df, tr, te)}
            save(inp, d)
    save(inp, d)


if __name__ == "__main__":
    run(sys.argv[1], float(sys.argv[2]))
    print(len(load(sys.argv[1])), "metric rows")
