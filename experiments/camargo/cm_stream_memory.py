"""How fast does the carried RTRBM state forget its start? max |h_carried - h_cold| k frames after a cold restart (diagnostic for S2b/S5)."""
import json, sys
import numpy as np, torch
sys.path.insert(0, ".")
import cm_rep as P, cm_stream as ST
out = {}
for seed in (1, 2, 3):
    F = P.Frozen("P", "all", seed)
    strs = ST.streams(["AB15", "AB16"], F.sc, ST.new_df())
    for name in ("canon_wp1",):
        m = F.rbm(name)
        ks = [0, 1, 2, 3, 5, 10, 20, 29]
        diffs = {k: [] for k in ks}
        for s in strs[::6]:
            z = torch.as_tensor(s["Z"][None])
            with torch.no_grad():
                hc = m.forward(z)[0].numpy()
                for a in (200, 500, 800):
                    if a + 30 > len(hc):
                        continue
                    hk = m.forward(z[:, a:a + 30])[0].numpy()
                    for k in ks:
                        diffs[k].append(np.abs(hk[k] - hc[a + k]).max())
        out[f"{name}_s{seed}"] = {str(k): [float(np.median(v)), float(np.max(v))] for k, v in diffs.items()}
        wp = m.W_prime.detach().numpy()
        out[f"{name}_s{seed}"]["spectral_radius_Wprime"] = float(np.abs(np.linalg.eigvals(wp)).max())
        out[f"{name}_s{seed}"]["Wprime_op_norm"] = float(np.linalg.norm(wp, 2))
json.dump(out, open("stream_eval/memory.json", "w"), indent=1)
for k, v in out.items():
    print(k, {a: [round(x, 6) for x in b] if isinstance(b, list) else round(b, 4) for a, b in v.items()})
