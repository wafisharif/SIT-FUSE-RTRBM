"""Batch 28 descriptive diagnostics (not registered).
diag : GG_SELECT=harmonic GG_INPUT=SEG7|G12 python3 gg28_diag.py diag  -> gg/p28_diag_<input>.json
       zero-prediction baseline, final training MSE, fraction explained and hidden-state variance (folds 1 and 3)
train: python3 gg28_diag.py train -> gg/p28_trainability.json (fraction of input reconstructed, all levels and folds)"""
import sys
if sys.argv[1] == "diag":
    import json, os, sys, numpy as np, torch
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    inp = os.environ['GG_INPUT']
    import gg_run as GR, gg27, gg28, gg_data as G
    levels = (["C7","C4","C2","C1"] if inp=="SEG7" else ["J12","J7","J2","J1"]) + [gg28.LEVEL]
    out = {}
    for lv in levels:
        r = []
        for f in (1, 3):
            if lv == gg28.LEVEL:
                sc, W = gg28.scaler(f); mdir = lambda n: gg28.model_dir(n, f)
            else:
                cols = gg27.LEVELS[lv]; sc, W = gg27.scaler(f, cols); mdir = lambda n: gg27.model_dir(lv, n, f)
            Z = ((W - sc.mean_) / sc.scale_)
            base = float((Z ** 2).sum((1, 2)).mean())          # error of reconstructing every window by zero (the mean)
            h = {n: json.load(open(mdir(n) + "/h.json")) for n in ("canon_wp1", "w0")}
            m = torch.load(mdir("canon_wp1") + "/m.pt", weights_only=False).eval()
            x = torch.as_tensor(Z[:500].astype(np.float32))
            with torch.no_grad():
                H = m.forward(x).numpy()
            r.append(dict(fold=f, zero_baseline=round(base, 1), mse_rt=round(h["canon_wp1"]["train"][-1], 1), mse_w0=round(h["w0"]["train"][-1], 1),
                          hidden_var=round(float(H.reshape(-1, H.shape[2]).var(0).sum()), 4), frac_explained_rt=round(1 - h["canon_wp1"]["train"][-1] / base, 3),
                          frac_explained_w0=round(1 - h["w0"]["train"][-1] / base, 3)))
        out[lv] = r; print(lv, r, flush=True)
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "gg", f"p28_diag_{inp}.json"), "w"), indent=1)
else:
    import json, os
    import numpy as np
    os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "gg"))
    lv = {"C7": ("models_SEG7", 7), "C4": ("models_27/C4", 4), "C2": ("models_27/C2", 2), "C1": ("models_27/C1", 1), "C1v": ("models_28/C1v", 2),
          "J12": ("models", 12), "J7": ("models_27/J7", 7), "J2": ("models_27/J2", 2), "J1": ("models_27/J1", 1), "J1v": ("models_28/J1v", 2)}
    out = {}
    for k, (d, c) in lv.items():
        fe = {m: [1 - json.load(open(f"{d}/{m}_f{f}/done.json"))["train_mse_final"] / (30 * c) for f in range(1, 6)] for m in ("canon_wp1", "w0")}
        wp = [json.load(open(f"{d}/canon_wp1_f{f}/done.json")).get("wprime_absmax", np.nan) for f in range(1, 6)]
        out[k] = dict(rt=np.round(fe["canon_wp1"], 3).tolist(), w0=np.round(fe["w0"], 3).tolist(), wp=float(np.mean(wp)))
        print(k, c, round(float(np.mean(fe["canon_wp1"])), 3), round(float(np.mean(fe["w0"])), 3), round(float(np.mean(wp)), 2))
    json.dump(out, open("p28_trainability.json", "w"), indent=1)
