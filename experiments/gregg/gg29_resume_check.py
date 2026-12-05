"""Batch 29 check: training interrupted and resumed gives bit-identical parameters to an uninterrupted run.
Retrains J2/DE fold 1 into a scratch folder, stopping after ~1/3 of the epochs, resumes it, and compares every parameter with
the stored (uninterrupted) model. -> appends to gg/p29_verify.txt"""
import json, os, sys, time, shutil, tempfile
os.environ.setdefault("GG_INPUT", "G12")
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gg29
torch.set_num_threads(1)
tmp = tempfile.mkdtemp()
orig = gg29.model_dir
gg29.model_dir = lambda lv, ct, f: f"{tmp}/{lv}_{ct}_f{f}"
t0 = time.time()
# stop part-way: deadline after roughly 10 epochs (measured from the first epoch's duration)
st = gg29.train("J2", "DE", 1, time.time() + 60)
ep_mid = json.load(open(f"{tmp}/J2_DE_f1/h.json"))["epoch"]
st2 = gg29.train("J2", "DE", 1, time.time() + 1e9)
a = torch.load(f"{tmp}/J2_DE_f1/m.pt", weights_only=False); b = torch.load(f"{orig('J2', 'DE', 1)}/m.pt", weights_only=False)
mx = max(float((pa - pb).abs().max()) for (na, pa), (nb, pb) in zip(a.state_dict().items(), b.state_dict().items()))
same_keys = list(a.state_dict()) == list(b.state_dict())
line = f"{'PASS' if (mx == 0.0 and same_keys and st == 'partial' and 0 < ep_mid < 30) else 'FAIL'}  V6 interrupted at epoch {ep_mid} and resumed = uninterrupted run (J2/DE f1)  max |param diff| {mx:.1e}"
print(line); open(f"{gg29.OUT}/p29_verify.txt", "a").write(line + "\n")
shutil.rmtree(tmp)
