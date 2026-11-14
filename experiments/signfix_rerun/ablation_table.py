import json,glob,numpy as np
D="experiments/signfix_rerun/seeds/"
def load(m,seeds=range(1,6)): return [json.load(open(f"{D}{m}_s{s}/result.json")) for s in seeds]
rows=[("T=10, n_h=64","cT10",10,64),("T=20, n_h=64","canon",20,64),("T=30, n_h=64","cT30",30,64),("T=40, n_h=64","cT40",40,64),("T=20, n_h=32","cH32",20,32),("T=20, n_h=128","cH128",20,128)]
out={}
print(f"{'config':16}{'testMSE':>16}{'MSE/(T*80)':>14}{'R2med':>14}{'tv_sil':>14}{'te_sil':>14}{'ent':>12}")
for name,m,T,H in rows:
    R=load(m); f=lambda k:np.array([r[k] for r in R]); 
    nm=f("test_mse")/(T*80)
    out[name]={k:[float(v.mean()),float(v.std(ddof=1))] for k,v in dict(test_mse=f("test_mse"),norm_mse=nm,r2_median=f("r2_median"),tv_sil=f("tv_sil"),te_sil=f("te_sil"),tv_ent=f("tv_ent")).items()}
    print(f"{name:16}"+"".join(f"{out[name][k][0]:9.3f}±{out[name][k][1]:5.3f}" for k in ["test_mse","norm_mse","r2_median","tv_sil","te_sil","tv_ent"]))
json.dump(out,open("experiments/signfix_rerun/ablation_table.json","w"),indent=1)
