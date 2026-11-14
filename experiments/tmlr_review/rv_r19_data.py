"""PREREGISTRATION_19 D: sampling rate, window counts per split and class balance for both gait cohorts (reported splits). Writes out/r19_data.txt"""
import os, json, numpy as np
os.chdir("/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM"); lines=[]
def P(x=""): lines.append(x); print(x)
for c,D,OLD,S in (("Cohort 1","data/imu_full","experiments/signfix_rerun/imu",range(11,21)),("Cohort 2","data/bailey2021_npy","experiments/signfix_rerun/imu_bai",range(1,11))):
    meta=json.load(open(f"{D}/metadata.json"))["sessions"]; fr={m.get("frame_rate_hz") for m in meta.values()}; subj={m["subject"] for m in meta.values()}
    T=30; tot={}
    for name,m in meta.items():
        n=np.load(f"{D}/{name}.npy",mmap_mode="r").shape[0]//T; tot[m["speed"]]=tot.get(m["speed"],0)+n
    P(f"{c}: {len(subj)} subjects, {len(meta)} recordings, sampling rate {fr} Hz, speeds {sorted(tot)}")
    allw=sum(tot.values()); P(f"  all non-overlapping T=30 windows: {allw}; class shares " + ", ".join(f"{k}: {v/allw:.3f}" for k,v in sorted(tot.items())))
    ntr,nva,nte,share=[],[],[],[]
    for s in S:
        r=json.load(open(f"{OLD}/canon_s{s}/result.json")); ntr.append(r["n_train"]); nva.append(r["n_val"]); nte.append(r["n_test"])
        L=np.load(f"{OLD}/labels_s{s}.npz"); y=(L["te_speed"]*4).round().astype(int); u,cnt=np.unique(y,return_counts=True); share.append(cnt/cnt.sum())
        assert len(L["te_speed"])==r["n_test"] and len(L["tr_speed"])==r["n_train"]
    share=np.array(share)
    P(f"  windows per split (mean, range): train {np.mean(ntr):.0f} [{min(ntr)}-{max(ntr)}], validation {np.mean(nva):.0f} [{min(nva)}-{max(nva)}], test {np.mean(nte):.0f} [{min(nte)}-{max(nte)}]")
    P(f"  test-set class shares, mean over splits (classes in speed order): {np.round(share.mean(0),3).tolist()}, min share in any split {share.min():.3f}")
open("experiments/tmlr_review/out/r19_data.txt","w").write("\n".join(lines))
