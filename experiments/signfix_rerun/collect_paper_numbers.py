"""Collects every number used in the main.tex fix list from result files into paper_numbers.json (single source of truth)."""
import json, glob
D = "experiments/signfix_rerun/"
J = lambda p: json.load(open(D + p))
c = J("dev_repo_100_B/summary.json"); w = J("ablation_wprime0_B/result.json"); g = J("ablation_gated_B/result.json")
cb = J("ablation_crbm_B/result.json"); fp = J("crbm_full_pcd_B/result.json"); fc = J("crbm_full_cd1_B/result.json")
f1 = J("fig1_B/result.json"); nm = J("paper_figures_B/normalized_mse_result.json"); sup = J("paper_figures_B/fig3_supplement_all10_summary.json")
sw = {f"T{t}_nh{n}": J(f"ablation_biased_100_B/result_T{t}_nh{n}.json") for t, n in [(10,64),(20,64),(30,64),(40,64),(20,32),(20,128)]}
out = {"canonical": c, "wprime0": w, "gated": g, "crbm_b": cb, "crbm_full_pcd": fp, "crbm_full_cd1": fc, "fig1": f1,
       "normalized_mse": nm, "all10": sup, "sweep": sw,
       "seeds": {s: J(f"dev_repo_100_{s}/summary.json") for s in ["B", "Bs1", "Bs2"]},
       "naive_joint": J("naive_joint_njoint/summary.json")}
json.dump(out, open(D + "paper_numbers.json", "w"), indent=1)
print("ok")
