"""
Run from inside C:\\Users\\wafis\\Documents\\SIT-FUSE-RTRBM
    python split_commit_rtrbmdev.py
Splits rt_variance_gaussian_rbm.py into fix + docs commits, then makes
docs, research, and paper commits. Does not push.
"""
import subprocess

def run(*args):
    r = subprocess.run(["git", *args], capture_output=True, text=True)
    if r.returncode != 0:
        print("FAILED:", args)
        print(r.stdout, r.stderr)
        raise SystemExit(1)
    return r.stdout

TARGET = "src/sit_fuse_rtrbm/temporal/rt_variance_gaussian_rbm.py"

# 1. Split TARGET into fix-only commit, then restore full (fix+docs) version.
final_bytes = open(TARGET, "rb").read()
head_bytes = subprocess.run(["git", "show", f"HEAD:{TARGET}"], capture_output=True).stdout

nl = b"\r\n" if b"\r\n" in head_bytes else b"\n"
old = b"        self.optimizer.step()" + nl + nl + b"        return total_mse" + nl
new = (b"        self.optimizer.step()" + nl + nl +
       b"        # Clamp sigma: it divides into the energy/activations, so an" + nl +
       b"        # unclamped gradient step toward 0 self-reinforces into collapse." + nl +
       b"        with torch.no_grad():" + nl +
       b"            self.sigma.data.clamp_(min=0.1, max=10.0)" + nl + nl +
       b"        return total_mse" + nl)
assert head_bytes.count(old) == 1, "anchor text not found in HEAD version, aborting"
fix_only_bytes = head_bytes.replace(old, new)

with open(TARGET, "wb") as f:
    f.write(fix_only_bytes)
run("add", TARGET)
run("commit", "-m", "fix: clamp sigma to stop collapse")

with open(TARGET, "wb") as f:
    f.write(final_bytes)

# 2. docs: everything else that's pure doc trim
DOC_FILES = [
    TARGET,
    "src/sit_fuse_rtrbm/datasets/sf_temporal_dataset.py",
    "src/sit_fuse_rtrbm/temporal/__init__.py",
    "src/sit_fuse_rtrbm/temporal/rt_gaussian_rbm.py",
    "src/sit_fuse_rtrbm/temporal/rtdbn.py",
    "src/sit_fuse_rtrbm/temporal/rtrbm.py",
    "src/sit_fuse_rtrbm/utils/scale.py",
    "tests/test_cd_step.py",
    "tests/test_fit.py",
    "tests/test_fit_subseries.py",
    "tests/test_forward_pass.py",
    "tests/test_multitrial.py",
    "tests/test_reconstruct_forward.py",
    "tests/test_rt_gaussian_rbm.py",
    "tests/test_rt_variance_gaussian_rbm.py",
    "tests/test_rtdbn.py",
    "tests/test_rtrbm.py",
    "tests/test_sample_rtrbm.py",
    "tests/test_scale.py",
    "tests/test_sf_temporal_dataset.py",
    "tests/test_subsetting.py",
]
run("add", *DOC_FILES)
run("commit", "-m", "docs: trim comments and docstrings")

# 3. research: experiment scripts, regenerated figures, env-pin investigation
RESEARCH_FILES = [
    "experiments/ablation_rtdbn.py",
    "experiments/cluster_analysis.py",
    "experiments/generate_reach_data.py",
    "experiments/test_evaluation.py",
    "experiments/train_reach_rt_gaussian.py",
    "experiments/train_reach_rt_variance.py",
    "experiments/train_reach_rtdbn.py",
    "experiments/train_reach_rtrbm.py",
    "experiments/visualize_reach_data.py",
    "experiments/diagnose_obs_drift.py",
    "experiments/diagnose_state_save_restore.py",
    "experiments/gen_cluster_kinematics.py",
    "experiments/gen_fig1.py",
    "experiments/gen_fig2_fig3.py",
    "experiments/cluster_analysis/combined_cluster_analysis.png",
    "experiments/cluster_analysis/elbow_vs_k.png",
    "experiments/cluster_analysis/silhouette_vs_k.png",
    "experiments/test_evaluation/test_cluster_distribution.png",
    "experiments/test_evaluation/test_cluster_examples.png",
    "pyproject.toml",
    "notes/PINNED_ENV.md",
    "notes/SIGMA_INSTABILITY.md",
]
run("add", *RESEARCH_FILES)
run("commit", "-m", "research: ablation fixes, env-pin investigation, new diagnostics")

# 4. paper: writeup, feedback response, figures
PAPER_FILES = [
    "docs/paper/rtrbm_paper.tex",
    "docs/paper/references.bib",
    "docs/paper/fig2_pca.png",
    "docs/paper/fig3_cluster_examples.png",
    "docs/paper/NICK_FEEDBACK_RESPONSE.md",
    "docs/paper/TMLR_CORRECTIONS.md",
    "notes/meeting_notes.md",
]
run("add", *PAPER_FILES)
run("commit", "-m", "paper: address feedback, update figures")

print("Done. Run 'git log --oneline -6' and 'git status' to check.")
print("NOT committed on purpose (regenerable/build junk): docs/paper/rtrbm_paper.{aux,bbl,blg,log,out,pdf},")
print("experiments/ablation_biased_100/, experiments/paper_figures/, experiments/learnergy.log, learnergy.log")
