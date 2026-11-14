"""Dry run of notes/PAPER_EDITS_17_tmlr_review.md: applies every edit to a COPY of the preprint main.tex (arg 1 = directory with the unzipped paper, arg 2 = output directory)
and fails if any quoted anchor is missing or ambiguous. The paper in the user's folders is never touched. Then compile with pdflatex in the output directory."""
import re, sys, shutil, os
src, dst = sys.argv[1], sys.argv[2]
if os.path.exists(dst): shutil.rmtree(dst)
shutil.copytree(src, dst)
s = open(f"{dst}/main.tex").read(); md = open(os.path.join(os.path.dirname(__file__), "../../notes/PAPER_EDITS_17_tmlr_review.md")).read()
B = [b.rstrip("\n") for b in re.findall(r"```(?:latex)?\n(.*?)```", md, re.S)]
def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:70]); s = s.replace(old, new)
def para(start):
    i = s.index(start); assert s.count(start) == 1, start; return s[i:s.index("\n", i)]
rep(B[0], B[1])
rep("Further, an ablation study finds no benefit from the recurrent connection itself on the reach data (\\S\\ref{sec:wprime}).", B[2])
rep("We selected each model's learning rate by a grid search on validation reconstruction MSE, which was", "We selected each model's learning rate by a grid search on validation reconstruction MSE on a single split (seed 42; its overlap with the reported test sets and a per-split re-selection are reported in Appendix~\\ref{app:hparams}), which was")
rep("on the gait data this multiplier is 1, so all weights share one learning rate.", "on the gait data this multiplier is 1, so all weights share one learning rate. Whether the recurrence results depend on this multiplier is examined in \\S\\ref{sec:mult}.")
rep("We report mean $\\pm$ SD, paired differences with 95\\% bootstrap confidence intervals.", "We report mean $\\pm$ SD and paired differences with 95\\% bootstrap confidence intervals over splits; because the test sets of different splits overlap, subject- and episode-level intervals are added in \\S\\ref{sec:inference}.")
rep(para("Windows are non-overlapping with $T=30$ frames"), B[3] + "\n\n" + B[4])
old = para("The RTRBM variants are not competitive reconstructors."); assert old.endswith("so this is not due to recurrence."); rep(old, old + " " + B[5])
i = s.index("All four contrasts hold after Holm correction"); e = "so we do not claim an advantage there."; j = s.index(e) + len(e); s = s[:i] + B[6] + s[j:]
rep("(mean over ten subject-level splits; chance $=0.333$)", "(mean over ten subject-level splits, seeds 11--20 for cohort~1 and 1--10 for cohort~2; chance $=0.333$; the frame-wise PCA embedding has 18 dimensions in cohort~2, Table~\\ref{tab:dims})")
rep(para("Removing the recurrence lowers random-forest accuracy"), B[7])
rep(para("The training-free summary-statistics baseline is stronger"), B[8])
rep("No metric in Table~\\ref{tab:wprime0} differs between the two models:", "No metric in Table~\\ref{tab:wprime0} differs between the two models when the ten splits are the unit of analysis:")
m = "can be excluded at this sample size."; rep(m, m + " " + B[9])
rep("\\subsection{Number of Clusters}", B[10] + "\n\n\\subsection{Number of Clusters}")
m = "a property of reconstruction-based training on this dataset."; rep(m, m + " " + B[11])
rep("The data used in this study is intentionally limited in scope.", B[12] + "\n\nThe data used in this study is intentionally limited in scope.")
rep("on real gait data it is a better descriptor of walking speed than PCA or autoencoder embeddings under a random-forest probe, but not better than simple per-channel summary statistics", "on real gait data it is a better descriptor of walking speed than PCA or autoencoder embeddings under a random-forest probe (for all four baselines in the 57-subject cohort and three of four in the 14-subject cohort), but not better than simple per-channel summary statistics")
rep("On two real gait cohorts the same embeddings classify walking speed in held-out subjects better than PCA and autoencoder embeddings under a random-forest probe, but not better than per-channel summary statistics, and", "On two real gait cohorts the same embeddings classify walking speed in held-out subjects better than PCA and autoencoder embeddings under a random-forest probe (against three of four baselines in the smaller cohort), but not better than per-channel summary statistics; removing the recurrent connection has no measurable effect on the reach data or in the smaller cohort, and frame order does not explain its gain in the larger cohort. Finally,")
rep(para("Hyperparameters were selected by validation reconstruction MSE on one seed"), B[13])
open(f"{dst}/main.tex", "w").write(s); print("all anchors matched; edited length", len(s.splitlines()), "lines")
