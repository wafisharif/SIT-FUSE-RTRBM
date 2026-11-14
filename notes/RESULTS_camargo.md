# Results: Camargo et al. (2021) terrain study (input set P, AB06-AB14)

Protocol: notes/PREREGISTRATION_camargo.md (Addenda A-C). 10 subject-level splits (5/2/2), 8 models, 64 hidden units, lr 0.3 (chosen on pilot seed 11 by validation MSE), no tuning after any test result. Scripts: experiments/camargo/cm_report.py (H1/H2/H4), cm_h3.py (H3). Raw: metrics_P.json, h3_auroc.json.

**Not done:** input set S (P+IMU) was not run, so every claim below is for set P only. The pre-registration says both sets are reported; this is a stated gap, not a silent drop. Also not run: AB15-AB30 replication.

## H1 (4-way mode, balanced accuracy, held-out subjects)

| | canon | canon_wp1 | w0 | statfeat | pca_frame | pca_win | mlp_ae | gru_ae |
|---|---|---|---|---|---|---|---|---|
| RF | .698 | .695 | .689 | **.742** | .639 | .594 | .657 | .669 |
| linear | .758 | .764 | .758 | .701 | .686 | .687 | .745 | **.771** |

Best RBM (canon, RF) beats all four learned baselines, Holm over 12 contrasts: pca_frame +.059 (p_adj .004), pca_win +.104 (.0009), mlp_ae +.041 (.028), gru_ae +.029 (.032). **H1 accepted under its pre-registered rule.**
Caveats: summary statistics beat every RBM under RF (-.044, raw p .036; not required by the rule). Under the linear probe RBMs beat only the PCA baselines; they do not beat MLP-AE or GRU-AE (gru_ae nominally ahead, Holm p = 1). The result is a margin of 3-4 points over the neural autoencoders, in one probe.

## H2 (graded condition)

| target | best RBM (canon) | best learned baseline | diff [95% CI] | raw p | Holm p (3 targets) |
|---|---|---|---|---|---|
| speed R2 | .512 | mlp_ae .349 | +.163 [.043,.279] | .035 | .070 |
| incline rho, within direction | .885 | gru_ae .879 | +.006 [-.010,.022] | .53 | .53 |
| stair height rho, within direction | .780 | gru_ae .720 | +.061 [.020,.102] | .023 | .070 |

**H2 not supported** after Holm correction (borderline for speed and height). Canon beats PCA and MLP-AE at all three targets nominally, and the height advantage over PCA is large (+.16, p<.001), but not the best baseline. Summary statistics beat all RBMs on speed (R2 .81 vs .51) and incline (.90 vs .89), and lose on height (.71 vs .78).

## H3 (novelty: trained on levelground + treadmill, AUROC level vs ramp+stair, test subjects)

| fe | pe | re | pca_win | mlp_ae | gru_ae | ar5 | mahal_frame | mahal_diff |
|---|---|---|---|---|---|---|---|---|
| .897 | .804 | .841 | .727 | .899 | .909 | .638 | .836 | .606 |

fe vs ar5 +.258, vs mahal_diff +.290, vs pca_win +.170; all Holm p <= .0009. **H3 accepted under its pre-registered rule.** This reverses the earlier gait-cohort result, where free energy lost to simple baselines.
Caveats: free energy is statistically tied with MLP-AE (-.002) and GRU-AE (-.012, p .09) reconstruction error, so it is not specific to the RBM; it beats Mahalanobis on the raw frame (+.061, p .002). Dose-response (AUROC rising with incline and stair height index, Spearman about .97-.99) holds for nearly every method (not mahal_diff on ramps, .67), so it is not discriminating. The preregistration warned that ramp-vs-level separation can be trivial: posture offset alone gives mahal_frame .84. Free energy is the best score on ramp-vs-level among non-AE methods but not better than the AEs. Score orientation (higher = novel) was fixed in advance.

## H4 (recurrence: canon_wp1 vs w0)

H1 balanced accuracy: linear +.006 (p .70), RF +.006 (p .54). Transition detection: linear +.003 (p .65), RF +.017 (p .003 raw). **H4 not supported.** Only one of four probes shows an effect, and the rule requires agreement on both probes and both input sets. canon_wp1 is also worse than canon/w0 on graded targets (e.g. height rho .69 vs .77). Consistent with the TMLR conclusion: W' adds no benefit.

## Honest summary
- Positive: H1 (RF probe) and H3 accepted; the H3 reversal versus earlier cohorts is the most notable new result.
- Negative: H2 and H4 not supported.
- Hedges: summary statistics are the strongest or near-strongest feature set on most targets; RBM advantages over MLP-AE/GRU-AE are small and probe-dependent; only 9 subjects and one input set; selection of "best RBM" was handled by Holm over 12 contrasts.
- Suggested next step before any claim in a paper: run set S and the AB15-AB30 replication as pre-declared.
