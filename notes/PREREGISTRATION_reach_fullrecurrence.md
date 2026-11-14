# Pre-registration, Study F: is the reach-data "no recurrence benefit" a fair test? (written 2026-10-07 BEFORE any run below)

## Why
Code audit (experiments/audit/t1,t2) shows the RTRBM / RTVarianceGaussianRBM gradients are exactly right (see notes/AUDIT_rtrbm_construction.md).
The synthetic positive control passes (direction acc 1.000) when W' is trained at the full learning rate at lr 0.3, but fails at the validation-reconstruction-selected lr 0.01 (E1b).
The reach null ("canon vs W'=0") compared canon (W' lr x0.01, lr 1.0) with w0 (W'=0). canon's recurrent drive is ~5% of the visible drive (audit), i.e. it is nearly w0.
The only full-strength-recurrence reach arm, canon_wp1, was run at lr 1.0, where it degrades (test MSE ~800 vs ~545, 12-16 channels with R2<0).
So full-strength recurrence at a stable learning rate has NOT been tested on reach. This study does that.

## Design (fixed now)
Arms (reach data, same code/split/protocol as seeds/ results: seed_run.py, 30 epochs, sigma frozen 15, batch 32, clip 1.0, T=20, 64 hidden, StandardScaler):
  F1 = canon_wp1 at lr 0.3 (W' lr x1)      F0 = w0 at lr 0.3 (W'=0 frozen)
Seeds 1-10 (the same split seeds as the main reach study). lr 0.3 is fixed in advance for BOTH arms: it is the value picked by validation MSE on both IMU cohorts and the value where the synthetic control passes. It is NOT tuned on any outcome below.
Outputs: result.json from seed_run.py (probe_r2 for phase/reach_mean/reach_trend/speed/vel_change/vel_dir/qvel_last; pred_skill; test_mse; tv_sil; nmi_phase; r2_median).

## Hypothesis and decision rule
Primary family (order-sensitive outcomes only): H-F1: F1 - F0 > 0 for each of {pred_skill, probe_reach_trend, probe_vel_change}; paired t over 10 seeds, 95% bootstrap CI, Holm over the 3.
Recurrence on reach is called SUPPORTED only if all three have Holm p<0.05 and CI>0; PARTIAL if 1-2 do; NOT SUPPORTED if none.
Secondary (reported, no claims): the other four probes, test_mse, tv_sil, nmi_phase, r2_median, and F1 vs the existing canon (lr 1.0, 10 seeds).
Failures/divergences are reported, never dropped. No retuning after seeing results; if lr 0.3 is unstable for F1 this is reported as the result.
