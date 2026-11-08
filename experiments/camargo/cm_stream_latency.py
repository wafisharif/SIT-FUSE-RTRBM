"""S6 (PREREGISTRATION_13): per-frame latency of StreamingPhaseEstimator.step, single thread."""
import json, os, sys, time
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
import torch
torch.set_num_threads(1)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cm_rep as P
import cm_stream as ST
from sit_fuse_rtrbm.temporal.streaming import StreamingEncoder, StreamingPhaseEstimator
import cm_stream_eval as E

F = P.Frozen("P", "all", 1)
W, ph = E.train_windows(F)
est = StreamingPhaseEstimator(StreamingEncoder(F.rbm("canon_wp1")), alpha=1.0).fit(W, ph, burn_in=2)
s = ST.streams(["AB15"], F.sc, ST.new_df())[0]
x = np.ascontiguousarray(s["Z"][:2000]); est.reset(1)
for t in range(100):
    est.step(x[t])
est.reset(1)
dt = []
for t in range(len(x)):
    a = time.perf_counter(); est.step(x[t]); dt.append(time.perf_counter() - a)
dt = np.array(dt) * 1e3
m = F.rbm("canon_wp1"); xw = torch.as_tensor(x[:30][None])
rs = []
for _ in range(300):
    a = time.perf_counter()
    with torch.no_grad():
        h = m.forward(xw)[:, -1].numpy()
    est.readout.predict(h); rs.append(time.perf_counter() - a)
rs = np.array(rs) * 1e3
out = dict(frames=len(dt), step_mean_ms=float(dt.mean()), step_p99_ms=float(np.percentile(dt, 99)), step_max_ms=float(dt.max()),
           reset_window_mean_ms=float(rs.mean()), reset_window_p99_ms=float(np.percentile(rs, 99)), threads=1,
           budget_ms_60hz=1000 / 60, bar_ms=1.0)
json.dump(out, open(f"{P.HERE}/stream_eval/latency.json", "w"), indent=1)
print(out)
