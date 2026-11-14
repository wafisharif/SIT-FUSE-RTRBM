"""Checks every number written into the Reviewer-ZNAr LaTeX replacements against the analysis outputs (rounding included)."""
import json, os
os.chdir("/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM/experiments/tmlr_review/out")
G = json.load(open('r19_gait.json')); N = json.load(open('r19_nested.json')); T = json.load(open('train_shuffle_canon.json')); C = json.load(open('r19_cluster.json')); W = json.load(open('r19_wprime.json'))
GM = json.load(open('gait_main.json'))
bad = []; n = [0]
def eq(lbl, val, txt, dp=None):
    n[0] += 1; dp = dp if dp is not None else len(txt.split(".")[1])
    s = f"{val:+.{dp}f}" if txt[0] in "+-" else f"{val:.{dp}f}"
    if s != txt: bad.append((lbl, s, txt))
def le(lbl, val, bound):
    n[0] += 1
    if not val <= bound: bad.append((lbl, val, bound))
F = lambda c: G[c]['fixed']; BL = ('pca_frame', 'pca_win', 'mlp_ae', 'gru_ae')
# edit 22
for m, t in zip(BL, ('+0.094', '+0.039', '+0.078', '+0.078')): eq('22 c1 rf ' + m, F('c1')[f'i|rf|{m}']['mean'], t)
le('22 c1rf holm', max(F('c1')[f'i|rf|{m}']['holm'] for m in BL), 0.003)
for m, t in (('pca_frame', '+0.187'), ('mlp_ae', '+0.105'), ('gru_ae', '+0.119')): eq('22 c2 rf ' + m, F('c2')[f'i|rf|{m}']['mean'], t)
le('22 c2rf holm', max(F('c2')[f'i|rf|{m}']['holm'] for m in ('pca_frame', 'mlp_ae', 'gru_ae')), 0.006)
x = F('c2')['i|rf|pca_win']; eq('22 pw', x['mean'], '+0.034'); eq('22 pw lo', x['lo'], '+0.001'); eq('22 pw hi', x['hi'], '+0.067'); eq('22 pw holm', x['holm'], '0.10')
v = [F('c2')[f'i|lin|{m}']['mean'] for m in BL]; eq('22 c2lin min', min(v), '+0.065'); eq('22 c2lin max', max(v), '+0.130'); le('22 c2lin holm', max(F('c2')[f'i|lin|{m}']['holm'] for m in BL), 0.04)
x = F('c1')['i|lin|pca_win']; eq('22 c1lin', x['mean'], '+0.031'); eq('22 c1lin lo', x['lo'], '-0.004'); eq('22 c1lin hi', x['hi'], '+0.065'); eq('22 c1lin holm', x['holm'], '0.34')
assert max(F('c1')[f'i|lin|{m}']['mean'] for m in BL) == x['mean'] and all(F('c1')[f'i|lin|{m}']['holm'] >= .05 for m in BL)
for c in ("c1", "c2"):  # range quoted for the four learned baselines (RF) and canon value
    vals = [G[c]['split'][m]['rf'][0] for m in BL]; eq('22 range lo ' + c, min(vals), {'c1': '0.456', 'c2': '0.413'}[c]); eq('22 range hi ' + c, max(vals), {'c1': '0.515', 'c2': '0.559'}[c])
    eq('22 canon ' + c, G[c]['split']['canon']['rf'][0], {'c1': '0.542', 'c2': '0.602'}[c])
# subject SD range 0.10-0.18 and Stats highest subject-level in every row
sds = [G[c]['subject'][f'{m}|{pr}'][1] for c in ('c1', 'c2') for m in ('canon', 'canon_wp1', 'w0') + BL + ('stats',) for pr in ('lin', 'rf')]; eq('SD lo', min(sds), '0.10'); eq('SD hi', max(sds), '0.18')
for c in ('c1', 'c2'):
    for pr in ('lin', 'rf'): assert max(G[c]['subject'], key=lambda k: G[c]['subject'][k][0] if k.endswith('|' + pr) else -1) == f'stats|{pr}', (c, pr)
# edit 24
for c, pr, t, lo, hi, h in (('c1', 'rf', '+0.025', '+0.006', '+0.044', '0.014'), ('c1', 'lin', '+0.035', '+0.012', '+0.058', '0.010')):
    x = F(c)[f'ii|{pr}']; eq('24 ' + pr, x['mean'], t); eq('24 lo', x['lo'], lo); eq('24 hi', x['hi'], hi); eq('24 holm', x['holm'], h)
for pr, t, lo, hi in (('rf', '+0.001', '-0.028', '+0.025'), ('lin', '+0.035', '-0.022', '+0.099')):
    x = F('c2')[f'ii|{pr}']; eq('24 c2 ' + pr, x['mean'], t); eq('24 c2 lo', x['lo'], lo); eq('24 c2 hi', x['hi'], hi)
eq('24 shuf rf', T['primary_rf']['mean'], '+0.018')
w0 = {r['label'].split('[')[-1].rstrip(']'): r for r in GM['c1']['families']['RTRBM_vs_W0']}; w02 = {r['label'].split('[')[-1].rstrip(']'): r for r in GM['c2']['families']['RTRBM_vs_W0']}
eq('24 x1 rf', w0['rf']['subject']['mean'], '+0.061'); eq('24 x1 lin', w0['lin']['subject']['mean'], '+0.055'); le('24 x1 holm', max(w0['rf']['holm'], w0['lin']['holm']), 0.0015)
eq('24 x1 c2 rf', w02['rf']['subject']['mean'], '+0.004'); eq('24 x1 c2 lin', w02['lin']['subject']['mean'], '-0.001')
# edit 25
for c, pr, t, lo, hi in (('c1', 'lin', '+0.223', '+0.168', '+0.276'), ('c1', 'rf', '+0.116', '+0.077', '+0.153'), ('c2', 'lin', '+0.004', '-0.049', '+0.045'), ('c2', 'rf', '+0.076', '-0.005', '+0.146')):
    x = F(c)[f'iii|{pr}']; eq('25 ' + c + pr, x['mean'], t); eq('25 lo', x['lo'], lo); eq('25 hi', x['hi'], hi)
eq('25 h', F('c2')['iii|lin']['holm'], '0.91'); eq('25 h', F('c2')['iii|rf']['holm'], '0.19'); le('25 c1h', max(F('c1')['iii|lin']['holm'], F('c1')['iii|rf']['holm']), 4.5e-5)
eq('25 stats c1 lin', G['c1']['split']['stats']['lin'][0], '0.731'); eq('25 canon c2', G['c2']['split']['canon']['lin'][0], '0.554')
# edit 16
for pr, t, lo, hi in (('rf', '+0.018', '+0.001', '+0.034'), ('lin', '+0.027', '+0.003', '+0.050')):
    x = T[f'primary_{pr}']; eq('16 ' + pr, x['mean'], t); eq('16 lo', x['lo'], lo); eq('16 hi', x['hi'], hi); eq('16 holm', x['holm'], '0.075')
for pr, t, lo, hi, sh in (('rf', '+0.008', '-0.012', '+0.027', 69), ('lin', '+0.008', '-0.018', '+0.035', 77)):
    x = T[f'secondary_{pr}']['shuf_vs_w0']; eq('16s ' + pr, x['mean'], t); eq('16s lo', x['lo'], lo); eq('16s hi', x['hi'], hi)
    n[0] += 1
    if round(T[f'secondary_{pr}']['share_removed'] * 100) != sh: bad.append(('share', pr))
# edit 28
fam = lambda c, k: N[c]['families'][k]
v = [r['subject']['mean'] for r in fam('c1', 'RTRBM_vs_learned_rf')]; eq('28 min', min(v), '+0.057'); eq('28 max', max(v), '+0.112'); le('28 h', max(r['holm'] for r in fam('c1', 'RTRBM_vs_learned_rf')), 1e-4)
assert all(r['holm'] >= 0.05 for r in fam('c1', 'RTRBM_vs_learned_lin'))
r = fam('c1', 'RTRBM_vs_W0'); assert 'lin' in r[0]['label'] and 'rf' in r[1]['label']
eq('28 w0 rf', r[1]['subject']['mean'], '+0.029'); eq('28 lo', r[1]['subject']['lo'], '+0.002'); eq('28 hi', r[1]['subject']['hi'], '+0.054'); eq('28 h', r[1]['holm'], '0.078')
eq('28 w0 lin', r[0]['subject']['mean'], '+0.011'); eq('28 lo', r[0]['subject']['lo'], '-0.014'); eq('28 hi', r[0]['subject']['hi'], '+0.038'); eq('28 h', r[0]['holm'], '0.40')
r = fam('c1', 'Stats_vs_RTRBM'); eq('28 st lin', r[0]['subject']['mean'], '+0.217'); eq('28 st rf', r[1]['subject']['mean'], '+0.098'); le('28 h4', max(N['stats_vs_rtrbm_holm4'][:2]), 1e-4)
r = fam('c2', 'RTRBM_vs_learned_rf'); eq('28c2 pf', r[0]['subject']['mean'], '+0.161'); eq('28c2 pf h', r[0]['holm'], '0.004'); eq('gru', r[3]['subject']['mean'], '+0.091'); eq('gru h', r[3]['holm'], '0.019'); eq('mlp', r[2]['subject']['mean'], '+0.079'); eq('mlp h', r[2]['holm'], '0.052'); eq('pw', r[1]['subject']['mean'], '+0.008')
r = fam('c2', 'RTRBM_vs_learned_lin'); assert all(x['holm'] >= 0.05 for x in r); eq('lin largest', max(x['subject']['mean'] for x in r), '+0.044'); eq('lin largest h', min(x['holm'] for x in r), '0.34')
r = fam('c2', 'RTRBM_vs_W0'); eq('w0 lin', r[0]['subject']['mean'], '-0.034'); eq('w0 rf', r[1]['subject']['mean'], '-0.009'); eq('w0 h', min(x['holm'] for x in r), '0.61')
r = fam('c2', 'Stats_vs_RTRBM'); eq('st', r[0]['subject']['mean'], '+0.089'); eq('st', r[1]['subject']['mean'], '+0.102'); eq('h', N['stats_vs_rtrbm_holm4'][2], '0.021'); eq('h', N['stats_vs_rtrbm_holm4'][3], '0.012')
# edit 30
M = lambda c: G[c]['mult_selected']['families']
eq('30 rf', M('c1')['ii|rf']['mean'], '+0.032'); eq('30 rf h', M('c1')['ii|rf']['holm'], '0.005'); eq('30 lin', M('c1')['ii|lin']['mean'], '+0.033'); eq('30 lin h', M('c1')['ii|lin']['holm'], '0.013')
eq('30 c2 pf', M('c2')['i|lin|pca_frame']['mean'], '+0.072'); eq('30 c2 pf h', M('c2')['i|lin|pca_frame']['holm'], '0.057'); eq('30 mlp', M('c2')['i|lin|mlp_ae']['mean'], '+0.062'); eq('30 mlp h', M('c2')['i|lin|mlp_ae']['holm'], '0.057')
assert all(M('c2')[f'i|lin|{m}']['holm'] >= 0.05 for m in BL)
eq('30 w0 rf', M('c2')['ii|rf']['mean'], '-0.002'); eq('30 w0 lin', M('c2')['ii|lin']['mean'], '-0.023')
assert all(M('c1')[f'i|rf|{m}']['holm'] < 0.05 for m in BL) and all(M('c1')[f'i|lin|{m}']['holm'] >= 0.05 for m in BL)
assert [M('c2')[f'i|rf|{m}']['holm'] < 0.05 for m in BL] == [True, False, True, True]
sel = {c: list(G[c]['mult_selected']['selection'].values()) for c in ('c1', 'c2')}
assert sel['c1'].count(0.01) == 8 and sel['c1'].count(1.0) == 2 and sel['c2'].count(1.0) == 8 and sel['c2'].count(0.1) == 2
# edit 27 lr selection counts
cnt = lambda c, m: {lr: list(N[c]['selected'][m].values()).count(lr) for lr in set(N[c]['selected'][m].values())}
assert cnt('c1', 'canon') == {0.1: 6, 0.3: 4} and cnt('c2', 'canon') == {0.03: 2, 0.1: 7, 0.3: 1}, (cnt('c1', 'canon'), cnt('c2', 'canon'))
# edit 9
eq('9', C['RTRBM (canonical)']['nmi_reach'][0], '0.353'); eq('9', C['RTRBM (canonical)']['nmi_reach'][1], '0.029'); eq('9', C['raw windows']['nmi_progress'][0], '0.263'); eq('9', C['raw windows']['nmi_progress'][1], '0.005'); eq('9', C['raw windows']['nmi_reach'][0], '0.363'); eq('9', C['raw windows']['nmi_reach'][1], '0.008')
for k, t in (('diff|nmi_progress|raw windows', ('+0.003', '-0.005', '+0.010')), ('diff|nmi_reach|raw windows', ('-0.010', '-0.026', '+0.006'))):
    for a, b in zip(C[k], t): eq('9d', a, b)
o = ["RTRBM W'=0", "PCA window", "PCA frame", "MLP-AE", "GRU-AE", "window means"]
eq('9r', min(C[k]['nmi_progress'][0] for k in o), '0.257'); eq('9r', max(C[k]['nmi_progress'][0] for k in o), '0.268'); eq('9r', min(C[k]['nmi_reach'][0] for k in o), '0.345'); eq('9r', max(C[k]['nmi_reach'][0] for k in o), '0.386')
eq('9a', C['RTRBM (canonical)']['ari'][0], '0.63'); eq('9a', min(C[k]['ari'][0] for k in ('raw windows', 'PCA window', 'PCA frame')), '0.85'); eq('9a', max(C[k]['ari'][0] for k in ('raw windows', 'PCA window', 'PCA frame')), '0.86')
le('9 shuf', max(max(C[k]['shuf99_progress'], C[k]['shuf99_reach']) for k in C if 'shuf99_progress' in C[k]), 0.0025)
# edit 11, 1, 32
eq('11', W['reach']['x0.01 (canonical)']['med'][0], '0.017'); eq('11', W['reach']['x0.1']['med'][0], '0.15'); eq('11', W['reach']['x1']['med'][0], '0.67')
eq('11', W['reach']['x0.01 (canonical)']['fro'][0], '2.0'); eq('11', W['reach']['x0.1']['fro'][0], '16.4'); eq('11', W['reach']['x1']['fro'][0], '56.3')
wf = [W['reach'][k]['wfro'][0] for k in ('x0.01 (canonical)', 'x0.1', 'x1')]; eq('11 W lo', min(wf), '13', 0); eq('11 W hi', max(wf), '16', 0)
eq('11', W['c1']['x0.01 (canonical)']['med'][0], '0.040'); eq('11', W['c1']['x1']['med'][0], '1.02'); eq('11', W['c2']['x0.01 (canonical)']['med'][0], '0.069'); eq('11', W['c2']['x0.1']['med'][0], '0.46'); eq('11', W['c2']['x1']['med'][0], '1.13')
cm = [W[d]['x0.01 (canonical)']['med'][0] * 100 for d in ('reach', 'c1', 'c2')]; eq('2-7% lo', min(cm), '2', 0); eq('2-7% hi', max(cm), '7', 0)
# edit 8 split-level numbers (paired t, Holm over 4 / 2), recomputed here
import sys, numpy as np; sys.path.insert(0, ".."); os.chdir("/sessions/gracious-tender-keller/mnt/SIT-FUSE-RTRBM")
from rv_stats import paired_seed_contrast, holm
acc = lambda c, m, pr: np.array([np.load(f"experiments/tmlr_review/cache/{c}/{m}_s{s}.npz")["correct_" + pr].mean() for s in ({"c1": range(11, 21), "c2": range(1, 11)}[c])])
ts = [paired_seed_contrast(acc('c2', 'canon', 'rf'), acc('c2', m, 'rf')) for m in BL]; h = holm([t[3] for t in ts]); eq('8 pw', ts[1][0], '+0.043'); eq('8 pw h', h[1], '0.018')
ts = [paired_seed_contrast(acc('c1', 'canon', pr), acc('c1', 'w0', pr)) for pr in ('lin', 'rf')]; h = holm([t[3] for t in ts]); eq('8 w0 lin', ts[0][0], '+0.026'); eq('8 w0 h', h[0], '0.075')
print(f"{n[0]} checks; BAD:", bad if bad else "none")
