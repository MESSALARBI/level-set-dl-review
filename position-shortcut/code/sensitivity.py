"""Sensitivity analyses added after internal review (all decided after the primary results were seen).

    python code/sensitivity.py      # a few minutes; runs reproduce.py first; writes results/reproduced/sensitivity.json
"""
import contextlib, io
with contextlib.redirect_stdout(io.StringIO()):
    from reproduce import *
NB = 500; out = {}; ones = np.ones(nP)
def summary(name, fn, seed=21, s=None):
    """Arm values, matched minus usual, 95% and 90% intervals (patients and seeds resampled), for each metric."""
    s = list(range(len(seeds))) if s is None else s
    p = {k: v[:, :, s] for k, v in fn(ones).items()}; g = np.random.default_rng(seed); bb = []
    for _ in range(NB):
        w = np.bincount(g.integers(0, nP, nP), minlength=nP).astype(float); sd = g.integers(0, len(s), len(s))
        bb.append({k: v[:, :, s][:, :, sd].mean((1, 2)) for k, v in fn(w).items()})
    for k in p:
        m, b = p[k].mean((1, 2)), np.array([x[k] for x in bb]); d = b[:, 1] - b[:, 0]
        out[f'{name}:{k}'] = dict(usual=m[0], matched=m[1], usual_ci=ci(b[:, 0]).tolist(), matched_ci=ci(b[:, 1]).tolist(),
            diff=m[1] - m[0], ci95=ci(d).tolist(), ci90=ci(d, (5, 95)).tolist(), pairs_matched_higher=int((p[k][1] > p[k][0]).sum()), pairs=int(p[k][0].size))
        o = out[f'{name}:{k}']; print(f"{name}:{k:22s} usual {m[0]:.3f} matched {m[1]:.3f} diff {o['diff']:+.3f} 95% {np.round(o['ci95'],3)} 90% {np.round(o['ci90'],3)} pairs {o['pairs_matched_higher']}/{o['pairs']}")
def blank(*ks): return {k: np.zeros((2, len(Ns), len(seeds))) for k in ks}
rho = lambda a, b: 1 - (b - .5) / (a - .5)

# 1. direct change in AUC, no ratio
def f1(w):
    o = blank('auc_before', 'auc_after', 'auc_drop')
    for j, e in E.items(): i = at(*j); a, b = e['full'](w), e['rem'](w); o['auc_before'][i], o['auc_after'][i], o['auc_drop'][i] = a, b, a - b
    return o
summary('direct', f1); p = f1(ones); out['auc_range'] = dict(before_min=p['auc_before'].min(), after_min=p['auc_after'].min(), after_max=p['auc_after'].max()); print(out['auc_range'])

# 2. change in output: tumour slices (removal) and tumour-free slices (same filling, no tumour to remove)
cV, cF = code[V], code[FN]
wm = lambda x, c, w: (x * w[c]).sum() / w[c].sum()
def f2(w):
    o = blank('shift_positive', 'shift_negative', 'separation', 'fill_auc', 'negative_abs_shift', 'ratio')
    for j, r in R.items():
        i = at(*j); dp, dn = r['removed'] - r['test'][V], r['filled'] - r['test'][FN]
        o['shift_positive'][i], o['shift_negative'][i] = wm(dp, cV, w), wm(dn, cF, w); o['negative_abs_shift'][i] = wm(abs(dn), cF, w)
        o['separation'][i] = wm(r['test'][V], cV, w) - wm(r['test'][neg], code[neg], w); o['fill_auc'][i] = E[j]['fill'](w)
        o['ratio'][i] = o['shift_negative'][i] / o['separation'][i]
    return o
summary('output', f2); q = f2(ones)['fill_auc']; out['fill_auc_range'] = [q.min(), q.max()]; print('fill auc range', out['fill_auc_range'])

# 3. replacement in both classes: removed tumour slices against tumour-free slices that were also filled
eF = np.r_[V, FN]; yF = np.r_[np.ones(len(V)), np.zeros(len(FN))]; FB = {j: (FastAUC(r['test'][eF], yF, code[eF]), FastAUC(np.r_[r['removed'], r['filled']], yF, code[eF])) for j, r in R.items()}
def f3(w):
    o = blank('rho', 'rho_unfilled_negatives')
    for j, (a, b) in FB.items(): i = at(*j); o['rho'][i] = rho(a(w), b(w))
    return o
UN = {j: FastAUC(np.r_[r['removed'], r['test'][FN]], yF, code[eF]) for j, r in R.items()}
def f3b(w):
    o = f3(w)
    for j in R: o['rho_unfilled_negatives'][at(*j)] = rho(FB[j][0](w), UN[j](w))
    return o
summary('filled_both_classes', f3b)

# 4. every patient weighs the same
cnt_p, cnt_n = np.bincount(code[V], minlength=nP), np.bincount(code[neg], minlength=nP)
eq = np.r_[1 / cnt_p[code[V]], 1 / cnt_n[code[neg]]]
def f4(w):
    o = blank('rho', 'auc_drop')
    for j, e in E.items(): i = at(*j); a, b = e['full'](w, eq), e['rem'](w, eq); o['rho'][i], o['auc_drop'][i] = rho(a, b), a - b
    return o
summary('equal_patients', f4)
def within(sc):
    v = np.full(nP, np.nan)
    for k in range(nP):
        m = code[ev] == k; a, b = sc[m & (yv == 1)], sc[m & (yv == 0)]
        if len(a) and len(b): r_ = rankdata(np.r_[a, b])[:len(a)].sum(); v[k] = (r_ - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))
    return v
W = {j: (within(r['test'][ev]), within(np.r_[r['removed'], r['test'][neg]])) for j, r in R.items()}
def f5(w):
    o = blank('rho', 'auc_drop')
    for j, (a, b) in W.items(): k = ~np.isnan(a); i = at(*j); a_, b_ = (a[k] * w[k]).sum() / w[k].sum(), (b[k] * w[k]).sum() / w[k].sum(); o['rho'][i], o['auc_drop'][i] = rho(a_, b_), a_ - b_
    return o
summary('within_patient', f5)
out['patients_within'] = int((~np.isnan(W[('usual', 5, 0)][0])).sum()); out['largest_patient_share'] = dict(positive=cnt_p.max() / cnt_p.sum(), negative=cnt_n.max() / cnt_n.sum())
loo = []
for k in range(nP):
    w = ones.copy(); w[k] = 0; m = np.zeros((2, 2, len(Ns), len(seeds)))
    for j, e in E.items(): i = at(*j); m[(0, *i)] = rho(e['full'](w), e['rem'](w)); m[(1, *i)] = (w[ok] * e['gradcam']).sum() / w[ok].sum()
    loo.append((m[:, 1] - m[:, 0]).mean((1, 2)))
loo = np.array(loo); out['leave_one_patient_out'] = dict(rho=[loo[:, 0].min(), loo[:, 0].max()], gradcam=[loo[:, 1].min(), loo[:, 1].max()]); print(out['patients_within'], out['largest_patient_share'], out['leave_one_patient_out'])

# 5. Colab networks only (all pairs with seeds 0-3)
def f6(w): m = metrics(w); return dict(rho=m['rho'], gradcam=m['gradcam'])
summary('seeds_0_3', f6, s=[0, 1, 2, 3])

# 6. larger minimum tumour area in the test slices
for px in (100, 300, 1000):
    k = np.r_[dte.tumour_px.values[V] >= px, np.ones(len(neg), bool)]
    def f7(w, k=k):
        o = blank('rho')
        for j, e in E.items(): a, b = e['full'](w, k), e['rem'](w, k); o['rho'][at(*j)] = rho(a, b)
        return o
    out[f'n_tumour_px_{px}'] = int(k[:len(V)].sum()); summary(f'tumour_px_{px}', f7)

# 7. height balancing: number of bins, sparse bins, counts per bin
for nb, least in ((10, 0), (20, 0), (40, 0), (20, 50)):
    hb_ = np.minimum((dte.height.values * nb).astype(int), nb - 1)[ev]
    use = np.isin(hb_, [b for b in range(nb) if min(((hb_ == b) & (yv == c)).sum() for c in (0, 1)) >= least])
    def bal(w):
        w = w[code[ev]]; p_, n_ = np.bincount(hb_, w * yv, nb), np.bincount(hb_, w * (1 - yv), nb); t = np.minimum(p_, n_)
        with np.errstate(all='ignore'): return np.where(yv == 1, np.nan_to_num(t / p_)[hb_], np.nan_to_num(t / n_)[hb_]) * use
    def f8(w):
        h = bal(w); o = blank('rho', 'auc')
        for j, e in E.items(): i = at(*j); a, b = e['full'](w, h), e['rem'](w, h); o['rho'][i], o['auc'][i] = rho(a, b), a
        return o
    summary(f'balanced_bins{nb}_min{least}', f8, seed=7)
rows = []
h = balance(ones)
for b in range(B):
    m = be == b; rows.append(dict(height=f'{b/B:.2f}-{(b+1)/B:.2f}', tumour=int((m & (yv == 1)).sum()), tumour_patients=len(set(code[ev][m & (yv == 1)])), tumour_free=int((m & (yv == 0)).sum()),
        free_patients=len(set(code[ev][m & (yv == 0)])), weight_per_class=float(h[m & (yv == 1)].sum())))
hb = pd.DataFrame(rows); hb.to_csv(f'{OUT}/height_bins.csv', index=False); print(hb.to_string()); out['balanced_weight_per_class'] = hb.weight_per_class.sum()

# 8. training slices per class at each N
ts = [dict(N=N, per_class_min=min(x), per_class_max=max(x), per_class_mean=float(np.mean(x))) for N in Ns for x in [[int(R[('matched', N, s)]['n_slices']) // 2 for s in seeds]]]
assert all(int(R[('usual', N, s)]['n_slices']) == int(R[('matched', N, s)]['n_slices']) for N in Ns for s in seeds)
pd.DataFrame(ts).to_csv(f'{OUT}/training_slices.csv', index=False); print(pd.DataFrame(ts))
json.dump(out, open(f'{OUT}/sensitivity.json', 'w'), indent=1, default=float)
