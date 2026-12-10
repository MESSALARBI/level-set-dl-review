# Phase 3, part 4: the 16 refinement methods of phase 1 and the 13 variants of phase 2 (code identical to those phases),
# seeded MC-dropout inference for the twelve U-Nets, and uncertainty-quality metrics.
@torch.no_grad()
def infer_volume(m, x, T=MC_T, bs=32):
    D, H = x.shape[-1], x.shape[1]
    mean, var = np.zeros((H, H, D), np.float32), np.zeros((H, H, D), np.float32)
    zs = [z for z in range(D) if (x[0, ..., z] != 0).sum() > 500]
    m.eval()
    for mod in m.modules():
        if isinstance(mod, nn.Dropout2d): mod.train()
    for i in range(0, len(zs), bs):
        zb = zs[i:i + bs]
        xb = torch.from_numpy(np.moveaxis(x[..., zb], -1, 0).astype(np.float32)).to(dev)
        s = torch.stack([torch.sigmoid(m(xb))[:, 0] for _ in range(T)])
        mean[..., zb] = np.moveaxis(s.mean(0).cpu().numpy(), 0, -1)
        var[..., zb] = np.moveaxis(s.var(0).cpu().numpy(), 0, -1)
    m.eval()
    return mean, var

GATED = {**LS_GATED, 'unc_thresh': 0.5}          # a binary gate passed as "uncertainty"
METHODS = {'cnn': dict(ls='cnn', gate=None, params={}),
           'lsmsc': dict(ls='lsmsc', gate='all', params=LS_FULL),
           'ug_tau0.1': dict(ls='ug_lsmsc', gate='raw', params={**LS_GATED, 'unc_thresh': 0.1})}
for gname in ('var', 'ent', 'rand'):
    for c in COVERAGES:
        METHODS[f'ug_{gname}_{round(100 * c)}'] = dict(ls='ug_lsmsc', gate=(gname, c), params=GATED)
METHODS['otsu_var_25'] = dict(ls='ug_gate', gate=('var', 0.25), params=GATED)          # Otsu priors instead of the CNN prior
METHODS['oracle_prior'] = dict(ls='ug_lsmsc', gate='oracle', params=GATED)
METHODS['oracle_prior_30'] = dict(ls='ug_lsmsc', gate='oracle', params={**GATED, 'n_iter': 30})
METHODS['oracle_otsu'] = dict(ls='ug_gate', gate='oracle', params=GATED)
DEPLOYABLE = ['cnn', 'lsmsc', 'ug_tau0.1', 'otsu_var_25'] + [k for k in METHODS if k.startswith(('ug_var', 'ug_ent'))]
print(len(METHODS), 'methods')

def per_slice(vol, active, f):
    out = np.zeros(vol.shape, bool)
    for z in np.where(active)[0]: out[..., z] = f(vol[..., z], z)
    return out

def topk(score, region, k):
    g = np.zeros(region.shape, bool)
    if k <= 0: return g
    idx = np.flatnonzero(region)
    if k >= idx.size: g.flat[idx] = True; return g
    g.flat[idx[np.argpartition(-score.flat[idx], k - 1)[:k]]] = True
    return g

def refine_eval(img, pm, unc, ls, params, gt, cnn, eff, workdir):
    import sys, time, numpy as np
    if workdir not in sys.path: sys.path.insert(0, workdir)
    import ugls
    out = np.zeros(pm.shape, bool); t = 0.0; n = 0
    for z in range(pm.shape[2]):
        if pm[..., z].max() <= .5: continue
        t0 = time.perf_counter()
        out[..., z] = ugls.refine_slice(img[..., z], pm[..., z], unc[..., z], ls, **params)
        t += time.perf_counter() - t0; n += 1
    err, err2 = cnn != gt, out != gt
    idx = np.argwhere(out | gt)                 # HD95 inside the bounding box of both masks (+1 voxel): identical value, ~15x faster
    if idx.size:
        lo, hi = np.maximum(idx.min(0) - 1, 0), idx.max(0) + 2
        sl = tuple(slice(l, h) for l, h in zip(lo, hi))
    else:
        sl = (slice(None),) * 3
    return dict(changed_outside_gate=int(((out != cnn) & ~eff).sum()), dice=ugls.dice(out, gt), hd95=ugls.hd95(out[sl], gt[sl]), fixed=int((err & ~err2).sum()), broken=int((~err & err2).sum()),
                err_in_gate=int((err & eff).sum()), gate_vox=int(eff.sum()), ms_per_slice=1000 * t / max(n, 1))


RULES = {'u1': ('LSMSC', False, GATED),
         'u2': ('LSMSC-local', False, GATED),
         'u3': ('LSMSC-T2', True, GATED),
         'u4': ('Chan-Vese', False, {**CV_PARAMS, 'unc_thresh': 0.5}),
         'u5': ('DRLSE', False, {**DRLSE_PARAMS, 'unc_thresh': 0.5}),
         'u6': ('Re-threshold', False, {'threshold': RETHRESH, 'unc_thresh': 0.5})}
GATES = ('oracle', 'var25')
VARIANTS = ['cnn'] + [f'{u}_{g}' for g in GATES for u in RULES]


def evaluate(pid, img, gt, pm, pv, vmax, spec, k_model):
    brain = img != 0
    pm, pv = pm * brain, pv * brain          # U-Net output restricted to the brain for every method (refine_slice does the same)
    cnn = pm > .5
    active = (pm.max((0, 1)) > .5) & (cnn.sum((0, 1)) >= 5)
    R = per_slice(cnn, active, lambda c, z: binary_dilation(c, iterations=12) & (img[..., z] != 0))
    err = cnn != gt
    pe = np.clip(pm, 1e-6, 1 - 1e-6); ent = -(pe * np.log(pe) + (1 - pe) * np.log(1 - pe))
    rnd = gaussian_filter(np.random.default_rng([SEED_NEW, int(pid.split('_')[-1]), k_model]).standard_normal(pm.shape), (2, 2, 0))
    scores = {'var': pv, 'ent': ent, 'rand': rnd}
    dil = lambda G: per_slice(G, active, lambda g, z: binary_dilation(g, iterations=2) & R[..., z])
    jobs, names = [], []
    for name, ms in METHODS.items():
        gs = ms['gate']
        if gs is None:      G, unc, eff = None, pv, np.zeros_like(cnn)
        elif gs == 'all':   G, unc, eff = None, pv, R
        elif gs == 'raw':   unc = pv; eff = dil(pv >= 0.1)
        elif gs == 'oracle':
            G = err & R; unc = G.astype(np.float32); eff = dil(G)
        else:
            G = topk(scores[gs[0]], R, int(round(gs[1] * cnn.sum()))); unc = G.astype(np.float32); eff = dil(G)
        jobs.append(delayed(refine_eval)(img, pm, unc, ms['ls'], ms['params'], gt, cnn, eff, WORKDIR)); names.append(name)
    outs = Parallel(n_jobs=N_JOBS)(jobs)
    common = dict(patient=pid, model=spec['name'], N=spec['N'], seed=spec['seed'], base=spec['base'],
                  gt_vox=int(gt.sum()), pred_vox=int(cnn.sum()), err_vox=int(err.sum()), err_reach_vox=int((err & R).sum()),
                  region_vox=int(R.sum()), var_max=vmax)
    return [dict(common, method=nm, **o) for nm, o in zip(names, outs)]


def evaluate2(pid, img, t2, gt, pm, pv, name):
    brain = img != 0
    pm, pv = pm * brain, pv * brain
    cnn = pm > .5
    active = (pm.max((0, 1)) > .5) & (cnn.sum((0, 1)) >= 5)
    R = per_slice(cnn, active, lambda c, z: binary_dilation(c, iterations=12) & (img[..., z] != 0))
    err = cnn != gt
    dil = lambda G: per_slice(G, active, lambda g, z: binary_dilation(g, iterations=2) & R[..., z])
    G = {'oracle': err & R, 'var25': topk(pv, R, int(round(GATE_COV * cnn.sum())))}
    E = {g: dil(G[g]) for g in GATES}
    jobs, names = [delayed(ugls_p2.refine_eval2)(img, None, pm, pv, 'cnn', {}, gt, cnn, np.zeros_like(cnn))], ['cnn']
    for g in GATES:
        unc = G[g].astype(np.float32)
        for u, (_, uses_t2, params) in RULES.items():
            jobs.append(delayed(ugls_p2.refine_eval2)(img, t2 if uses_t2 else None, pm, unc, u, params, gt, cnn, E[g]))
            names.append(f'{u}_{g}')
    outs = Parallel(n_jobs=N_JOBS)(jobs)
    common = dict(patient=pid, model=name, gt_vox=int(gt.sum()), pred_vox=int(cnn.sum()), err_vox=int(err.sum()),
                  err_reach_vox=int((err & R).sum()))
    return [dict(common, variant=nm, **o) for nm, o in zip(names, outs)]

# ---------------- phase 3 additions ----------------
INFER_DIR3 = '/tmp/mc_outputs_p3' if IN_KAGGLE else f'{BASE}/phase3/mc_outputs'; os.makedirs(INFER_DIR3, exist_ok=True)
N_BINS = 15

def ece(p, y, n_bins=N_BINS):
    """expected calibration error of the mean MC probability p against the labels y (both 1-D)"""
    if p.size == 0: return np.nan
    b = np.minimum((p * n_bins).astype(int), n_bins - 1)
    cnt = np.bincount(b, minlength=n_bins); sp = np.bincount(b, p, n_bins); sy = np.bincount(b, y.astype(float), n_bins)
    nz = cnt > 0
    return float(np.sum(np.abs(sp[nz] - sy[nz])) / p.size)

def uq_metrics(pid, name, img, gt, pm, pv):
    """How well variance and entropy detect the U-Net's voxel errors, in the brain and in the refinement region R."""
    brain = img != 0
    cnn = pm > .5
    active = (pm.max((0, 1)) > .5) & (cnn.sum((0, 1)) >= 5)
    R = per_slice(cnn, active, lambda c, z: binary_dilation(c, iterations=12) & (img[..., z] != 0))
    err = cnn != gt
    pe = np.clip(pm, 1e-6, 1 - 1e-6); ent = -(pe * np.log(pe) + (1 - pe) * np.log(1 - pe))
    row = dict(patient=pid, model=name, brain_vox=int(brain.sum()), R_vox=int(R.sum()), err_vox=int(err.sum()),
               err_in_R=int((err & R).sum()), dice_cnn=ugls.dice(cnn, gt), ece_brain=ece(pm[brain], gt[brain]), ece_R=ece(pm[R], gt[R]))
    for reg_name, reg in (('brain', brain), ('R', R)):
        e = err[reg]
        for sname, sc in (('var', pv), ('ent', ent)):
            s = sc[reg]
            ok = 0 < e.sum() < e.size
            row[f'auroc_{sname}_{reg_name}'] = roc_auc_score(e, s) if ok else np.nan
            row[f'auprc_{sname}_{reg_name}'] = average_precision_score(e, s) if ok else np.nan
        row[f'err_rate_{reg_name}'] = float(e.mean()) if e.size else np.nan      # AUPRC of a random detector
    return row

def infer_all(pid):
    """Seeded MC-dropout outputs of the twelve U-Nets for one patient (seed formula of phase 1, model index k), and their
    uncertainty metrics. Outputs are cropped around the U-Net mask (+13 px) and saved, as in phase 1."""
    f = f'{INFER_DIR3}/{pid}.npz'
    if os.path.exists(f): return None
    x, gt, _ = load_case(pid); img = x[0].astype(np.float32); brain = img != 0
    d = dict(flair=x[0], t2=x[3], gt=np.packbits(gt), shape=np.array(gt.shape)); uq = []
    for k, s in enumerate(SPECS):
        torch.manual_seed(SEED_NEW * 100000 + int(pid.split('_')[-1]) * 100 + k)
        pm, pv = infer_volume(MODELS[s['name']], x)
        pm, pv = pm * brain, pv * brain
        uq.append(uq_metrics(pid, s['name'], img, gt, pm, pv))
        idx = np.argwhere(pm > .5)
        lo, hi = (np.maximum(idx.min(0) - [13, 13, 0], 0), np.minimum(idx.max(0) + [14, 14, 1], gt.shape)) if idx.size else (np.zeros(3, int),) * 2
        sl = tuple(slice(a, b) for a, b in zip(lo, hi))
        d.update({f"{s['name']}_box": np.concatenate([lo, hi]), f"{s['name']}_pm": pm[sl], f"{s['name']}_pv": pv[sl],
                  f"{s['name']}_vmax": np.float32(pv.max())})
    tmp = f'{INFER_DIR3}/tmp_{pid}.npz'
    np.savez_compressed(tmp, **d); os.replace(tmp, f)
    return uq

def load_all(pid):
    z = np.load(f'{INFER_DIR3}/{pid}.npz')
    shape = tuple(z['shape']); gt = np.unpackbits(z['gt'], count=int(np.prod(shape))).reshape(shape).astype(bool)
    def outputs(name):
        b = z[f'{name}_box']; sl = tuple(slice(a, c) for a, c in zip(b[:3], b[3:]))
        pm, pv = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
        pm[sl], pv[sl] = z[f'{name}_pm'], z[f'{name}_pv']
        return pm, pv, float(z[f'{name}_vmax'])
    return z['flair'].astype(np.float32), z['t2'].astype(np.float32), gt, outputs
print(len(METHODS), 'phase-1 methods,', len(VARIANTS), 'phase-2 variants')
print('part 4 OK')
