# Phase 2, part 4: MC-dropout outputs (as phase 1, same dropout seeds), the two gates of phase 1, and the six update rules.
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

GATED = {**LS_GATED, 'unc_thresh': 0.5}
RULES = {'u1': ('LSMSC', False, GATED),
         'u2': ('LSMSC-local', False, GATED),
         'u3': ('LSMSC-T2', True, GATED),
         'u4': ('Chan-Vese', False, {**CV_PARAMS, 'unc_thresh': 0.5}),
         'u5': ('DRLSE', False, {**DRLSE_PARAMS, 'unc_thresh': 0.5}),
         'u6': ('Re-threshold', False, {'threshold': RETHRESH, 'unc_thresh': 0.5})}
GATES = ('oracle', 'var25')
VARIANTS = ['cnn'] + [f'{u}_{g}' for g in GATES for u in RULES]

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

INFER_DIR2 = '/tmp/mc_outputs_p2' if IN_KAGGLE else f'{BASE}/phase2/mc_outputs'; os.makedirs(INFER_DIR2, exist_ok=True)
K_OF = {s['name']: k for k, s in enumerate(SPECS)}          # phase-1 index of each model

def infer_patient2(pid):
    f = f'{INFER_DIR2}/{pid}.npz'
    if os.path.exists(f): return
    x, gt, _ = load_case(pid); img = x[0]; brain = img != 0
    d = dict(flair=img, t2=x[3], gt=np.packbits(gt), shape=np.array(gt.shape))
    for name, m in MODELS.items():
        torch.manual_seed(SEED_NEW * 100000 + int(pid.split('_')[-1]) * 100 + K_OF[name])     # phase-1 seed
        pm, pv = infer_volume(m, x)
        pm, pv = pm * brain, pv * brain
        idx = np.argwhere(pm > .5)
        lo, hi = (np.maximum(idx.min(0) - [13, 13, 0], 0), np.minimum(idx.max(0) + [14, 14, 1], gt.shape)) if idx.size else (np.zeros(3, int),) * 2
        sl = tuple(slice(a, b) for a, b in zip(lo, hi))
        d.update({f'{name}_box': np.concatenate([lo, hi]), f'{name}_pm': pm[sl], f'{name}_pv': pv[sl]})
    tmp = f'{INFER_DIR2}/tmp_{pid}.npz'
    np.savez_compressed(tmp, **d); os.replace(tmp, f)

def load_patient2(pid):
    z = np.load(f'{INFER_DIR2}/{pid}.npz')
    shape = tuple(z['shape']); gt = np.unpackbits(z['gt'], count=int(np.prod(shape))).reshape(shape).astype(bool)
    def outputs(name):
        b = z[f'{name}_box']; sl = tuple(slice(a, c) for a, c in zip(b[:3], b[3:]))
        pm, pv = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
        pm[sl], pv[sl] = z[f'{name}_pm'], z[f'{name}_pv']
        return pm, pv
    return z['flair'].astype(np.float32), z['t2'].astype(np.float32), gt, outputs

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
print(len(VARIANTS), 'variants:', ', '.join(VARIANTS))
print('part 4 OK')
