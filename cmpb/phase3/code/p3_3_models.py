# Phase 3, part 3: image loading and U-Net (identical to phases 1 and 2), the eleven phase-1 U-Nets,
# the new N = 210 model trained with 4000 steps, and the training exposure of every model.
MODS = ['flair', 't1', 't1ce', 't2']
def load_case(pid):
    cdir = f'{DATA_DIR}/{pid}'; a, b = CROP
    x = np.stack([nib.load(f'{cdir}/{pid}_{m}.nii.gz').get_fdata(dtype=np.float32) for m in MODS])[:, a:b, a:b, :]
    seg = nib.load(f'{cdir}/{pid}_seg.nii.gz').get_fdata(dtype=np.float32)[a:b, a:b, :]
    brain = x[0] > 0
    for c in range(4):
        v = x[c][brain]; x[c] = np.where(brain, (x[c] - v.mean()) / (v.std() + 1e-6), 0)
    return x.astype(np.float16), seg > 0, brain           # whole tumour

def cache_patient(pid):
    fx, fy = f'{CACHE}/{pid}_x.npy', f'{CACHE}/{pid}_y.npy'
    if os.path.exists(fy): return
    x, g, brain = load_case(pid)
    r = np.random.default_rng([SEED_CASE, int(pid.split('_')[-1])])   # same empty slices whatever the run order
    zs = [z for z in range(g.shape[2]) if brain[..., z].sum() >= 1000 and (g[..., z].any() or r.random() < KEEP_EMPTY)]
    np.save(fx + '.tmp.npy', np.moveaxis(x[..., zs], -1, 0)); np.save(fy + '.tmp.npy', np.moveaxis(g[..., zs], -1, 0).astype(np.uint8))
    os.replace(fx + '.tmp.npy', fx); os.replace(fy + '.tmp.npy', fy)

import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, RandomSampler
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
print('device:', dev, torch.cuda.get_device_name(0) if dev == 'cuda' else '')

def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))
class UNetMC(nn.Module):
    def __init__(self, cin=4, base=32, p=DROPOUT_P):
        super().__init__()
        ch = [base, base * 2, base * 4, base * 8, base * 16]
        self.enc = nn.ModuleList([block(cin, ch[0])] + [block(ch[i], ch[i + 1]) for i in range(4)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2) for i in reversed(range(4))])
        self.dec = nn.ModuleList([block(ch[i] * 2, ch[i]) for i in reversed(range(4))])
        self.drop = nn.Dropout2d(p); self.head = nn.Conv2d(ch[0], 1, 1)
    def forward(self, x):
        skips = []
        for i, e in enumerate(self.enc):
            x = e(x if i == 0 else F.max_pool2d(x, 2)); skips.append(x)
        x = self.drop(skips.pop())
        for up, dec in zip(self.up, self.dec):
            x = self.drop(dec(torch.cat([up(x), skips.pop()], 1)))
        return self.head(x)

class Slices(Dataset):
    def __init__(s, pids, aug):
        s.pids, s.aug, s._a = pids, aug, {}
        s.index = [(k, i) for k, p in enumerate(pids) for i in range(np.load(f'{CACHE}/{p}_y.npy', mmap_mode='r').shape[0])]
    def __len__(s): return len(s.index)
    def __getitem__(s, j):
        k, i = s.index[j]
        if k not in s._a:
            p = s.pids[k]; s._a[k] = (np.load(f'{CACHE}/{p}_x.npy', mmap_mode='r'), np.load(f'{CACHE}/{p}_y.npy', mmap_mode='r'))
        X, Y = s._a[k]
        x, y = np.array(X[i], np.float32), np.array(Y[i], np.float32)[None]
        if s.aug:
            if random.random() < .5: x, y = x[:, :, ::-1], y[:, :, ::-1]
            if random.random() < .5: x, y = x[:, ::-1], y[:, ::-1]
        return torch.from_numpy(x.copy()), torch.from_numpy(y.copy())

def loss_fn(logit, y):
    p = torch.sigmoid(logit)
    d = 1 - (2 * (p * y).sum((1, 2, 3)) + 1) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1)
    return F.binary_cross_entropy_with_logits(logit, y) + d.mean()

def train_steps(spec):
    """Phase-1 training by steps (identical to phase 1, cell 'train'): used here only for the new N = 210 model."""
    ck, part = f"{MODELS_DIR}/{spec['name']}.pt", f"{MODELS_DIR}/{spec['name']}.partial.pt"
    sd = 1000 * spec['N'] + spec['seed']
    torch.manual_seed(sd); random.seed(sd); np.random.seed(sd % 2**32)
    m = UNetMC(base=spec['base']).to(dev)
    if os.path.exists(ck):
        m.load_state_dict(torch.load(ck, map_location=dev)); print(spec['name'], 'loaded'); return m
    t0 = time.time()
    for p in spec['pids']: cache_patient(p)
    ds = Slices(spec['pids'], True); steps = spec['steps']
    opt = torch.optim.AdamW(m.parameters(), LR, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    scaler = torch.amp.GradScaler(enabled=dev == 'cuda'); start, log = 0, []
    if os.path.exists(part):
        st = torch.load(part, map_location=dev)
        for o, k in ((m, 'model'), (opt, 'opt'), (sch, 'sch'), (scaler, 'scaler')): o.load_state_dict(st[k])
        start, log = st['step'], st['log']; print(spec['name'], 'resumed at step', start)
    g = torch.Generator(); g.manual_seed(sd * 100003 + start)
    dl = DataLoader(ds, BATCH, sampler=RandomSampler(ds, replacement=True, num_samples=(steps - start) * BATCH, generator=g),
                    num_workers=2, drop_last=True)
    print(f"{spec['name']}: {len(spec['pids'])} patients, {len(ds)} slices, {steps} steps (cache {time.time() - t0:.0f}s)")
    m.train(); step, tl, n, t1 = start, 0.0, 0, time.time()
    for x, y in dl:
        x, y = x.to(dev), y.to(dev)
        with torch.autocast(dev, enabled=dev == 'cuda'):
            l = loss_fn(m(x), y)
        opt.zero_grad(); scaler.scale(l).backward(); scaler.step(opt); scaler.update(); sch.step()
        step += 1; tl += l.item(); n += 1
        if step % 250 == 0 or step == steps:
            log.append(dict(step=step, loss=tl / n)); print(f'  step {step}/{steps} loss {tl / n:.4f} ({time.time() - t1:.0f}s)'); tl, n = 0.0, 0
        if step % 500 == 0 and step < steps:
            torch.save(dict(model=m.state_dict(), opt=opt.state_dict(), sch=sch.state_dict(), scaler=scaler.state_dict(),
                            step=step, log=log), part)
    torch.save(m.state_dict(), ck); pd.DataFrame(log).to_csv(f"{OUT3}/training_log_{spec['name']}.csv", index=False)
    if os.path.exists(part): os.remove(part)
    print(f"{spec['name']} done in {(time.time() - t0) / 60:.1f} min")
    return m

def load_model(spec):
    ck = f"{MODELS_DIR}/{spec['name']}.pt"
    assert os.path.exists(ck), f"model {spec['name']} missing from the inputs: STOP"
    m = UNetMC(base=spec['base']).to(dev)
    m.load_state_dict(torch.load(ck, map_location=dev)); print(spec['name'], 'loaded')
    return m

# the phase-1 list in phase-1 order (index k = dropout seed of each model), then the new model as k = len(phase-1 list)
SPECS = [dict(name=f'N{N:03d}_s{s}', N=N, seed=s, base=32, pids=P1['train_subsets'][f'N{N}_s{s}'], steps=STEPS_SMALL)
         for N in N_SIZES for s in SEEDS]
SPECS += [dict(name=f'N{N:03d}_s0', N=N, seed=0, base=32, pids=P1['train_subsets'][f'N{N}_s0'], steps=STEPS_SMALL) for N in N_EXTRA]
SPECS += [dict(name='N210_ref', N=len(CS['train']), seed=0, base=32, pids=CS['train'], steps=None)]
N_PHASE1 = len(SPECS)
SPECS += [dict(name=NEW_REF, N=len(CS['train']), seed=0, base=32, pids=CS['train'], steps=STEPS_SMALL)]
MODELS = {s['name']: load_model(s) for s in SPECS[:N_PHASE1]}
MODELS[NEW_REF] = train_steps(SPECS[-1])

# training exposure: slices per training set, optimisation steps, and how often each slice is seen on average
rows = []
for s in SPECS:
    for p in s['pids']: cache_patient(p)
    n_sl = len(Slices(s['pids'], False))
    steps = s['steps'] if s['steps'] else REF_EPOCHS * n_sl // BATCH     # case-study model: 15 epochs (same slice rule)
    rows.append(dict(model=s['name'], patients=len(s['pids']), slices=n_sl, steps=steps, samples=steps * BATCH,
                     passes_per_slice=round(steps * BATCH / n_sl, 1)))
EXPO = pd.DataFrame(rows); EXPO.to_csv(f'{OUT3}/training_exposure.csv', index=False)
print(EXPO.to_string(index=False))
print('part 3 OK')
