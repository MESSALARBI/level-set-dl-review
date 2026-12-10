# Phase 2, part 3: image loading (phase-1 cell 7), the U-Net (phase-1 cell 8) and the five U-Nets of phase 2.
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

def load_model(spec):
    ck = f"{MODELS_DIR}/{spec['name']}.pt"
    assert os.path.exists(ck), f"model {spec['name']} missing: STOP"
    m = UNetMC(base=spec['base']).to(dev)
    m.load_state_dict(torch.load(ck, map_location=dev)); print(spec['name'], 'loaded')
    return m

# the full phase-1 list, so that each model keeps its phase-1 index (dropout seeds); only KEEP is loaded
SPECS = [dict(name=f'N{N:03d}_s{s}', N=N, seed=s, base=32) for N in N_SIZES for s in SEEDS]
SPECS += [dict(name=f'N{N:03d}_s0', N=N, seed=0, base=32) for N in N_EXTRA]
SPECS += [dict(name='N210_ref', N=len(CS['train']), seed=0, base=32)]
MODELS = {s['name']: load_model(s) for s in SPECS if s['name'] in KEEP}
assert len(MODELS) == len(KEEP), 'a model of phase 2 is missing: STOP'
print('part 3 OK')
