"""Recompute the paper's experiment 1 numbers and Figures 3-4 from the saved network outputs.

No GPU and no BraTS images needed. From the folder that holds code/ and results/:
    python code/reproduce.py            # full run, a few minutes
Writes results/reproduced/ and stops with an error if a number differs from results/exp1/result.json
or from the rounded values printed in the article.
"""
import json, os
import numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D, OUT = f'{ROOT}/results/exp1', f'{ROOT}/results/reproduced'
os.makedirs(OUT, exist_ok=True)

P = json.load(open(f'{D}/protocol.json'))['P']; saved = json.load(open(f'{D}/result.json'))
arms, Ns, seeds = P['arms'], P['N_grid'], P['seeds']
dte = pd.read_csv(f'{D}/test_slices.csv'); ix = np.load(f'{D}/test_index.npz'); V, FN, EXPL = ix['V'], ix['FN'], ix['EXPL']
R = {(a, N, s): dict(np.load(f'{D}/runs/{a}_N{N:03d}_s{s}.npz')) for a in arms for N in Ns for s in seeds}
MAPS = ('gradcam', 'intgrad', 'occlusion')
code, names = pd.factorize(dte.pid); nP = len(names)
neg = np.where(dte.y == 0)[0]; ev = np.r_[V, neg]; yv = np.r_[np.ones(len(V)), np.zeros(len(neg))]; ce = code[EXPL]
at = lambda a, N, s: (arms.index(a), Ns.index(N), seeds.index(s))
ci = lambda x, q=(2.5, 97.5): np.percentile(x, q, axis=0)


class FastAUC:
    """AUC (ties count half); w weights patients, extra weights slices."""
    def __init__(s, score, y, c): _, s.inv = np.unique(score, return_inverse=True); s.y, s.c, s.k = y, c, s.inv.max() + 1
    def __call__(s, w, extra=1.):
        w = w[s.c] * extra; p, n = np.bincount(s.inv, w * s.y, s.k), np.bincount(s.inv, w * (1 - s.y), s.k)
        return (p * (np.cumsum(n) - n / 2)).sum() / (p.sum() * n.sum())


# ---------- 1. Primary analysis (set before training) ----------
cnt = np.bincount(ce, minlength=nP); ok = cnt > 0
def per_patient(v): return np.bincount(ce, v, nP)[ok] / cnt[ok]          # every patient counts once
E = {}
for j, r in R.items():
    E[j] = dict(full=FastAUC(r['test'][ev], yv, code[ev]), rem=FastAUC(np.r_[r['removed'], r['test'][neg]], yv, code[ev]),
                all=FastAUC(r['test'], dte.y.values.astype(float), code),
                fill=FastAUC(np.r_[r['filled'], r['test'][FN]], np.r_[np.ones(len(FN)), np.zeros(len(FN))], code[np.r_[FN, FN]]),
                **{m: per_patient(2 * r[m][:, 0] - 1.) for m in MAPS})

def metrics(w):
    o = {k: np.zeros((2, len(Ns), len(seeds))) for k in ('auc', 'rho', 'rho_raw', 'fill_effect', *MAPS)}
    for j, e in E.items():
        i = at(*j); o['auc'][i] = e['all'](w); o['rho_raw'][i] = 1 - (e['rem'](w) - .5) / (e['full'](w) - .5)
        o['rho'][i] = np.clip(o['rho_raw'][i], 0, 1); o['fill_effect'][i] = e['fill'](w) - .5
        for m in MAPS: o[m][i] = (w[ok] * e[m]).sum() / w[ok].sum()
    return o

def bootstrap(fn, n, seed):
    """Resample patients and seeds together."""
    g, out = np.random.default_rng(seed), []
    for _ in range(n):
        w = np.bincount(g.integers(0, nP, nP), minlength=nP).astype(float); sd = g.integers(0, len(seeds), len(seeds))
        out.append({k: v[:, :, sd].mean(2) for k, v in fn(w).items()})
    return {k: np.stack([x[k] for x in out]) for k in out[0]}

one = np.ones(nP); pt = metrics(one); bs = bootstrap(metrics, P['n_boot'], P['seed'])
diff = {}
for k in pt:
    m, dm = pt[k].mean(2), (bs[k][:, 1] - bs[k][:, 0]).mean(1)
    diff[k] = dict(diff=(m[1] - m[0]).mean(), lo=ci(dm)[0], hi=ci(dm)[1], ci90=ci(dm, (5, 95)).tolist(),
                   p=min(1., 2 * (1 + min((dm <= 0).sum(), (dm >= 0).sum())) / (len(dm) + 1)))
    for f in ('diff', 'lo', 'hi', 'p'): assert abs(diff[k][f] - saved['differences'][k][f]) < 1e-6, (k, f, diff[k][f], saved['differences'][k][f])
print('Primary analysis: identical to result.json')
for k in ('rho', 'gradcam'): print(f"  {k}: {diff[k]['diff']:+.3f} (95% CI {diff[k]['lo']:+.3f} to {diff[k]['hi']:+.3f})")

# ---------- 2. Exploratory: test slices balanced for height (decided after the primary results) ----------
B = 20; hbin = np.minimum((dte.height.values * B).astype(int), B - 1); be = hbin[ev]
hrate = np.array([dte.y.values[hbin == b].mean() for b in range(B)])     # share of test slices with tumour at each height

def balance(w):
    """Slice weights that give both classes the same total in each height bin."""
    w = w[code[ev]]; p, n = np.bincount(be, w * yv, B), np.bincount(be, w * (1 - yv), B); t = np.minimum(p, n)
    with np.errstate(all='ignore'): return np.where(yv == 1, np.nan_to_num(t / p)[be], np.nan_to_num(t / n)[be])

def balanced(w):
    h = balance(w); o = {k: np.zeros((2, len(Ns), len(seeds))) for k in ('auc', 'auc_h', 'rho', 'rho_h')}
    for j, e in E.items():
        i = at(*j); x, y, xh, yh = e['full'](w), e['rem'](w), e['full'](w, h), e['rem'](w, h)
        o['auc'][i], o['auc_h'][i], o['rho'][i], o['rho_h'][i] = x, xh, 1 - (y - .5) / (x - .5), 1 - (yh - .5) / (xh - .5)
    return o
ph = balanced(one); bh = bootstrap(balanced, 500, 7)

# output on tumour-free slices against the tumour rate at that height; Grad-CAM difference at each N
pull = np.zeros((2, len(Ns), len(seeds))); G = np.zeros(pull.shape + (int(ok.sum()),)); RK = np.zeros(pull.shape + (len(neg),))
hr = rankdata(hrate[hbin[neg]])
for j, r in R.items():
    i = at(*j); pull[i] = spearmanr(r['test'][neg], hrate[hbin[neg]])[0]; RK[i] = rankdata(r['test'][neg]); G[i] = E[j]['gradcam']
def wcorr(X, y, w):
    w = w / w.sum(); X = X - (X @ w)[..., None]; y = y - y @ w
    return (X * y) @ w / np.sqrt(((X ** 2) @ w) * ((y ** 2) @ w))
bx = bootstrap(lambda w: dict(cam=G @ (w[ok] / w[ok].sum()), pull=wcorr(RK, hr, w[code[neg]])), 300, 11)

gap = lambda p, b: ((p[1] - p[0]).mean(), *ci((b[:, 1] - b[:, 0]).mean(1)))
x = dict(rho_gap_balanced=gap(ph['rho_h'], bh['rho_h']), auc_gap_balanced=gap(ph['auc_h'], bh['auc_h']),
         auc=ph['auc'].mean((1, 2)).tolist(), auc_balanced=ph['auc_h'].mean((1, 2)).tolist(),
         usual_N5=[ph['auc'][0, 0].mean(), ph['auc_h'][0, 0].mean()], pull=pull.mean((1, 2)).tolist(),
         pull_gap=(pull[0].mean() - pull[1].mean(), *ci((bx['pull'][:, 0] - bx['pull'][:, 1]).mean(1))),
         pairs_rho_higher_when_matched=int((ph['rho'][1] > ph['rho'][0]).sum()),
         gradcam_diff_by_N=(G[1] - G[0]).mean((1, 2)).tolist(), gradcam_diff_by_N_ci=ci(bx['cam'][:, 1] - bx['cam'][:, 0]).tolist())

paper = dict(rho_gap_balanced=[.018, -.028, .059], auc_gap_balanced=[.022, .011, .035], auc=[.952, .934], auc_balanced=[.879, .901],
             usual_N5=[.873, .674], pull=[.501, .107], pull_gap=[.393, .327, .454])
for k, v in paper.items(): assert np.allclose(x[k], v, atol=.00051), (k, x[k], v)
c_ = np.array(x['gradcam_diff_by_N_ci'])
for n, v in {5: (.131, .041, .246), 10: (.076, .028, .118), 160: (-.027, -.050, -.007), 210: (-.023, -.039, -.004)}.items():
    q = Ns.index(n); assert np.allclose((x['gradcam_diff_by_N'][q], c_[0, q], c_[1, q]), v, atol=.00051), (n, v)
assert x['pairs_rho_higher_when_matched'] == 35
print('Exploratory analyses: identical to the article'); print(json.dumps(x, indent=1, default=float))
json.dump(dict(primary=diff, exploratory=x), open(f'{OUT}/summary.json', 'w'), indent=1, default=float)

# ---------- 3. Figures 3 and 4 ----------
plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 9, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False, 'axes.titlelocation': 'left'})
def draw(fname, panels, ref=None):
    fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.6), layout='constrained')
    for a, l, (p, b, t, yl) in zip(ax, 'abc', panels):
        for i, (lab, col, mk) in enumerate((('Usual slices', '#D55E00', 'o'), ('Height-matched', '#0072B2', 's'))):
            q = ci(b[:, i]); a.fill_between(range(len(Ns)), *q, color=col, alpha=.2, lw=0)
            a.plot(range(len(Ns)), p[i].mean(-1), color=col, marker=mk, ms=3.5, lw=1.3, label=lab)
        a.set_xticks(range(len(Ns)), Ns); a.set(xlabel='Training patients', ylabel=yl); a.set_title(t); a.margins(.05)
        a.text(-.28, 1.02, l, transform=a.transAxes, fontweight='bold', fontsize=10)
    if ref is not None:
        ax[2].axhline(ref, color='.45', lw=.8, ls='--'); ax[2].text(6.2, ref - .02, 'Location map, no network', ha='right', va='top', color='.35')
    ax[0].legend(loc='lower right'); fig.savefig(f'{OUT}/{fname}', dpi=400); plt.close(fig)
draw('Fig3.png', [(pt['auc'], bs['auc'], 'Detection', 'Test AUC'), (pt['rho'], bs['rho'], 'Reliance on the tumour', 'Reliance ρ'),
                  (pt['gradcam'], bs['gradcam'], 'Grad-CAM on the tumour', 'Localisation L')], saved['references']['location prior'])
draw('Fig4.png', [(ph['auc_h'], bh['auc_h'], 'Detection', 'Height-balanced AUC'), (ph['rho_h'], bh['rho_h'], 'Reliance on the tumour', 'Height-balanced ρ'),
                  (pull, bx['pull'], 'Output on tumour-free slices', 'Correlation with height')])
