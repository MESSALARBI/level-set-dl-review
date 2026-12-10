"""
ugls.py - Level set models for the paper
"Uncertainty-Guided Stochastic Level Set Refinement of Deep Learning Segmentations for Brain Tumor MRI"

  lsmsc()      : original LSMSC (Larbi et al., EEA 2019; PhD thesis ch. 6) and the new UG-LSMSC
                 (CNN pixel-wise prior + uncertainty gate) through the `prior` / `uncertainty` arguments.
  drlse()      : DRLSE baseline (Li et al., IEEE TIP 2010), edge-based.
  chan_vese()  : Chan-Vese baseline (scikit-image implementation).
  refine_slice : runs any method inside a region of interest around the CNN mask.
Convention: phi < 0 inside the contour (object), phi > 0 outside.
"""
import numpy as np
from scipy.ndimage import gaussian_filter, laplace, binary_dilation, distance_transform_edt, binary_erosion
from skimage.filters import threshold_otsu
from skimage.segmentation import chan_vese as _sk_chan_vese

EPS = 1e-10


# ----------------------------------------------------------------- statistics (thesis eqs 6.1-6.5, 6.10-6.12)
def otsu_stats(img):
    t = threshold_otsu(img)
    lo, hi = img[img <= t], img[img > t]
    if lo.size == 0 or hi.size == 0:
        lo = hi = img.ravel()
    return dict(t=t, w_lo=lo.size / img.size, w_hi=hi.size / img.size,
                mu_lo=lo.mean(), mu_hi=hi.mean(), var_lo=lo.var() + 1e-6, var_hi=hi.var() + 1e-6)


def gaussian_pdf(I, mu, var):
    return np.exp(-(I - mu) ** 2 / (2 * var)) / np.sqrt(2 * np.pi * var)


def rayleigh_pdf(I, sigma2):
    I = np.clip(I, 0, None)
    return (I / sigma2) * np.exp(-I ** 2 / (2 * sigma2))


def posterior_object(img, stats, object_bright=True, prior=None):
    """P(O1|I): object ~ Gaussian, background ~ Rayleigh.
    prior=None -> global Otsu weights (LSMSC); prior=array -> CNN pixel-wise prior (UG-LSMSC)."""
    if object_bright:
        mu1, v1, w1, bg_mean, w2 = stats['mu_hi'], stats['var_hi'], stats['w_hi'], stats['mu_lo'], stats['w_lo']
    else:
        mu1, v1, w1, bg_mean, w2 = stats['mu_lo'], stats['var_lo'], stats['w_lo'], stats['mu_hi'], stats['w_hi']
    sigma2_bg = 2 * max(bg_mean, 1e-3) ** 2 / np.pi          # Rayleigh: E[X] = sigma*sqrt(pi/2)
    p1, p2 = gaussian_pdf(img, mu1, v1), rayleigh_pdf(img, sigma2_bg)
    if prior is not None:
        w1 = np.clip(prior, 1e-4, 1 - 1e-4)
        w2 = 1 - w1
    num = p1 * w1
    return num / (num + p2 * w2 + EPS)


# ----------------------------------------------------------------- level set machinery
def dirac(phi, eps=1.5):
    return (1 / (2 * eps)) * (1 + np.cos(np.pi * phi / eps)) * (np.abs(phi) <= eps)


def _div(nx, ny):
    return np.gradient(nx, axis=1) + np.gradient(ny, axis=0)


def _neumann(phi):
    if min(phi.shape) >= 3:
        phi[[0, -1], :] = phi[[2, -3], :]
        phi[:, [0, -1]] = phi[:, [2, -3]]
    return phi


def evolve(phi, g, v, gate, dt=10.0, lam=2.0, eps=1.5, n_iter=200, patience=10):
    """dphi/dt = gate * ( mu*[lap(phi) - div(grad/|grad|)] + lam*delta*div(g grad/|grad|) - v*g*delta )
    v > 0 makes the contour expand (phi<0 inside)."""
    mu = 0.2 / dt
    gvy, gvx = np.gradient(g)
    still, it = 0, 0
    for it in range(1, n_iter + 1):
        phi = _neumann(phi)
        py, px = np.gradient(phi)
        mag = np.sqrt(px ** 2 + py ** 2) + EPS
        nx, ny = px / mag, py / mag
        d = dirac(phi, eps)
        curv = _div(nx, ny)
        reg = laplace(phi) - curv
        edge = d * (gvx * nx + gvy * ny + g * curv)
        area = -v * g * d
        phi_new = phi + dt * gate * (mu * reg + lam * edge + area)   # phi frozen where gate = 0
        changed = np.count_nonzero((phi_new < 0) != (phi < 0))
        phi = phi_new
        still = still + 1 if changed == 0 else 0
        if still >= patience:
            break
    return phi, it


def _norm01(img):
    img = img.astype(float)
    return (img - img.min()) / (img.max() - img.min() + EPS)


def _init_phi(init_mask, rho=5.0):
    return np.where(init_mask, -rho, rho).astype(float)


# ----------------------------------------------------------------- models
def lsmsc(img, init_mask, prior=None, uncertainty=None, unc_thresh=0.005, gate_dilate=2, zeta=15.0, kappa=3.0,
          Tp=0.5, lam=2.0, dt=10.0, rho=5.0, sigma=1.5, eps=1.5, n_iter=200, patience=10, object_bright=True):
    """LSMSC (prior=None, uncertainty=None) or UG-LSMSC.
    uncertainty: MC-dropout variance of the sigmoid output (0..0.25). The level set moves only where
    variance >= unc_thresh (region dilated by gate_dilate pixels); elsewhere the CNN decision is kept."""
    img = _norm01(img)
    P1 = posterior_object(img, otsu_stats(img), object_bright, prior)
    A = P1 - Tp                                                  # adaptive direction (6.8)
    v = zeta * (1 / (1 + np.exp(-kappa * A)) - 0.5)              # nonlinear velocity (6.7)
    gy, gx = np.gradient(gaussian_filter(img, sigma))
    g = 1 / (1 + (P1 * (1 - P1)) ** 2 * (gx ** 2 + gy ** 2) * 255 ** 2)   # stopping function (6.6)
    if uncertainty is None:
        gate = np.ones_like(img)
    else:
        gate = binary_dilation(uncertainty >= unc_thresh, iterations=gate_dilate).astype(float)
    phi, it = evolve(_init_phi(init_mask, rho), g, v, gate, dt, lam, eps, n_iter, patience)
    return np.where(gate > 0, phi < 0, init_mask), it            # CNN decision kept outside the gate


def drlse(img, init_mask, alfa=0.0, lam=5.0, dt=5.0, rho=2.0, sigma=1.5, eps=1.5, n_iter=200, patience=10):
    """DRLSE (Li et al. 2010). alfa > 0 expands, alfa < 0 shrinks (our sign convention)."""
    img = _norm01(img)
    gy, gx = np.gradient(gaussian_filter(img, sigma))
    g = 1 / (1 + (gx ** 2 + gy ** 2) * 255 ** 2)
    phi, it = evolve(_init_phi(init_mask, rho), g, alfa * np.ones_like(img), np.ones_like(img),
                     dt, lam, eps, n_iter, patience)
    return phi < 0, it


def chan_vese(img, init_mask, mu=0.25, n_iter=200):
    img = _norm01(img)
    init = np.where(init_mask, 1.0, -1.0)                      # scikit-image: positive inside
    seg = _sk_chan_vese(img, mu=mu, max_num_iter=n_iter, init_level_set=init)
    if seg[init_mask].mean() < 0.5:                             # keep the phase that overlaps the CNN mask
        seg = ~seg
    return seg, n_iter


# ----------------------------------------------------------------- ROI wrapper
def refine_slice(img, prob, unc, method, margin=12, **kw):
    """img: 2-D intensity (e.g. FLAIR); prob: CNN probability; unc: MC-dropout variance.
    method in {'cnn','drlse','chan_vese','lsmsc','ug_prior','ug_gate','ug_lsmsc'}"""
    cnn = prob > 0.5
    if method == 'cnn' or cnn.sum() < 5:
        return cnn
    roi = binary_dilation(cnn, iterations=margin) & (img != 0)   # stay inside the brain
    ys, xs = np.where(roi)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    I, P, U, M = img[y0:y1, x0:x1], prob[y0:y1, x0:x1], unc[y0:y1, x0:x1], cnn[y0:y1, x0:x1]
    if min(I.shape) < 8:
        return cnn
    if method == 'drlse':
        seg, _ = drlse(I, M, **kw)
    elif method == 'chan_vese':
        seg, _ = chan_vese(I, M, **kw)
    elif method == 'lsmsc':
        seg, _ = lsmsc(I, M, **kw)
    elif method == 'ug_prior':                                   # ablation: CNN prior, no gate
        seg, _ = lsmsc(I, M, prior=P, **kw)
    elif method == 'ug_gate':                                    # ablation: gate, Otsu priors
        seg, _ = lsmsc(I, M, uncertainty=U, **kw)
    elif method == 'ug_lsmsc':                                   # full method
        seg, _ = lsmsc(I, M, prior=P, uncertainty=U, **kw)
    else:
        raise ValueError(method)
    out = np.zeros_like(cnn)
    out[y0:y1, x0:x1] = seg & roi[y0:y1, x0:x1]
    return out


# ----------------------------------------------------------------- metrics
def dice(a, b):
    a, b = a.astype(bool), b.astype(bool)
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else 2 * np.logical_and(a, b).sum() / s


def hd95(a, b, spacing=(1.0, 1.0, 1.0)):
    """95th-percentile symmetric Hausdorff distance (mm). BraTS convention: both empty -> 0, one empty -> 373.13."""
    a, b = a.astype(bool), b.astype(bool)
    if a.sum() == 0 and b.sum() == 0:
        return 0.0
    if a.sum() == 0 or b.sum() == 0:
        return 373.13
    sa = a & ~binary_erosion(a)
    sb = b & ~binary_erosion(b)
    da = distance_transform_edt(~sb, sampling=spacing)[sa]
    db = distance_transform_edt(~sa, sampling=spacing)[sb]
    return float(np.percentile(np.concatenate([da, db]), 95))
