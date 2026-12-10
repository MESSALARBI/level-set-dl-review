"""
ugls_p2.py - phase-2 update rules inside a gate, built on ugls.py (unchanged).

refine_slice2(img, prob, unc, method, alt=None, margin=12, ...) follows ugls.refine_slice exactly
(same region, crop, gate and output), and changes only the update inside the gate:
  u1  LSMSC, U-Net prior, Otsu statistics (= phase-1 ug_lsmsc)
  u2  LSMSC, U-Net prior, object/background statistics from inside/outside the U-Net mask in the region
  u3  LSMSC on another image (alt, here T2)
  u4  Chan-Vese (scikit-image), result kept inside the gate only
  u5  DRLSE, level set frozen outside the gate
  u6  mean MC probability > threshold inside the gate (no image)
"""
import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter
import ugls


def local_stats(I, M, roi):
    """Statistics of ugls.otsu_stats, but object = U-Net mask, background = rest of the region."""
    obj, bg = I[M & roi], I[(~M) & roi]
    if obj.size < 5 or bg.size < 5:
        return ugls.otsu_stats(I)
    n = obj.size + bg.size
    return dict(t=None, w_lo=bg.size / n, w_hi=obj.size / n, mu_lo=bg.mean(), mu_hi=obj.mean(),
                var_lo=bg.var() + 1e-6, var_hi=obj.var() + 1e-6)


def lsmsc_local(img, init_mask, roi, prior, uncertainty, unc_thresh=0.5, gate_dilate=2, zeta=5.0, kappa=3.0,
                Tp=0.5, lam=2.0, dt=10.0, rho=5.0, sigma=1.5, eps=1.5, n_iter=10, patience=10, object_bright=True):
    """ugls.lsmsc line by line, with local_stats in place of otsu_stats."""
    img = ugls._norm01(img)
    P1 = ugls.posterior_object(img, local_stats(img, init_mask, roi), object_bright, prior)
    A = P1 - Tp
    v = zeta * (1 / (1 + np.exp(-kappa * A)) - 0.5)
    gy, gx = np.gradient(gaussian_filter(img, sigma))
    g = 1 / (1 + (P1 * (1 - P1)) ** 2 * (gx ** 2 + gy ** 2) * 255 ** 2)
    gate = binary_dilation(uncertainty >= unc_thresh, iterations=gate_dilate).astype(float)
    phi, it = ugls.evolve(ugls._init_phi(init_mask, rho), g, v, gate, dt, lam, eps, n_iter, patience)
    return np.where(gate > 0, phi < 0, init_mask)


def drlse_gated(img, init_mask, gate, alfa=0.0, lam=5.0, dt=5.0, rho=2.0, sigma=1.5, eps=1.5, n_iter=50, patience=10):
    """ugls.drlse with the level set frozen outside the gate (ugls.evolve's gate argument)."""
    img = ugls._norm01(img)
    gy, gx = np.gradient(gaussian_filter(img, sigma))
    g = 1 / (1 + (gx ** 2 + gy ** 2) * 255 ** 2)
    phi, it = ugls.evolve(ugls._init_phi(init_mask, rho), g, alfa * np.ones_like(img), gate.astype(float),
                          dt, lam, eps, n_iter, patience)
    return np.where(gate > 0, phi < 0, init_mask)


def refine_slice2(img, prob, unc, method, alt=None, margin=12, unc_thresh=0.5, gate_dilate=2, **kw):
    cnn = prob > 0.5
    if method == 'cnn' or cnn.sum() < 5:
        return cnn
    roi = binary_dilation(cnn, iterations=margin) & (img != 0)        # as ugls.refine_slice (FLAIR brain)
    ys, xs = np.where(roi)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    src = img if alt is None else alt
    I, P, U, M, Rc = src[y0:y1, x0:x1], prob[y0:y1, x0:x1], unc[y0:y1, x0:x1], cnn[y0:y1, x0:x1], roi[y0:y1, x0:x1]
    if min(I.shape) < 8:
        return cnn
    gate = binary_dilation(U >= unc_thresh, iterations=gate_dilate)
    if method in ('u1', 'u3'):
        seg, _ = ugls.lsmsc(I, M, prior=P, uncertainty=U, unc_thresh=unc_thresh, gate_dilate=gate_dilate, **kw)
    elif method == 'u2':
        seg = lsmsc_local(I, M, Rc, P, U, unc_thresh, gate_dilate, **kw)
    elif method == 'u4':
        cv, _ = ugls.chan_vese(I, M, **kw)
        seg = np.where(gate, cv, M)
    elif method == 'u5':
        seg = drlse_gated(I, M, gate, **kw)
    elif method == 'u6':
        seg = np.where(gate, P > kw['threshold'], M)
    else:
        raise ValueError(method)
    out = np.zeros_like(cnn)
    out[y0:y1, x0:x1] = seg & Rc
    return out


def refine_eval2(img, alt, pm, unc, method, params, gt, cnn, eff):
    """One variant on one volume: output metrics and the error decomposition (as phase-1 refine_eval)."""
    import time
    out = np.zeros(pm.shape, bool); t = 0.0; n = 0
    for z in range(pm.shape[2]):
        if pm[..., z].max() <= .5: continue
        t0 = time.perf_counter()
        out[..., z] = refine_slice2(img[..., z], pm[..., z], unc[..., z], method,
                                    alt=None if alt is None else alt[..., z], **params)
        t += time.perf_counter() - t0; n += 1
    err, err2 = cnn != gt, out != gt
    idx = np.argwhere(out | gt)
    if idx.size:
        lo, hi = np.maximum(idx.min(0) - 1, 0), idx.max(0) + 2
        sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    else:
        sl = (slice(None),) * 3
    return dict(changed_outside_gate=int(((out != cnn) & ~eff).sum()), dice=ugls.dice(out, gt), hd95=ugls.hd95(out[sl], gt[sl]),
                fixed=int((err & ~err2).sum()), broken=int((~err & err2).sum()),
                err_in_gate=int((err & eff).sum()), gate_vox=int(eff.sum()), ms_per_slice=1000 * t / max(n, 1))
