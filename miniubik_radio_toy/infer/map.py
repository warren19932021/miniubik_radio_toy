import numpy as np
from ..operators.radio import forward, adjoint

def laplacian(img):
    g = -4*img.copy()
    g[:-1,:] += img[1:,:]; g[1:,:] += img[:-1,:]
    g[:,:-1] += img[:,1:]; g[:,1:] += img[:,:-1]   # ← fixed broadcasting
    return g

def biharmonic(img):
    return laplacian(laplacian(img))

def _A_apply(x, n, E, W, lam, eta0):
    fx = forward(x, E, noise_sigma=0.0)
    from ..operators.radio import adjoint
    term_data  = adjoint(W * fx, E, n)
    term_prior = lam * biharmonic(x)
    if eta0 != 0.0:
        term_prior = term_prior + eta0 * x
    return term_data + term_prior

def _cg(n, E, y, W, lam=1e-4, eta0=0.0, maxiter=700, tol=5e-4, verbose=True):
    from ..operators.radio import adjoint
    b = adjoint(W * y, E, n)
    x = np.zeros((n,n), dtype=np.float32)
    r = b - _A_apply(x, n, E, W, lam, eta0)
    p = r.copy()
    rsold = float(np.vdot(r, r).real)
    if verbose: print(f"[MAP] iter 0 |r|={np.sqrt(rsold):.3e}")
    for it in range(1, maxiter+1):
        Ap = _A_apply(p, n, E, W, lam, eta0)
        denom = max(float(np.vdot(p, Ap).real), 1e-20)
        alpha = rsold / denom
        x = x + alpha * p
        r = r - alpha * Ap
        rsnew = float(np.vdot(r, r).real)
        if verbose and (it % 100 == 0 or it <= 3):
            print(f"[MAP] iter {it:4d} |r|={np.sqrt(rsnew):.3e}")
        if rsnew < (tol*tol)*rsold:
            if verbose: print(f"[MAP] converged at {it}, |r|={np.sqrt(rsnew):.3e}")
            break
        p = r + (rsnew/rsold) * p
        rsold = rsnew
    return x

def solve_map(n, E, y, noise_sigma=0.0, lam=1e-4, eta0=0.0, maxiter=700, tol=5e-4, verbose=False):
    if np.isscalar(noise_sigma):
        W = np.ones_like(y.real, dtype=np.float32) if noise_sigma==0 else np.full_like(y.real, 1.0/np.float32(noise_sigma**2))
    else:
        W = (1.0/np.asarray(noise_sigma, dtype=np.float32)**2).astype(np.float32, copy=False)
    return _cg(n, E, y, W, lam=lam, eta0=eta0, maxiter=maxiter, tol=tol, verbose=verbose)
