import numpy as np, matplotlib.pyplot as plt
from ..operators.radio import precompute_kernels, forward, beam as _beam
from ..sims.sky import three_gaussians
from ..infer.map import solve_map
from ..utils.vis import plot_true, plot_triptych

def _nyquist_safe_uv(uv, n, fov, alpha=0.3, user_scale=None):
    import numpy as _np
    um = float(_np.max(_np.abs(uv))) if len(uv)>0 else 0.0
    limit = float(alpha) * float(n) / float(fov)
    scale = 1.0 if um == 0 else min(1.0, limit / um)
    if user_scale is not None:
        scale *= float(user_scale)
    return uv * scale, scale, limit

def uv_spiral(nspokes=18, turns=6, rmax=120.0, pts_per_spoke=180):
    uv = []
    for s in range(nspokes):
        th0 = 2*np.pi*s/nspokes
        for j in range(pts_per_spoke):
            t = j/(pts_per_spoke-1)
            r = rmax * (0.15 + 0.85*t)
            th = th0 + turns * 2*np.pi * t
            uv.append([r*np.cos(th), r*np.sin(th)])
    return np.asarray(uv, dtype=np.float32)

def pairs_fake_from_uv(uv, Nant=16):
    ang = (np.arctan2(uv[:,1], uv[:,0]) + 2*np.pi)%(2*np.pi)
    a = ((ang/(2*np.pi))*Nant).astype(np.int32) % Nant
    b = (a + 3) % Nant
    return np.stack([a,b],1).astype(np.int32)

def update_gains_antenna(y, m, pairs, g, relax=0.25, pull=0.05):
    P = int(np.max(pairs)+1)
    num = np.zeros(P, dtype=np.complex64)
    den = np.zeros(P, dtype=np.float32)
    for p in range(P):
        mask_a = pairs[:,0]==p
        mask_b = pairs[:,1]==p
        if np.any(mask_a):
            num[p] += np.sum(np.conj(y[mask_a]) * g[pairs[mask_a,1]] * m[mask_a])
            den[p] += np.sum(np.abs(m[mask_a])**2)
        if np.any(mask_b):
            num[p] += np.sum(y[mask_b] * np.conj(g[pairs[mask_b,0]]) * np.conj(m[mask_b]))
            den[p] += np.sum(np.abs(m[mask_b])**2)
    upd = np.where(den>1e-8, num/den, 1.0)
    g_new = (1-relax)*g + relax*upd
    g_new *= np.exp(-1j*np.angle(g_new[0])); g_new /= max(np.abs(g_new[0]),1e-6); g_new[0]=1+0j
    g_new = (1-pull)*g_new + pull*1.0
    return g_new

def main():
    n, fov = 64, 1.0
    uv = uv_spiral()   # ~3240 points
    uv, scale, limit = _nyquist_safe_uv(uv, n, fov, alpha=0.3)
    print(f"[Nyquist] scale={scale:.3f}, limit={limit:.2f}, max|uv| after={np.max(np.abs(uv)):.2f}")
    E = precompute_kernels(n, uv, fov, sign=-1)

    db = _beam(n, uv, fov)
    plt.figure(figsize=(4,4)); plt.imshow(db, origin='lower'); plt.title('dirty beam (safe)'); plt.colorbar(); plt.tight_layout(); plt.savefig('fig_beam_safe.png', dpi=120); plt.close()

    img_true = three_gaussians(n)
    sigma = 0.01
    y = forward(img_true, E, noise_sigma=sigma)

    pairs = pairs_fake_from_uv(uv, Nant=16)
    P = int(np.max(pairs)+1)
    g = np.ones(P, dtype=np.complex64)

    lam, eta0 = 1.5e-4, 2e-6
    for outer in range(4):
        corr = g[pairs[:,0]] * np.conj(g[pairs[:,1]])
        y_corr = y / np.where(np.abs(corr)>1e-6, corr, 1.0)
        x = solve_map(n, E, y_corr, noise_sigma=sigma, lam=lam, eta0=eta0, maxiter=700, tol=5e-4, verbose=False)
        m = forward(x, E, 0.0)
        g = update_gains_antenna(y, m, pairs, g, relax=0.25, pull=0.05)
        corr = g[pairs[:,0]] * np.conj(g[pairs[:,1]])
        chi2 = float(np.sum(np.abs((corr*m - y)/sigma)**2))/len(y)
        print(f"[Antenna SelfCal] outer {outer}: mean|g-1|={np.mean(np.abs(g-1)):.3f}, chi2/dof={chi2:.3f}")

    pred = forward(x, E, 0.0)
    plot_true(img_true, "fig_sky_selfcal_ant.png")
    plot_triptych(img_true, x, x-img_true, "fig_recon_selfcal_ant.png")

    resid = pred - y/np.where(np.abs(corr)>1e-6, corr, 1.0)
    amp = np.abs(resid); rng = np.ptp(amp) if np.ptp(amp)>0 else 1.0
    amp = (amp - amp.min())/rng*30 + 5
    plt.figure(figsize=(4,4)); plt.scatter(uv[:,0], uv[:,1], s=amp); plt.title("|residual| in uv (ant)")
    plt.tight_layout(); plt.savefig("fig_resid_uv_selfcal_ant.png", dpi=120); plt.close()
    print("[radio_selfcal_antenna] done.")

if __name__ == "__main__":
    main()
