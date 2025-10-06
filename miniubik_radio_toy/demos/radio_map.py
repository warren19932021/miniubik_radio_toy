import numpy as np, matplotlib.pyplot as plt
from ..operators.radio import precompute_kernels, forward, beam as _beam
from ..sims.sky import three_gaussians
from ..infer.map import solve_map
from ..utils.vis import plot_true, plot_triptych, plot_uv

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

def main():
    n, fov = 64, 1.0
    img_true = three_gaussians(n)
    uv = uv_spiral()   # ~3240 points
    uv, scale, limit = _nyquist_safe_uv(uv, n, fov, alpha=0.3)
    print(f"[Nyquist] scale={scale:.3f}, limit={limit:.2f}, max|uv| after={np.max(np.abs(uv)):.2f}")
    plot_uv(uv, "fig_vis.png")

    E = precompute_kernels(n, uv, fov, sign=-1)
    db = _beam(n, uv, fov)
    plt.figure(figsize=(4,4)); plt.imshow(db, origin='lower'); plt.title('dirty beam (safe)'); plt.colorbar(); plt.tight_layout(); plt.savefig('fig_beam_safe.png', dpi=120); plt.close()

    sigma = 0.01
    vis = forward(img_true, E, noise_sigma=sigma)
    x = solve_map(n, E, vis, noise_sigma=sigma, lam=1e-4, eta0=2e-6, maxiter=700, tol=5e-4, verbose=False)

    plot_true(img_true, "fig_sky.png")
    plot_triptych(img_true, x, x-img_true, "fig_recon.png")
    print("[radio_map] done.")

if __name__ == "__main__":
    main()
