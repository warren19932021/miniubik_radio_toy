import numpy as np

def lm_grid(n, fov):
    dth = float(fov) / float(n)
    c = (np.arange(n) - n/2) * dth
    l, m = np.meshgrid(c, c, indexing="xy")
    return l.astype(np.float32), m.astype(np.float32)

def precompute_kernels(n, uv, fov, sign=-1):
    l, m = lm_grid(n, fov)
    lm = np.stack([l.flatten(), m.flatten()], axis=0)  # 2 x Npix
    phase = (uv @ lm).astype(np.float32)               # M x Npix
    ker = np.exp(sign * 2j * np.pi * phase)
    return ker.astype(np.complex64, copy=False)

def forward(x, E, noise_sigma=0.0):
    y = E @ x.astype(np.float32).ravel()
    if noise_sigma and noise_sigma>0:
        y = y + (noise_sigma/np.sqrt(2))*(np.random.randn(*y.shape)+1j*np.random.randn(*y.shape)).astype(np.complex64)
    return y.astype(np.complex64)

def adjoint(wy, E, n):
    x = (E.conj().T @ wy).reshape(n, n)
    return x.real.astype(np.float32)

def beam(n, uv, fov):
    E = precompute_kernels(n, uv, fov, sign=-1)
    y = np.ones(E.shape[0], dtype=np.complex64)
    b = adjoint(y, E, n)
    b = b/np.max(np.abs(b)+1e-12)
    return b

def dirty_image(n, uv, fov, y, w=None):
    E = precompute_kernels(n, uv, fov, sign=-1)
    if w is None: w = np.ones_like(y.real, dtype=np.float32)
    return adjoint(w*y, E, n)
