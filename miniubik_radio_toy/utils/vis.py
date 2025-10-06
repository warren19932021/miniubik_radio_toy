import numpy as np
import matplotlib.pyplot as plt

def _imshow(ax, img, title, cmap='viridis', vmin=None, vmax=None):
    im = ax.imshow(img, origin='lower', cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title); ax.set_xticks([]); ax.set_yticks([])
    plt.colorbar(im, ax=ax)

def plot_true(img, out):
    fig,ax = plt.subplots(figsize=(4,4))
    _imshow(ax, img, "True")
    fig.tight_layout(); fig.savefig(out, dpi=120); plt.close(fig)

def plot_triptych(true, recon, diff, out):
    fig,ax = plt.subplots(1,3, figsize=(14,4.2))
    _imshow(ax[0], true, "True", vmin=0, vmax=max(1e-6, float(true.max())))
    _imshow(ax[1], recon, "Recon")
    _imshow(ax[2], recon-true, "Recon-True", cmap='coolwarm')
    fig.tight_layout(); fig.savefig(out, dpi=120); plt.close(fig)

def plot_uv(uv, out, title="uv coverage"):
    fig,ax = plt.subplots(figsize=(4.2,4.2))
    ax.scatter(uv[:,0], uv[:,1], s=12)
    ax.set_aspect('equal'); ax.set_title(title)
    fig.tight_layout(); fig.savefig(out, dpi=120); plt.close(fig)
