# miniubik_radio_toy

A compact, **Nyquist-safe** radio-interferometry toy that mirrors the UBIK workflow:

**digital twin (NUDFT)** → **Gaussian likelihood** → **MAP with smoothness prior** → **antenna-based self-calibration**.

This repository is a lightweight, didactic demo for the “radio telescopes into UBIK” PhD topic.  
It simulates uv sampling, generates visibilities, and reconstructs a small sky image with optional antenna-based self-cal.

---

## Installation

```bash
python -m pip install -e .
```

Python ≥ 3.8, NumPy ≥ 1.24, Matplotlib ≥ 3.6.

---

## How to run

```bash
# MAP (no self-cal)
python -m miniubik_radio_toy.demos.radio_map
# or
radio-map

# Antenna-based self-cal (recommended)
python -m miniubik_radio_toy.demos.radio_selfcal_antenna
# or
radio-selfcal-antenna
```

Each demo prints a line like  
`[Nyquist] scale=..., limit=..., max|uv| after=...`  
showing the automatic Nyquist down-scaling that prevents aliasing.

---

## Output figures

> The self‑cal run adds its own recon/residual, while `fig_vis.png` and `fig_beam_safe.png` are shared.

1. **`fig_vis.png`** — uv coverage (frequency‑plane sampling by the interferometer).
2. **`fig_beam_safe.png`** — “dirty beam” (PSF) after Nyquist safety scaling.
3. **`fig_sky.png`** — ground‑truth sky used in the simulation (MAP case).
4. **`fig_recon.png`** — three panels: True | Recon | Recon–True for the MAP‑only run.
5. **`fig_resid_uv.png`** — bubble plot of \|residual\| in uv for the MAP‑only run (larger bubbles → larger residuals).
6. **`fig_recon_selfcal_ant.png`** — same three panels but **after antenna‑based self‑calibration**.
7. **`fig_resid_uv_selfcal_ant.png`** — bubble plot of \|residual\| in uv **after antenna self‑cal**.

