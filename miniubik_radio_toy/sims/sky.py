import numpy as np
def three_gaussians(n: int) -> np.ndarray:
    x = np.zeros((n,n), dtype=np.float32)
    spots = [(0.70,0.60,0.70,0.020),(0.35,0.45,0.40,0.020),(0.30,0.33,0.35,0.018)]
    xs = np.linspace(0,1,n); X,Y = np.meshgrid(xs,xs, indexing="xy")
    for cx,cy,amp,sig in spots:
        x += amp * np.exp(-((X-cx)**2 + (Y-cy)**2)/(2*sig*sig))
    return x
