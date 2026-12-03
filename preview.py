import numpy as np
import matplotlib.pyplot as plt

pixel = 0.0396                                  # HST pixel [arcsec], for the axes

d = np.load("dataset_HST.npz")
images, masks = d["images"], d["masks"]
logT, logN    = d["logT"], d["logN"]
print("stars in file:", len(logT))

half = images.shape[1] / 2 * pixel
ext  = [-half, half, -half, half]


# ---- preview 1: one star, image + saturation mask ----
def show(i):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.5))
    ax[0].imshow(np.log10(np.maximum(images[i], 1)), vmin=0, vmax=5,
                 cmap="inferno", origin="lower", extent=ext)
    ax[0].set_title(f"star {i}: T = {10**logT[i]:.0f} K, N = {10**logN[i]:.1e}")
    ax[1].imshow(masks[i], cmap="gray", origin="lower", extent=ext)
    ax[1].set_title(f"saturated pixels: {masks[i].sum()}")
    for a in ax:
        a.set_xlabel("arcsec")
    plt.tight_layout()
    plt.show()

show(5)


# ---- preview 2: a grid, sorted from coolest to hottest ----
order = np.argsort(logT)                        # star numbers, coolest first
pick  = order[np.linspace(0, len(order) - 1, 12).astype(int)]

fig, ax = plt.subplots(3, 4, figsize=(16, 12))
for a, i in zip(ax.ravel(), pick):
    a.imshow(np.log10(np.maximum(images[i], 1)), vmin=0, vmax=5,
             cmap="inferno", origin="lower", extent=ext)
    a.set_title(f"#{i}: T = {10**logT[i]:.0f} K, N = {10**logN[i]:.1e}")
    a.set_xticks([]); a.set_yticks([])
plt.tight_layout()
plt.show()
