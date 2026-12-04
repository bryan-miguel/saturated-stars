import numpy as np
import matplotlib.pyplot as plt
from simulate import star, bin_pixels, observe, telescope, pixel, logN_min, logN_max, psf_source

rng = np.random.default_rng(1)
n_stars = 2000                                  # how many images to make


# ---- step 1: one random star ----
def make_one():
    logT   = rng.uniform(np.log10(3000), np.log10(42000))   # the label
    logN   = rng.uniform(logN_min, logN_max)                # brightness: always saturated
    dy, dx = rng.integers(0, 4, size=2)                     # sub-pixel shift

    fine = star(10**logT)
    fine = np.roll(fine, (dy, dx), axis=(0, 1))
    img  = bin_pixels(fine)
    e, sat = observe(img, 10**logN)
    return e, sat, logT, logN, dy, dx


# ---- step 2: many stars, kept in lists ----
images, masks, logTs, logNs, shifts = [], [], [], [], []
for i in range(n_stars):
    e, sat, logT, logN, dy, dx = make_one()
    images.append(e)
    masks.append(sat)
    logTs.append(logT)
    logNs.append(logN)
    shifts.append((dy, dx))
    if (i + 1) % 500 == 0:
        print(i + 1, "stars done")

# lists -> arrays
images = np.array(images, dtype=np.float32)     # (n_stars, 128, 128)
masks  = np.array(masks)                        # (n_stars, 128, 128), True = saturated
logTs  = np.array(logTs)
logNs  = np.array(logNs)
shifts = np.array(shifts)

# ---- save everything in one file ----
np.savez_compressed(f"dataset_{telescope}_{psf_source}.npz",
                    images=images, masks=masks,
                    logT=logTs, logN=logNs, shift=shifts)
print("saved", images.shape, "to", f"dataset_{telescope}_{psf_source}.npz")


# ---- check: look at 8 of them ----
half = images.shape[1] / 2 * pixel
ext = [-half, half, -half, half]
fig, ax = plt.subplots(2, 4, figsize=(16, 8))
for a, i in zip(ax.ravel(), range(8)):
    a.imshow(np.log10(np.maximum(images[i], 1)), vmin=0, vmax=5,
             cmap="inferno", origin="lower", extent=ext)
    a.set_title(f"T = {10**logTs[i]:.0f} K, N = {10**logNs[i]:.1e}\n"
                f"{masks[i].sum()} saturated")
plt.tight_layout()
plt.show()

# ---- check: the draws cover their ranges evenly ----
fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
ax[0].hist(logTs, bins=20); ax[0].set_xlabel("log10 T")
ax[1].hist(logNs, bins=20); ax[1].set_xlabel("log10 N_star")
plt.tight_layout()
plt.show()
