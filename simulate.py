import numpy as np
import matplotlib.pyplot as plt

# ======================= settings =======================
# telescope  = "HST"                       # "HST" or "JWST"
telescope  = "JWST"                      # "HST" or "JWST"
psf_source = "own"                     # "own" or "stpsf" (stpsf: JWST only)
psf_source = "stpsf"                     # "own" or "stpsf" (stpsf: JWST only)

if psf_source == "stpsf" and telescope != "JWST":
    raise ValueError("stpsf only models JWST")

# ACS/WFC filters: (centre, width) in nm, from the ACS Instrument Handbook
FILTERS = {
    "F435W":  (429.7, 103.8),
    "F475W":  (476.0, 145.8),
    "F555W":  (534.6, 119.3),
    "F606W":  (590.7, 234.2),
    "F625W":  (631.8, 144.2),
    "F775W":  (776.4, 152.8),
    "F814W":  (833.3, 251.1),
    "F850LP": (944.5, 122.9),
}

def filter_lams(name, n_lambda):
    """Equally spaced wavelengths across a filter, as a top-hat [m]."""
    centre, width = FILTERS[name]
    return np.linspace(centre - width/2, centre + width/2, n_lambda) * 1e-9

RAD2AS = 180/np.pi * 3600               # radians -> arcsec
h, c_light, kB = 6.626e-34, 2.998e8, 1.381e-23

if telescope == "HST":
    pixel      = 0.0396                 # camera pixel [arcsec]
    lams       = filter_lams("F606W", 30)
    full_well  = 65000.0                # [electrons]
    read_noise = 3.0                    # [electrons]
    bleeding   = True                   # CCD: charge spills along columns
    logN_min, logN_max = 6, 8           # every star saturated
else:
    pixel      = 0.031
    lams       = np.linspace(1.755e-6, 2.227e-6, 30)   # F200W [m]
    full_well  = 105750.0
    read_noise = 15.8
    bleeding   = False                  # IR array: a full pixel just stays full
    n_groups   = 10                     # reads during the exposure (up the ramp)
    logN_min, logN_max = 7, 9           # every star saturated (up-the-ramp)

sky     = 20.0                          # sky background [electrons per pixel]
N_tot   = 4096                          # FFT size
dtheta0 = (pixel / 4) / RAD2AS          # one FFT slot = 1/4 of a pixel [rad]
n_keep  = 512                           # FFT slots kept around the star
rng     = np.random.default_rng(0)


# ======================= step 1: pupil =======================
def make_pupil(dx):
    if telescope == "HST":
        size, ss = 2.4, 4
    else:
        size, ss = 6.64, 8              # finer: the 7 mm gaps are thinner than dx

    N = int(np.ceil(size / dx))
    x = (np.arange(N*ss) - N*ss/2 + 0.5) * dx/ss      # grid ss times finer
    X, Y = np.meshgrid(x, x)

    if telescope == "HST":
        rho = np.sqrt(X**2 + Y**2)
        pupil = (rho <= 1.2) & (rho >= 0.396)
        u = (X + Y) / np.sqrt(2)
        v = (X - Y) / np.sqrt(2)
        pupil = pupil & (np.abs(u) > 0.0264/2) & (np.abs(v) > 0.0264/2)
    else:
        F, d = 1.32, 1.32 + 0.007                     # segment size, centre spacing
        pupil = np.zeros(X.shape, dtype=bool)
        for k in range(6):
            a1 = np.deg2rad(30 + 60*k)
            a2 = np.deg2rad(60*k)
            for (xc, yc) in [(d*np.cos(a1), d*np.sin(a1)),
                             (2*d*np.cos(a1), 2*d*np.sin(a1)),
                             (np.sqrt(3)*d*np.cos(a2), np.sqrt(3)*d*np.sin(a2))]:
                x0, y0 = X - xc, Y - yc
                pupil = pupil | ((np.abs(y0) <= F/2) &
                                 (np.abs(np.sqrt(3)/2*x0 + y0/2) <= F/2) &
                                 (np.abs(np.sqrt(3)/2*x0 - y0/2) <= F/2))
        for ang in [90, 240, 300]:                    # struts
            t = np.deg2rad(ang)
            along  =  X*np.cos(t) + Y*np.sin(t)
            across = -X*np.sin(t) + Y*np.cos(t)
            pupil = pupil & ~((along > 0) & (np.abs(across) < 0.116/2))

    return pupil.astype(float).reshape(N, ss, N, ss).mean(axis=(1, 3))


# ======================= steps 2-3: one PSF per colour =======================
def make_psf(lam):
    dx = lam / (N_tot * dtheta0)        # each colour gets its own pupil grid
    pupil = make_pupil(dx)
    N = pupil.shape[0]
    E = np.zeros((N_tot, N_tot))
    E[:N, :N] = pupil
    psf = np.abs(np.fft.fftshift(np.fft.fft2(E)))**2
    psf = psf / psf.sum()
    c = N_tot // 2
    return psf[c - n_keep//2 : c + n_keep//2, c - n_keep//2 : c + n_keep//2]

# Stack
if psf_source == "stpsf":
    import os
    os.environ["STPSF_PATH"] = os.path.expanduser("~/data/stpsf-data")
    import stpsf
    nrc = stpsf.NIRCam()
    nrc.filter = "F200W"
    stack = []
    for lam in lams:
        psf = nrc.calc_psf(monochromatic=lam, fov_pixels=n_keep // 4, oversample=4)
        stack.append(psf["OVERDIST"].data)
    stack = np.array(stack)
else:
    stack = np.array([make_psf(lam) for lam in lams])


# ======================= step 4: the star =======================
def weights(T):
    B = 2*h*c_light**2 / lams**5 / (np.exp(h*c_light / (lams*kB*T)) - 1)
    n = B * lams / (h*c_light)          # energy -> photons
    return n / n.sum()

def star(T):
    w = weights(T)
    img = np.zeros((n_keep, n_keep))
    for k in range(len(lams)):
        img = img + w[k] * stack[k]
    return img


# ======================= step 5: the camera =======================
def bin_pixels(img):
    n = img.shape[0] // 4
    return img.reshape(n, 4, n, 4).sum(axis=(1, 3))

def bleed(e):
    e = e.copy()
    for j in range(e.shape[1]):                       # each column
        col = e[:, j]
        excess = np.sum(np.maximum(col - full_well, 0))
        if excess == 0:
            continue
        i0 = np.argmax(col)
        col = np.minimum(col, full_well)
        k = 0
        while excess > 0 and k < len(col):            # fill outward from the peak
            for i in (i0 + k, i0 - k):
                if 0 <= i < len(col) and excess > 0:
                    add = min(full_well - col[i], excess)
                    col[i] += add
                    excess -= add
            k += 1
        e[:, j] = col
    return e

def observe(img, N_star):
    e = N_star * img + sky                            # electrons
    e = rng.poisson(e).astype(float)                  # photon noise
    if bleeding:                                      # CCD (HST): read once at the end
        e = bleed(e)
        sat = e >= full_well
    else:                                             # IR (JWST): read n_groups times
        sat = e * 2 / n_groups > full_well            # full before the 2nd read: lost
        e[sat] = full_well                            # all others keep their value
    e = e + rng.normal(0, read_noise, e.shape)        # read noise
    return e, sat

# ======================= run =======================
if __name__ == "__main__":
    img   = bin_pixels(star(3050))                       # an M5 star, in camera pixels
    faint, _      = observe(img, 1e5)
    bright, sat   = observe(img, 1e7)
    print(telescope, "saturated pixels at 1e7:", sat.sum())

    half = img.shape[0] / 2 * pixel
    ext = [-half, half, -half, half]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    ax[0].imshow(np.log10(img / img.max() + 1e-12), vmin=-7, vmax=0, cmap="inferno", origin="lower", extent=ext)
    ax[0].set_title(f"{telescope}: M5 star, no noise (log)")
    ax[1].imshow(np.log10(np.maximum(faint, 1)), vmin=0, vmax=5, cmap="inferno", origin="lower", extent=ext)
    ax[1].set_title("N_star = 1e5")
    ax[2].imshow(np.log10(np.maximum(bright, 1)), vmin=0, vmax=5, cmap="inferno", origin="lower", extent=ext)
    ax[2].set_title(f"N_star = 1e7 ({sat.sum()} saturated)")
    for a in ax:
        a.set_xlabel("arcsec")
    plt.tight_layout()
    plt.show()
