# Diffraction-Pattern-Based Machine Learning Classification of Saturated Stars in Telescope Images


## Files
- `psf_sim.ipynb`: step-by-step explanation of the simulation (pupil, PSF, star, camera)
- `psf_sim_stpsf.ipynb`: simulation of JWST images with stpsf package
- `simulate.py`: the simulation functions, for HST (ACS/WFC, F606W) or JWST (NIRCam, F200W)
- `make_dataset.py`: generates saturated star images with random temperature, brightness and sub-pixel position
- `preview.py`: displays images from a generated dataset

## Running
Set `telescope = "HST"` or `"JWST"` at the top of `simulate.py`, then run:
    python make_dataset.py
This writes `dataset_HST.npz` (not stored in the repository; it is regenerated identically from the fixed random seeds).

## Status
- [x] Optical simulation (HST and JWST)
- [x] Saturated training set
- [ ] Features
- [ ] Regression on log10 T
