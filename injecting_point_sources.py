import numpy as np
import os
import h5py
from tqdm import tqdm
import matplotlib.pyplot as plt
from astropy.table import Table
from datasets import load_from_disk

from astropy.io import fits
from astropy.wcs import WCS
from astropy.coordinates import SkyCoord
import astropy.units as u

from functools import lru_cache


mock_star_hdf5_files = ["/pscratch/sd/k/kendrick/astroclip_root/datasets/mock_stars_cutouts/train/healpix=1709/001-of-001.hdf5",\
                        "/pscratch/sd/k/kendrick/astroclip_root/datasets/mock_stars_cutouts/train/healpix=1703/001-of-001.hdf5",\
                        "/pscratch/sd/k/kendrick/astroclip_root/datasets/mock_stars_cutouts/train/healpix=1702/001-of-001.hdf5",
                        "/pscratch/sd/k/kendrick/astroclip_root/datasets/mock_stars_cutouts/valid/healpix=1709/001-of-001.hdf5",\
                        "/pscratch/sd/k/kendrick/astroclip_root/datasets/mock_stars_cutouts/valid/healpix=1703/001-of-001.hdf5",\
                        "/pscratch/sd/k/kendrick/astroclip_root/datasets/mock_stars_cutouts/valid/healpix=1702/001-of-001.hdf5"]


coadd_dir = '/global/cfs/cdirs/cosmo/data/legacysurvey/dr10/south/coadd'

ARCSEC_PER_PIXEL = 0.262 
bands = np.array(['g', 'r', 'i', 'z'])
grz_band_indices = [0,1,3]
psf_size = 31

def gaussian_psf_kernel_from_fwhm(fwhm_arcsec, size=31, subpix=(0.0, 0.0)):
    """
    Returns a (size,size) kernel normalized to sum=1.
    subpix = (dy, dx) fractional pixel offsets in [-0.5, 0.5).
    """
    fwhm_pix = fwhm_arcsec / ARCSEC_PER_PIXEL
    sigma = fwhm_pix / (2.0 * np.sqrt(2.0 * np.log(2.0)))

    half = size // 2
    y, x = np.mgrid[-half:half+1, -half:half+1]
    dy, dx = subpix
    k = np.exp(-0.5 * ((x - dx)**2 + (y - dy)**2) / sigma**2)
    k = np.maximum(k, 0.0)
    k /= k.sum()
    return k.astype(np.float32)

def mag_to_flux_nMgy(mag_ab):
    return 10**((22.5 - mag_ab)/2.5)

def flux_to_mag(flux):
    return 22.5 - 2.5*np.log10(flux)

def inject_at_pixel(img2d, kernel, center_yx, flux):
    """Adds flux*kernel at integer-rounded center_yx; returns False if too close to edge."""
    H, W = img2d.shape
    kh, kw = kernel.shape
    hy, hx = kh//2, kw//2
    yc, xc = map(int, np.round(center_yx))
    ys, ye = yc - hy, yc + hy + 1
    xs, xe = xc - hx, xc + hx + 1
    if ys < 0 or xs < 0 or ye > H or xe > W:
        return False
    img2d[ys:ye, xs:xe] += flux * kernel
    return True

@lru_cache(maxsize=256)
def _load_psf_map(brick, band, coadd_dir):
    psf_file = os.path.join(coadd_dir, brick[:3], brick,
                            f"legacysurvey-{brick}-psfsize-{band}.fits.fz")
    if not os.path.exists(psf_file):
        return None, None
    with fits.open(psf_file, memmap=True) as hdul:
        wcs = WCS(hdul[1].header)
        # memmap=True keeps data on disk; we copy header/WCS but return the memmapped array
        data = hdul[1].data
    return wcs, data  # data is a memmapped numpy array

def get_psfsizes_for_points(ra_list, dec_list, bricknames, bands, coadd_dir):
    """
    Vectorized PSF size lookup.
    Inputs:
      ra_list, dec_list, bricknames: 1D arrays of equal length
      bands: list like ['g','r','z']
    Returns:
      { band: np.ndarray of shape (N,), np.nan where unavailable }
    """
    ra = np.asarray(ra_list, dtype=float)
    dec = np.asarray(dec_list, dtype=float)
    bricks_raw = np.asarray(bricknames)

    if not (ra.shape == dec.shape == bricks_raw.shape):
        raise ValueError("ra_list, dec_list, bricknames must have same shape")

    # normalize bricknames to str
    bricks = np.array([b.decode('utf-8') if isinstance(b, (bytes, np.bytes_)) else str(b)
                       for b in bricks_raw])
    unique_bricks = np.unique(bricks)

    out = {b: np.full(ra.shape, np.nan, dtype=float) for b in bands}

    for band in bands:
        for brick in unique_bricks:
            # load once per (brick, band)
            wcs, psf_map = _load_psf_map(brick, band, coadd_dir)
            if wcs is None:
                continue

            # indices in this brick
            sel = (bricks == brick)
            if not np.any(sel):
                continue

            sc = SkyCoord(ra=ra[sel]*u.deg, dec=dec[sel]*u.deg)
            x, y = wcs.world_to_pixel(sc)  # vectorized

            # Nearest-neighbor indices
            ix = np.rint(x).astype(int)
            iy = np.rint(y).astype(int)

            h, w = psf_map.shape
            good = (ix >= 0) & (iy >= 0) & (ix < w) & (iy < h)

            vals = np.full(ix.shape, np.nan, dtype=float)
            # Only index valid positions: no out-of-bounds possible
            if np.any(good):
                vals[good] = psf_map[iy[good], ix[good]]

            out[band][sel] = vals  # write back aligned to original order

    return out

def center_crop(arr, size):
    """
    Center-crop a square of side `size` from arr.
    - arr: 2D (H,W) or 3D (B,H,W)
    - size: int (PSF stamp size; typically odd like 31 or 41)
    Returns: cropped array with shape:
      - (size, size) for 2D
      - (B, size, size) for 3D
    """
    if arr.ndim == 2:
        H, W = arr.shape
        B = None
    elif arr.ndim == 3:
        B, H, W = arr.shape
    else:
        raise ValueError("arr must be 2D or 3D")

    if size > H or size > W:
        raise ValueError(f"size={size} larger than cutout ({H}x{W})")

    # Define the center pixel (integer index). For even H/W, this picks the
    # "upper-left" of the four central pixels (common, reproducible choice).
    yc = H // 2
    xc = W // 2

    half = size // 2
    ys = yc - half
    xs = xc - half
    ye = ys + size
    xe = xs + size

    if arr.ndim == 2:
        return arr[ys:ye, xs:xe]
    else:
        return arr[:, ys:ye, xs:xe]

def update_h5_with_injections(
    h5_path: str,
    bands: list,
    grz_band_indices: list,
    star_fluxes: dict,
    psfsize_map: dict,
    psf_size: int = 41,
    injection_xy: tuple = (80, 80),
    chunk_size: int = 10_000,
    seed: int = 42,
    add_source_poisson_noise: bool = False,
    noise_scale_alpha: float = 1.0,
):
    import numpy as np, h5py

    rng = np.random.default_rng(seed)  # one RNG per call

    target = "image_array"
    backup = f"{target}_blank"
    tmp    = f"{target}__tmpwrite"

    gmag_name, gmag_backup, gmag_tmp = "gmag", "gmag__backup", "gmag__tmpwrite"
    rmag_name, rmag_backup, rmag_tmp = "rmag", "rmag__backup", "rmag__tmpwrite"
    zmag_name, zmag_backup, zmag_tmp = "zmag", "zmag__backup", "zmag__tmpwrite"

    # normalize keys to lowercase views
    star_fluxes_lc = {k.lower(): np.asarray(v) for k, v in star_fluxes.items()}
    psfsize_map_lc = {k.lower(): np.asarray(v) for k, v in psfsize_map.items()}

    needed_flux_keys = set([bands[i].lower() for i in grz_band_indices])
    missing = [k for k in needed_flux_keys if k not in star_fluxes_lc]
    if missing:
        raise KeyError(f"star_fluxes missing bands: {missing}")
    missing_psf = [k for k in needed_flux_keys if k not in psfsize_map_lc]
    if missing_psf:
        raise KeyError(f"psfsize_map missing bands: {missing_psf}")

    with h5py.File(h5_path, "r+") as f:
        if target not in f:
            raise KeyError(f"'{target}' dataset not found in {h5_path}")

        dset = f[target]
        N = dset.shape[0]
        img_ndim = dset.ndim
        if img_ndim == 4:
            _, C, H, W = dset.shape
        elif img_ndim == 3:
            _, H, W = dset.shape
            C = 1
            # sanity: single-channel implies only one index
            if not all(bi == 0 for bi in grz_band_indices):
                raise ValueError("image_array is single-channel; grz_band_indices must be [0].")
        else:
            raise ValueError(f"image_array must be (N,C,H,W) or (N,H,W); got {dset.shape}")

        # keep chunking/compression
        create_kwargs = {}
        if dset.chunks is not None:
            create_kwargs["chunks"] = dset.chunks
        for k in ("compression", "compression_opts", "shuffle", "fletcher32"):
            v = getattr(dset, k, None)
            if v is not None:
                create_kwargs[k] = v

        # tmp image dataset
        if tmp in f: del f[tmp]
        out = f.create_dataset(tmp, shape=dset.shape, dtype=dset.dtype, **create_kwargs)
        for k, v in dset.attrs.items():
            out.attrs[k] = v

        # tmp mag vectors
        for name in (gmag_tmp, rmag_tmp, zmag_tmp):
            if name in f: del f[name]
        out_gmag = f.create_dataset(gmag_tmp, shape=(N,), dtype="f4")
        out_rmag = f.create_dataset(rmag_tmp, shape=(N,), dtype="f4")
        out_zmag = f.create_dataset(zmag_tmp, shape=(N,), dtype="f4")

        # stream in chunks
        for start in range(0, N, chunk_size):
            stop = min(start + chunk_size, N)
            sl = slice(start, stop)

            img_chunk = dset[sl].astype(dset.dtype, copy=True)
            # fill with NaN by default
            gmag_chunk = np.full(stop - start, np.nan, dtype=np.float32)
            rmag_chunk = np.full(stop - start, np.nan, dtype=np.float32)
            zmag_chunk = np.full(stop - start, np.nan, dtype=np.float32)

            psfsize_map_chunk = {b: psfsize_map_lc[b][sl] for b in needed_flux_keys}
            star_fluxes_chunk = {b: star_fluxes_lc[b][sl] for b in needed_flux_keys}

            partial_path = "/".join(h5_path.strip("/").split("/")[-4:])
            for j in tqdm(range(stop - start), desc=f"Processing Chunk {start // chunk_size} of file: {partial_path}"):
                # per-row flags so each band’s mag is written once
                wrote_gmag = False
                wrote_rmag = False
                wrote_zmag = False

                for band_idx in grz_band_indices:
                    band_lc = bands[band_idx].lower()
                    flux = float(star_fluxes_chunk[band_lc][j])
                    fwhm_arcsec = float(psfsize_map_chunk[band_lc][j])

                    k = gaussian_psf_kernel_from_fwhm(fwhm_arcsec, size=psf_size)

                    if add_source_poisson_noise:
                        stamp = flux * k
                        sigma = np.sqrt(np.maximum(stamp, 0.0)) * noise_scale_alpha
                        stamp += rng.normal(0.0, 1.0, stamp.shape) * sigma
                        k_use = stamp / max(flux, 1e-30)
                    else:
                        k_use = k

                    if img_ndim == 4:
                        inject_at_pixel(img_chunk[j, band_idx], k_use, injection_xy, flux)
                    else:
                        # single-channel
                        inject_at_pixel(img_chunk[j], k_use, injection_xy, flux)

                    # write mags per band (AB mags from nanomaggies)
                    if band_lc == "g" and not wrote_gmag:
                        gmag_chunk[j] = flux_to_mag(flux); wrote_gmag = True
                    elif band_lc == "r" and not wrote_rmag:
                        rmag_chunk[j] = flux_to_mag(flux); wrote_rmag = True
                    elif band_lc == "z" and not wrote_zmag:
                        zmag_chunk[j] = flux_to_mag(flux); wrote_zmag = True

            out[sl] = img_chunk
            out_gmag[sl] = gmag_chunk
            out_rmag[sl] = rmag_chunk
            out_zmag[sl] = zmag_chunk

        # atomic-ish swap with backups
        if backup in f: del f[backup]
        f.move(target, backup)
        f.move(tmp, target)

        if gmag_name in f:
            if "gmag__backup" in f: del f["gmag__backup"]
            f.move(gmag_name, gmag_backup)
        f.move(gmag_tmp, gmag_name)

        if rmag_name in f:
            if "rmag__backup" in f: del f["rmag__backup"]
            f.move(rmag_name, rmag_backup)
        f.move(rmag_tmp, rmag_name)

        if zmag_name in f:
            if "zmag__backup" in f: del f["zmag__backup"]
            f.move(zmag_name, zmag_backup)
        f.move(zmag_tmp, zmag_name)

    return True

def main():
    mock_stars = np.load("/pscratch/sd/k/kendrick/data/mock_sphx_plus_decals_obs_001702_v2.npz")

    uJy_to_nMgy = 1 / 3.631

    star_fluxes_arr = mock_stars['ext_fluxes_obs']
    star_fluxes_arr = star_fluxes_arr[np.all(star_fluxes_arr > 0, axis=1)]

    star_fluxes = {
        'g':star_fluxes_arr[:,0] * uJy_to_nMgy,
        'r':star_fluxes_arr[:,1] * uJy_to_nMgy,
        'z':star_fluxes_arr[:,2] * uJy_to_nMgy
    }

    rng = np.random.default_rng(123)
    n_stars = len(star_fluxes['g'])
    perm = rng.permutation(n_stars)
    i_pos = 0
    universe = np.arange(n_stars, dtype=int)

    for file in mock_star_hdf5_files:
        with h5py.File(file, "r") as data:
            n = len(data['ra'])
            if n == 0:
                continue

            remaining = len(perm) - i_pos

            if remaining >= n:
                idx = perm[i_pos : i_pos + n]
                i_pos += n
            else:
                idx_unique = perm[i_pos:]                   
                shortfall = n - remaining

                if remaining > 0:
                    available = np.setdiff1d(universe, idx_unique, assume_unique=True)
                else:
                    available = universe

                if available.size >= shortfall:
                    idx_extra = rng.choice(available, size=shortfall, replace=False)
                else:
                    idx_extra = rng.integers(0, n_stars, size=shortfall)

                idx = np.concatenate([idx_unique, idx_extra]).astype(int, copy=False)
                i_pos = len(perm)

            ra = data['ra'][:n]
            dec = data['dec'][:n]
            bricknames = data['BRICKNAME'][:n]

        psfsize_map = get_psfsizes_for_points(ra, dec, bricknames, bands=bands[grz_band_indices], coadd_dir=coadd_dir)

        # Build per-band flux arrays using the chosen idx for this file
        star_fluxes_subset = {band: np.asarray(star_fluxes[band])[idx] for band in bands[grz_band_indices]}

        update_h5_with_injections(
            h5_path=file,
            bands=bands,
            grz_band_indices=grz_band_indices,
            star_fluxes=star_fluxes_subset,
            psfsize_map=psfsize_map,
            psf_size=psf_size,
            injection_xy=(80, 80),
            chunk_size=10000,
        )
if __name__ == "__main__":
    main()