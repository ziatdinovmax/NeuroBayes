"""
Build benchmarks/data/plasmonic_eels.npz from the plasmonic nanoparticle
STEM-EELS dataset (HAADF image + co-registered low-loss spectrum image).

Source: https://www.dropbox.com/s/1tguc2zraiyxg7h/Plasmonic_EELS_FITO0_edgehole_01.npy
(a pickled dict: 'image' (62, 75), 'spectrum image' (62, 75, 1496),
'energy axis' (1496,) in eV, 'scale'). Data acquired by K. Roccapriore; see
"Physics discovery in nanoplasmonic systems via autonomous experiments in
scanning transmission electron microscopy", arXiv:2108.03290. Used with the
authors' permission; attribution is in benchmarks/data/NOTICE.

The derivation follows the atomai/gpax DKL plasmon notebooks
(atomai_dkl_plasmons.ipynb, gpax_viDKL_plasmons.ipynb) without depending on
atomai:
  - a WINDOW x WINDOW HAADF patch around each pixel where the patch fits;
  - that pixel's spectrum, average-pooled over blocks of POOL energy channels;
  - global min-max normalization of patches and of spectra;
  - target: prominence of the first peak found by
    scipy.signal.find_peaks(spectrum, width=5); pixels without a peak are skipped.

Usage (the source file is a pickle: only load files you trust):
    python benchmarks/data/make_plasmonic.py /path/to/Plasmonic_EELS_FITO0_edgehole_01.npy
"""
import os
import sys

import numpy as np
from scipy.signal import find_peaks

WINDOW = 12
POOL = 16
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plasmonic_eels.npz")


def derive(img, specim, energy):
    h, w = img.shape
    half = WINDOW // 2
    n_ch = specim.shape[-1] // POOL
    pooled = specim[..., :n_ch * POOL].reshape(h, w, n_ch, POOL).mean(-1)
    pooled_energy = energy[:n_ch * POOL].reshape(n_ch, POOL).mean(-1)

    coords, patches, spectra = [], [], []
    for r in range(h - WINDOW + 1):
        for c in range(w - WINDOW + 1):
            coords.append((r + half, c + half))                 # pixel at the patch centre
            patches.append(img[r:r + WINDOW, c:c + WINDOW])
            spectra.append(pooled[r + half, c + half])
    coords, patches, spectra = np.array(coords), np.array(patches), np.array(spectra)

    def norm(x):
        return (x - x.min()) / np.ptp(x)
    patches, spectra = norm(patches), norm(spectra)

    keep, prominence, peak_energy = [], [], []
    for i, s in enumerate(spectra):
        pos, props = find_peaks(s, width=5)
        if len(pos):
            keep.append(i)
            prominence.append(props["prominences"][0])
            peak_energy.append(pooled_energy[pos[0]])
    keep = np.array(keep)
    return dict(
        coords=coords[keep].astype(np.int16),                    # (row, col) in the 62x75 scan
        patches=patches[keep].astype(np.float16),                # (N, WINDOW, WINDOW)
        prominence=np.array(prominence, np.float32),             # benchmark target
        peak_energy=np.array(peak_energy, np.float32),           # eV, for reference
        image_shape=np.array(img.shape, np.int16),
    )


def main(path):
    d = np.load(path, allow_pickle=True)
    d = d.item() if d.dtype == object and d.shape == () else d
    out = derive(np.asarray(d["image"], np.float64), np.asarray(d["spectrum image"], np.float64),
                 np.asarray(d["energy axis"], np.float64))
    np.savez_compressed(OUT, **out)
    print(f"wrote {OUT}: {len(out['prominence'])} samples, "
          f"{os.path.getsize(OUT) / 1e6:.2f} MB")


if __name__ == "__main__":
    main(sys.argv[1])
