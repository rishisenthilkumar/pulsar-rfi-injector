"""A small synthetic archive to try the injector on without any data of your own."""
from __future__ import annotations

import numpy as np

KDM = 4.148808e3


def demo_archive(nsub=32, nchan=128, nbin=256, fc=1400.0, bw=400.0, period=0.156384, snr_per_cell=3.0,
                 spectral_index=0.0, dm=57.1, t_sub=56.25, seed=0):
    """Dedispersed archive: a two-component Gaussian pulse plus unit white noise.

    snr_per_cell is the pulse peak in noise units at 1400 MHz; it scales as (f/1400)**spectral_index.
    Returns dict(data (nsub, 1, nchan, nbin), weights, freqs, period, dm, t_sub)."""
    rng = np.random.default_rng(seed)
    freqs = fc - bw / 2 + (np.arange(nchan) + 0.5) * bw / nchan
    ph = (np.arange(nbin) + 0.5) / nbin
    prof = np.exp(-0.5 * ((ph - 0.25) / 0.008) ** 2) + 0.8 * np.exp(-0.5 * ((ph - 0.28) / 0.01) ** 2)
    amp = snr_per_cell * (freqs / 1400.0) ** spectral_index
    data = rng.standard_normal((nsub, 1, nchan, nbin)).astype(np.float32)
    data[:, 0] += (amp[:, None] * prof[None, :])[None].astype(np.float32)
    return dict(data=data, weights=np.ones((nsub, nchan), np.float32), freqs=freqs, period=period,
                dm=dm, t_sub=t_sub)
