"""Instrument effects: bandpass and dropped data.

Applied after the RFI, to everything in the archive, as the receiver chain does. Polarisation
calibration errors are not modelled.

Config keys (all optional; an empty dict means no instrument effects):

    bandpass:      false     multiply by a receiver bandpass G(f, t):
      edge_frac:   0.08        raised-cosine roll-off over this fraction of the band at each edge
      edge_floor:  0.05        gain at the very edge (relative to mid-band)
      slope_db:    2.0         linear gain slope across the band (dB, high minus low)
      ripple_frac: 0.03        standing-wave ripple amplitude (fraction)
      ripple_mhz:  25.0        ripple period in frequency
      gain_drift:  0.01        rms per-subint fractional gain change (random walk, smooth in freq)
    baseline:      false     add the system-temperature level before the bandpass, so profiles
                             sit on a bandpass-shaped offset as in uncalibrated raw archives
      baseline_level: null     level in units of the per-sample sigma (required when injecting
                               into existing archives; e.g. 50)
    drop_chan_frac: 0.0      fraction of channels dead for the whole observation
    drop_blocks:    0        number of contiguous dead blocks (failed sub-band / GPU node)
    drop_block_chans: 8      width of each block in channels
    drop_ranges_mhz: []      explicit dead ranges, e.g. [[1450, 1470]]
    drop_subint_frac: 0.0    fraction of subints lost (packet loss / backend restarts)
    drop_cell_frac:  0.0     fraction of single (subint, channel) cells lost
    zero_dropped:   true     dropped samples are set to 0 (as backends write); weights are 0

Returns the bandpass, the dropped-data mask and the weights.
"""
from __future__ import annotations

import numpy as np

DEFAULTS = dict(bandpass=False, edge_frac=0.08, edge_floor=0.05, slope_db=2.0, ripple_frac=0.03,
                ripple_mhz=25.0, gain_drift=0.01, baseline=False, baseline_level=None,
                drop_chan_frac=0.0, drop_blocks=0, drop_block_chans=8, drop_ranges_mhz=[],
                drop_subint_frac=0.0, drop_cell_frac=0.0, zero_dropped=True)


def bandpass_shape(freqs, edge_frac, edge_floor, slope_db, ripple_frac, ripple_mhz, rng):
    lo, hi = freqs.min(), freqs.max()
    x = (freqs - lo) / max(hi - lo, 1e-9)                       # 0..1 across the band
    g = np.ones_like(freqs)
    if edge_frac > 0:
        for d in (x, 1 - x):
            m = d < edge_frac
            g[m] *= edge_floor + (1 - edge_floor) * 0.5 * (1 - np.cos(np.pi * d[m] / edge_frac))
    g *= 10 ** (slope_db * (x - 0.5) / 10)
    if ripple_frac:
        g *= 1 + ripple_frac * np.sin(2 * np.pi * freqs / ripple_mhz + rng.uniform(0, 2 * np.pi))
    return g


def apply(data, freqs, nsub_times, cfg, rng, sigma, radiometer_level=0.0):
    """data (nsub, npol, nchan, nbin) modified in place. Returns (data, info)."""
    nsub, npol, nchan, nbin = data.shape
    info = {"bandpass": np.ones((nsub, nchan), np.float32),
            "dropped": np.zeros((nsub, nchan), bool), "weights": np.ones((nsub, nchan), np.float32)}
    if not cfg:
        return data, info
    cfg = {**DEFAULTS, **cfg}
    unknown = set(cfg) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown instrument keys: {sorted(unknown)}")
    sig = np.broadcast_to(np.asarray(sigma, float), (nchan,))

    if cfg["baseline"]:
        lvl = cfg["baseline_level"] if cfg["baseline_level"] is not None else min(radiometer_level, 1e4)
        if not lvl or lvl <= 0:
            raise ValueError("instrument.baseline needs baseline_level (in units of the noise sigma)")
        data[:, 0] += (lvl * sig)[None, :, None].astype(np.float32)
        info["baseline_level_sigma"] = float(lvl)

    if cfg["bandpass"]:
        g0 = bandpass_shape(freqs, cfg["edge_frac"], cfg["edge_floor"], cfg["slope_db"],
                            cfg["ripple_frac"], cfg["ripple_mhz"], rng)
        # slow gain drift: random walk in time, smooth across frequency (low-order polynomial)
        G = np.tile(g0, (nsub, 1))
        if cfg["gain_drift"] > 0 and nsub > 1:
            x = (freqs - freqs.mean()) / max(np.ptp(freqs), 1e-9)
            steps = rng.standard_normal((nsub, 3)) * cfg["gain_drift"] * np.array([1.0, 0.5, 0.25])
            coef = np.cumsum(steps, axis=0)
            coef -= coef.mean(axis=0)
            drift = 1 + coef[:, 0:1] + coef[:, 1:2] * x[None] + coef[:, 2:3] * (x[None] ** 2 - 1 / 12)
            G = G * drift
        data *= G[:, None, :, None].astype(np.float32)
        info["bandpass"] = G.astype(np.float32)

    drop = np.zeros((nsub, nchan), bool)
    if cfg["drop_chan_frac"] > 0:
        k = int(round(cfg["drop_chan_frac"] * nchan))
        drop[:, rng.choice(nchan, k, replace=False)] = True
    for _ in range(int(cfg["drop_blocks"])):
        w = int(cfg["drop_block_chans"])
        a = int(rng.integers(0, max(nchan - w, 0) + 1))
        drop[:, a:a + w] = True
    for lo, hi in cfg["drop_ranges_mhz"]:
        drop[:, (freqs >= lo) & (freqs <= hi)] = True
    if cfg["drop_subint_frac"] > 0:
        k = int(round(cfg["drop_subint_frac"] * nsub))
        drop[rng.choice(nsub, k, replace=False), :] = True
    if cfg["drop_cell_frac"] > 0:
        drop |= rng.random((nsub, nchan)) < cfg["drop_cell_frac"]
    if cfg["zero_dropped"]:
        data[np.broadcast_to(drop[:, None, :, None], data.shape)] = 0.0
    info["dropped"] = drop
    info["weights"] = (~drop).astype(np.float32)
    return data, info
