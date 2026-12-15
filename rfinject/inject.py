"""Inject simulated RFI (and instrument effects) into folded archives.

Works on numpy arrays, on rfi_cnn-format .npz files and on any PSRCHIVE archive (needs
psrchive). The noise level per channel is measured from the data, so RFI strengths keep their
meaning (units of the per-sample noise sigma).
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np

from . import instrument, rfi


def channel_sigma(data: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """Per-channel per-sample noise from first differences across phase (robust to the pulse,
    to RFI in a minority of subints and to baseline offsets)."""
    d = np.diff(data[:, 0], axis=-1)                                  # (nsub, nchan, nbin-1)
    mad = np.median(np.abs(d - np.median(d, axis=-1, keepdims=True)), axis=-1) * 1.4826 / np.sqrt(2)
    if weights is not None:
        mad = np.where(weights > 0, mad, np.nan)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # all-dropped channels
        sig = np.nanmedian(mad, axis=0)
    good = np.isfinite(sig) & (sig > 0)
    fill = np.nanmedian(sig[good]) if good.any() else 1.0
    return np.where(good, sig, fill)


def inject_into(data, weights, freqs, period, dm, t_sub, cfg: dict, seed=None, dedispersed=True,
                centre_freq=None):
    """data (nsub, npol, nchan, nbin) float32 -> (new data, new weights, truth dict)."""
    rng = np.random.default_rng(seed)
    data = np.array(data, dtype=np.float32, copy=True)
    nsub, npol, nchan, nbin = data.shape
    weights = np.ones((nsub, nchan), np.float32) if weights is None else np.asarray(weights, np.float32)
    freqs = np.asarray(freqs, float)
    chan_bw = float(np.median(np.diff(freqs))) if nchan > 1 else 1.0
    fref = float(centre_freq) if centre_freq else float(freqs.mean())
    times = (np.arange(nsub) + 0.5) * t_sub
    sigma = channel_sigma(data, weights)
    data, truth = rfi.apply(data, freqs, chan_bw, times, t_sub, period, dm, fref, sigma,
                            cfg.get("rfi", {}), rng, dedispersed=dedispersed)
    data, info = instrument.apply(data, freqs, times, cfg.get("instrument", {}), rng, sigma, 0.0)
    truth["dropped"] = info["dropped"]
    truth["sigma"] = sigma
    w = weights * info["weights"]
    return data, w, truth


def load_any(path: str | Path, period: float | None = None, dm: float | None = None,
             tobs: float | None = None):
    """Returns dict(data, weights, freqs, name, group, source, period, dm, t_sub, dedispersed,
    centre_freq, archive) from an .npz or a PSRCHIVE archive."""
    path = Path(path)
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as f:
            d = {k: f[k] for k in f.files}
        meta = json.loads(str(d["meta"])) if "meta" in d else {}
        p = meta.get("pulsar", {})          # present in npz files written by pulsesim
        cfgm = meta.get("config", {})
        nsub = d["data"].shape[0]
        P = period or p.get("P0")
        D = dm if dm is not None else p.get("DM", 0.0)
        T = tobs or cfgm.get("tobs")
        if P is None or T is None:
            raise ValueError(f"{path}: give --period and --tobs (not stored in this npz)")
        fr = d.get("freqs")
        if fr is None or fr.size == 0:
            raise ValueError(f"{path}: npz has no freqs")
        return dict(data=d["data"], weights=d.get("weights"), freqs=fr, name=str(d.get("name", path.stem)),
                    group=str(d.get("group", path.stem)), source=str(d.get("source", "")), period=float(P),
                    dm=float(D), t_sub=float(T) / nsub, dedispersed=True, centre_freq=None, archive=None)
    import psrchive
    ar = psrchive.Archive_load(str(path))
    nsub = ar.get_nsubint()
    integ = ar.get_Integration(0)
    P = period or integ.get_folding_period()
    t_sub = (tobs / nsub) if tobs else integ.get_duration()
    return dict(data=np.asarray(ar.get_data(), np.float32), weights=np.asarray(ar.get_weights(), np.float32),
                freqs=np.asarray(ar.get_frequencies(), float), name=path.stem, group=path.stem,
                source=ar.get_source(), period=float(P), dm=float(dm if dm is not None else ar.get_dispersion_measure()),
                t_sub=float(t_sub), dedispersed=bool(ar.get_dedispersed()), centre_freq=ar.get_centre_frequency(),
                archive=ar)


def write_archive_copy(ar, data, weights, out_path):
    """Write data/weights into a copy of a loaded PSRCHIVE archive."""
    nsub, npol, nchan, _ = data.shape
    for s in range(nsub):
        integ = ar.get_Integration(s)
        for ch in range(nchan):
            integ.set_weight(ch, float(weights[s, ch]))
            for ip in range(npol):
                integ.get_Profile(ip, ch).get_amps()[:] = data[s, ip, ch]
    ar.unload(str(out_path))


def jsonable(x):
    """numpy -> plain python, for the meta JSON stored with each output."""
    if isinstance(x, dict):
        return {k: jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist() if x.size <= 4096 else f"<array {x.shape}>"
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    return x
