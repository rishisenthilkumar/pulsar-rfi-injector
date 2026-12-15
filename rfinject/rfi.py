"""RFI models with exact ground truth.

RFI is added to a folded data cube (nsub, npol, nchan, nbin). Strengths are in units of the
per-sample noise sigma (one subint, one channel, one bin). RFI is not dispersed: in a
dedispersed archive each channel's RFI pattern is rotated by minus that channel's dispersion
delay, so a broadband impulse shows up as an inverted dispersion sweep, as it does in real
dedispersed archives. In an archive that is not dedispersed it stays vertical.

Event kinds (each is one emitter):

  cw         narrowband carrier(s) present in most subints: a flat level in phase plus a little
             time-variable power (slightly raised, structured noise). Mobile networks, GNSS,
             satellite downlinks.
  bursty     narrowband, switches on in some subints, and only for part of the fold: bumps,
             steps, spikes, ripples or extra noise in phase (from rfi_cnn/inject.py shapes).
             Wi-Fi, 5G, transponder replies.
  impulsive  broadband, very short: lightning, sparks, electric fences, switching transients.
             One or a few bins at one moment in one subint, across the band.
  periodic   pulse train of period P_rfi folded at the pulsar period. Exactly computed from
             the pulse times, so near-commensurate trains give drifting stripes and others
             smear into a raised baseline. Radars, DME, Iridium TDMA frames, mains harmonics.
  swept      narrowband carrier whose frequency drifts with time (drifting oscillators,
             intermodulation products), so it walks across channels from subint to subint.

Config (all optional):

  environment: none | random | <group name in GROUPS>
  presets:     [GPS_L1, DME, ...]        named emitters from PRESETS, added if in the band
  events:      [{kind: cw, f_lo: 1400, f_hi: 1401, strength: 5, duty: 1.0}, ...]
  strength_scale: 1.0                    multiply every strength
  n_random:    4                         random mode: mean number of extra generic events
  p_preset:    0.5                       random mode: chance each in-band preset is present
  pol_frac:    null                      npol=4: polarised fraction (null = random per event)
  mask_threshold: 0.1                    rfi_mask = rfi_power > threshold (sigma units)

Ground truth (all in units of the per-sample noise sigma):
  rfi_power (nsub, nchan)  rms of the injected total intensity across phase, i.e. the part that
                           survives baseline removal (what a per-channel detector can see)
  rfi_level (nsub, nchan)  mean injected level (a flat offset: removed by remove_baseline)
  rfi_mask  (nsub, nchan)  rfi_power > mask_threshold (default 0.1: weaker structure is buried
                           in the noise of a single cell; use 0 for "any RFI at all")
  events                   list of the emitters with their parameters
"""
from __future__ import annotations

import numpy as np

KDM = 4.148808e3

# (lo, hi) MHz bands; strength ranges are per-sample sigma (log-uniform); p = chance the emitter
# is active when it comes from an environment (named presets are always added)
PRESETS: dict[str, dict] = {
    # mobile networks: base-station downlinks
    "LTE800":   dict(kind="cw", bands=[(791, 821)], carrier_bw=(5, 10), n=(1, 3), duty=0.95, strength=(0.3, 10)),
    "GSM900":   dict(kind="cw", bands=[(925, 960)], carrier_bw=(0.2, 0.2), n=(3, 10), duty=0.9, strength=(0.5, 20)),
    "LTE1800":  dict(kind="cw", bands=[(1805, 1880)], carrier_bw=(10, 20), n=(1, 3), duty=0.9, strength=(0.3, 10)),
    "UMTS2100": dict(kind="cw", bands=[(2110, 2170)], carrier_bw=(5, 5), n=(1, 4), duty=0.9, strength=(0.3, 8)),
    "LTE2600":  dict(kind="cw", bands=[(2620, 2690)], carrier_bw=(10, 20), n=(1, 3), duty=0.9, strength=(0.3, 8)),
    "5G_n78":   dict(kind="bursty", bands=[(3300, 3800)], carrier_bw=(20, 100), n=(1, 3), duty=0.5, strength=(0.5, 20)),
    # aviation
    "DME":      dict(kind="periodic", bands=[(962, 1213)], carrier_bw=(1, 1), n=(2, 8), duty=0.7,
                     strength=(1, 30), period=(1 / 150, 1 / 30), width=(4e-6, 4e-6)),
    "SSR_ADSB": dict(kind="bursty", bands=[(1029, 1031), (1089, 1091)], carrier_bw=(2, 2), n=(1, 2), duty=0.8,
                     strength=(2, 50), shapes=("spikes",)),
    "ATC_radar_L": dict(kind="periodic", bands=[(1250, 1350)], carrier_bw=(2, 5), n=(1, 2), duty=0.8,
                        strength=(1, 30), period=(1 / 1000, 1 / 300), width=(1e-6, 3e-6)),
    # GNSS (seen through sidelobes, so only part of the time)
    "GPS_L1":   dict(kind="cw", bands=[(1565.42, 1585.42)], carrier_bw=(20, 20), n=(1, 1), duty=0.7, strength=(0.2, 5)),
    "GPS_L2":   dict(kind="cw", bands=[(1217.6, 1237.6)], carrier_bw=(20, 20), n=(1, 1), duty=0.7, strength=(0.1, 3)),
    "GPS_L5":   dict(kind="cw", bands=[(1166.45, 1186.45)], carrier_bw=(20, 20), n=(1, 1), duty=0.7, strength=(0.1, 3)),
    "GLONASS":  dict(kind="cw", bands=[(1598, 1606), (1242, 1249)], carrier_bw=(8, 8), n=(1, 2), duty=0.6, strength=(0.2, 5)),
    "Galileo_E6": dict(kind="cw", bands=[(1258.75, 1298.75)], carrier_bw=(40, 40), n=(1, 1), duty=0.6, strength=(0.1, 3)),
    "BeiDou_B1": dict(kind="cw", bands=[(1559, 1563)], carrier_bw=(4, 4), n=(1, 1), duty=0.6, strength=(0.1, 3)),
    # satellites
    "Iridium":  dict(kind="periodic", bands=[(1616, 1626.5)], carrier_bw=(0.04, 0.04), n=(2, 6), duty=0.6,
                     strength=(1, 30), period=(0.09, 0.09), width=(8.3e-3, 8.3e-3)),
    "Inmarsat": dict(kind="cw", bands=[(1525, 1559)], carrier_bw=(0.05, 0.2), n=(2, 6), duty=1.0, strength=(0.1, 3)),
    "Sat_Cband_downlink": dict(kind="cw", bands=[(3700, 4200)], carrier_bw=(36, 36), n=(1, 4), duty=1.0, strength=(0.2, 10)),
    "Drifting_carrier": dict(kind="swept", bands=[(1100, 1700)], carrier_bw=(0.1, 0.5), n=(1, 2), duty=1.0,
                             strength=(1, 20), rate=(-0.02, 0.02)),   # drifting oscillator / intermod product
    # unlicensed
    "WiFi_2G4": dict(kind="bursty", bands=[(2400, 2483.5)], carrier_bw=(20, 40), n=(1, 3), duty=0.4, strength=(0.5, 30)),
    "WiFi_5G":  dict(kind="bursty", bands=[(5150, 5850)], carrier_bw=(20, 80), n=(1, 3), duty=0.4, strength=(0.5, 30)),
    "Weather_radar_C": dict(kind="periodic", bands=[(5600, 5650)], carrier_bw=(2, 2), n=(1, 1), duty=0.6,
                            strength=(2, 50), period=(1 / 1200, 1 / 250), width=(1e-6, 2e-6)),
    # broadband
    "Lightning": dict(kind="impulsive", bands=[(0, 1e5)], n=(1, 3), strength=(5, 200), width=(2e-4, 2e-3), p=0.4),
    "Electric_fence": dict(kind="periodic", bands=[(0, 1e5)], carrier_bw=(1e5, 1e5), n=(1, 1), duty=1.0,
                           strength=(0.5, 10), period=(0.9, 1.6), width=(1e-4, 3e-4), p=0.3),
    "Mains_harmonics": dict(kind="periodic", bands=[(0, 1e5)], carrier_bw=(1e5, 1e5), n=(1, 1), duty=1.0,
                            strength=(0.1, 3), period=(0.02, 0.02), width=(2e-4, 1e-3), p=0.3),
}

GROUPS = {
    "uhf_site": ["LTE800", "GSM900", "DME", "Lightning", "Mains_harmonics"],
    "lband_site": ["GSM900", "DME", "SSR_ADSB", "ATC_radar_L", "GPS_L1", "GPS_L2", "GPS_L5", "GLONASS",
                   "Galileo_E6", "Iridium", "Inmarsat", "Drifting_carrier", "Lightning"],
    "sband_site": ["UMTS2100", "LTE2600", "WiFi_2G4", "5G_n78", "Lightning"],
    "cband_site": ["5G_n78", "Sat_Cband_downlink", "WiFi_5G", "Weather_radar_C", "Lightning"],
    "quiet": ["GPS_L1", "Iridium"],
    "wideband_site": ["LTE800", "GSM900", "DME", "SSR_ADSB", "ATC_radar_L", "GPS_L1", "GPS_L2", "GPS_L5",
                      "GLONASS", "Galileo_E6", "BeiDou_B1", "Iridium", "Inmarsat", "LTE1800", "UMTS2100",
                      "WiFi_2G4", "LTE2600", "Drifting_carrier", "Lightning"],
}
GROUPS["all"] = list(PRESETS)

GENERIC_KINDS = ("cw", "bursty", "impulsive", "periodic", "swept")
BURST_SHAPES = ("bump", "step", "spikes", "ripple", "noise_boost")


# ----------------------------------------------------------------------------- phase shapes
def _wrapped_gauss(nbin, centre_bins, sigma_bins):
    d = (np.arange(nbin) - centre_bins + nbin / 2) % nbin - nbin / 2
    return np.exp(-0.5 * (d / max(sigma_bins, 0.35)) ** 2)


def _burst_shape(kind, nbin, rng):
    ph = np.arange(nbin)
    if kind == "noise_boost":
        return rng.standard_normal(nbin)
    if kind == "spikes":
        s = np.zeros(nbin)
        k = int(rng.integers(1, 6))
        s[rng.choice(nbin, size=k, replace=False)] = rng.uniform(0.3, 1.0, size=k)
        return s / s.max()
    if kind == "bump":
        return _wrapped_gauss(nbin, rng.uniform(0, nbin), rng.uniform(0.01, 0.15) * nbin)
    if kind == "ripple":
        return np.sin(2 * np.pi * rng.integers(1, 16) * ph / nbin + rng.uniform(0, 2 * np.pi))
    if kind == "step":
        a, b = sorted(rng.choice(nbin, 2, replace=False))
        s = np.zeros(nbin)
        s[a:b] = 1
        return s
    raise ValueError(kind)


def _fold_train(t0, t1, period_rfi, phase0, width_s, P, nbin):
    """Folded profile (peak-normalised count per bin) of a pulse train between t0 and t1."""
    n0 = np.ceil((t0 - phase0) / period_rfi)
    n1 = np.floor((t1 - phase0) / period_rfi)
    if n1 < n0:
        return np.zeros(nbin)
    t = phase0 + np.arange(n0, n1 + 1) * period_rfi
    if t.size > 2_000_000:                                    # thin very long trains
        t = t[:: int(np.ceil(t.size / 2_000_000))]
    b = np.floor((t / P % 1.0) * nbin).astype(int) % nbin
    prof = np.bincount(b, minlength=nbin).astype(float)
    wb = width_s / P * nbin
    if wb > 0.5:                                              # convolve with the pulse width
        k = _wrapped_gauss(nbin, 0, wb / 2.355)
        prof = np.real(np.fft.ifft(np.fft.fft(prof) * np.fft.fft(k / k.sum())))
    return prof / prof.max() if prof.max() > 0 else prof


# ----------------------------------------------------------------------------- events
def _lu(rng, lohi):
    lo, hi = lohi
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi)))) if lo > 0 and hi > lo else float(lo)


def events_from_preset(name, fmin, fmax, rng, strength_scale=1.0):
    p = PRESETS[name]
    out = []
    for lo, hi in p["bands"]:
        lo2, hi2 = max(lo, fmin), min(hi, fmax)
        if hi2 <= lo2:
            continue
        nmin, nmax = p.get("n", (1, 1))
        for _ in range(int(rng.integers(nmin, nmax + 1))):
            if p["kind"] == "impulsive":
                ev = dict(kind="impulsive", f_lo=lo2, f_hi=hi2, width_s=_lu(rng, p["width"]))
            else:
                bw = min(_lu(rng, p.get("carrier_bw", (hi - lo, hi - lo))), hi2 - lo2)
                c = rng.uniform(lo2 + bw / 2, hi2 - bw / 2) if hi2 - lo2 > bw else (lo2 + hi2) / 2
                ev = dict(kind=p["kind"], f_lo=c - bw / 2, f_hi=c + bw / 2, duty=p.get("duty", 1.0))
                if p["kind"] == "periodic":
                    ev.update(period_s=_lu(rng, p["period"]), width_s=_lu(rng, p["width"]))
                if p["kind"] == "bursty" and "shapes" in p:
                    ev["shapes"] = list(p["shapes"])
                if p["kind"] == "swept":
                    ev["rate_mhz_s"] = float(rng.uniform(*p["rate"]))
            ev["strength"] = _lu(rng, p["strength"]) * strength_scale
            ev["source"] = name
            out.append(ev)
    return out


def random_generic_event(fmin, fmax, rng, strength_scale=1.0):
    kind = GENERIC_KINDS[rng.integers(len(GENERIC_KINDS))]
    span = fmax - fmin
    bw = span * float(np.exp(rng.uniform(np.log(1e-3), np.log(0.1))))
    c = rng.uniform(fmin, fmax)
    ev = dict(kind=kind, f_lo=c - bw / 2, f_hi=c + bw / 2, duty=float(rng.uniform(0.1, 1.0)),
              strength=_lu(rng, (0.3, 50)) * strength_scale, source="generic")
    if kind == "impulsive":
        lo = rng.uniform(fmin, fmax - 0.3 * span) if rng.random() < 0.3 else fmin
        ev.update(f_lo=lo, f_hi=fmax if lo == fmin else lo + 0.3 * span, width_s=_lu(rng, (1e-4, 3e-3)))
    if kind == "periodic":
        ev.update(period_s=_lu(rng, (1e-3, 2.0)), width_s=_lu(rng, (1e-6, 5e-3)))
    if kind == "swept":
        ev["rate_mhz_s"] = float(rng.uniform(-0.2, 0.2)) * span / 100
    return ev


def _chan_weights(freqs, chan_bw, f_lo, f_hi):
    """Fraction of each channel's response the emitter fills (1 for a carrier inside it)."""
    cb = abs(chan_bw)
    ov = np.clip(np.minimum(freqs + cb / 2, f_hi) - np.maximum(freqs - cb / 2, f_lo), 0, None)
    return np.clip(ov / min(cb, max(f_hi - f_lo, 1e-9)), 0, 1)


def render_event(ev, freqs, chan_bw, times, t_sub, P, nbin, rng):
    """Raw-frame (undispersed) RFI total intensity (nsub, nchan, nbin) in sigma units."""
    nsub, nchan = times.size, freqs.size
    cube = np.zeros((nsub, nchan, nbin))
    S = ev["strength"]
    kind = ev["kind"]
    if kind == "swept":
        f0 = 0.5 * (ev["f_lo"] + ev["f_hi"])
        half = 0.5 * (ev["f_hi"] - ev["f_lo"])
        for i, t in enumerate(times):
            fc = f0 + ev["rate_mhz_s"] * (t - times[0])
            w = _chan_weights(freqs, chan_bw, fc - half - abs(ev["rate_mhz_s"]) * t_sub / 2,
                              fc + half + abs(ev["rate_mhz_s"]) * t_sub / 2)
            if w.any():
                fl = 1 + 0.1 * rng.standard_normal((nchan, nbin))
                cube[i] = S * w[:, None] * fl
        return cube
    w = _chan_weights(freqs, chan_bw, ev["f_lo"], ev["f_hi"])
    on = np.flatnonzero(w)
    if on.size == 0:
        return cube
    if kind == "impulsive":
        i = int(rng.integers(nsub))
        c = rng.uniform(0, nbin)
        prof = _wrapped_gauss(nbin, c, ev["width_s"] / P * nbin / 2.355)
        cube[i, on] = S * w[on, None] * prof[None, :]
        ev.update(subint=i, phase=c / nbin)
        return cube
    active = rng.random(nsub) < ev.get("duty", 1.0)
    ev["active_subints"] = np.flatnonzero(active).tolist()
    for i in np.flatnonzero(active):
        if kind == "cw":
            frac = rng.uniform(*ev.get("fluct", (0.02, 0.2)))
            prof = 1 + frac * rng.standard_normal((on.size, nbin))
            cube[i, on] = S * w[on, None] * prof
        elif kind == "bursty":
            shapes = ev.get("shapes", BURST_SHAPES)
            shp = _burst_shape(shapes[rng.integers(len(shapes))], nbin, rng)
            cube[i, on] = S * w[on, None] * shp[None, :] * rng.uniform(0.5, 1.0, (on.size, 1))
        elif kind == "periodic":
            ph0 = ev.setdefault("phase0_s", float(rng.uniform(0, ev["period_s"])))
            prof = _fold_train(times[i] - t_sub / 2, times[i] + t_sub / 2, ev["period_s"], ph0,
                               ev["width_s"], P, nbin)
            cube[i, on] = S * w[on, None] * prof[None, :]
        else:
            raise ValueError(f"unknown RFI kind {kind!r}")
    return cube


def plan_events(cfg, fmin, fmax, rng):
    s = float(cfg.get("strength_scale", 1.0))
    evs = []
    env = cfg.get("environment", "none") or "none"
    if env == "random":
        names = [n for n, p in PRESETS.items()
                 if any(lo < fmax and hi > fmin for lo, hi in p["bands"])]
        for n in names:
            if rng.random() < cfg.get("p_preset", 0.5) * PRESETS[n].get("p", 1.0):
                evs += events_from_preset(n, fmin, fmax, rng, s)
        for _ in range(rng.poisson(cfg.get("n_random", 4))):
            evs.append(random_generic_event(fmin, fmax, rng, s))
    elif env != "none":
        if env not in GROUPS:
            raise ValueError(f"unknown RFI environment {env!r}; choose from none, random, {sorted(GROUPS)}")
        for n in GROUPS[env]:
            if rng.random() < PRESETS[n].get("p", 1.0):
                evs += events_from_preset(n, fmin, fmax, rng, s)
    for n in cfg.get("presets", []) or []:
        if n not in PRESETS:
            raise ValueError(f"unknown RFI preset {n!r}; choose from {sorted(PRESETS)}")
        evs += events_from_preset(n, fmin, fmax, rng, s)
    for e in cfg.get("events", []) or []:
        e = dict(e)
        for k in ("f_lo", "f_hi", "strength", "duty", "period_s", "width_s", "rate_mhz_s"):
            if k in e:
                e[k] = float(e[k])          # YAML 1.1 reads "1.0e5" (no sign) as a string
        e.setdefault("source", "user")
        e.setdefault("duty", 1.0)
        e["strength"] = float(e["strength"]) * s
        if e["kind"] == "periodic":
            e.setdefault("width_s", 1e-4)
        if e["kind"] == "impulsive":
            e.setdefault("width_s", 1e-3)
        evs.append(e)
    return evs


ALLOWED = {"environment", "presets", "events", "strength_scale", "n_random", "p_preset", "pol_frac",
           "mask_threshold_phase", "cw_fluct",
           "mask_threshold"}


def apply(data: np.ndarray, freqs: np.ndarray, chan_bw: float, times: np.ndarray, t_sub: float,
          P: float, DM: float, fref: float, sigma, cfg: dict, rng: np.random.Generator,
          dedispersed: bool = True):
    """Add RFI to data (nsub, npol, nchan, nbin) in place. sigma: per-sample noise (scalar or
    (nchan,)). Returns (data, truth) with truth = dict(rfi_mask, rfi_power, rfi_level, events,
    rfi_profile, rfi_mask_phase).

    rfi_profile (nchan, nbin): injected RFI summed over subints, in units of one subint's noise sigma.
    rfi_mask_phase (nchan, nbin): 1 where that sum, minus its per-channel median, exceeds
    mask_threshold_phase (default 1) times the noise of the summed profile (sigma * sqrt(nsub)),
    i.e. where the RFI is visible in the time-scrunched phase-frequency plot."""
    nsub, npol, nchan, nbin = data.shape
    empty = {"rfi_mask": np.zeros((nsub, nchan), np.uint8),
             "rfi_power": np.zeros((nsub, nchan), np.float32),
             "rfi_level": np.zeros((nsub, nchan), np.float32), "events": [],
             "rfi_profile": np.zeros((nchan, nbin), np.float32),
             "rfi_mask_phase": np.zeros((nchan, nbin), np.uint8)}
    if not cfg:
        return data, empty
    unknown = set(cfg) - ALLOWED
    if unknown:
        raise ValueError(f"unknown rfi keys: {sorted(unknown)}")
    evs = plan_events(cfg, float(freqs.min() - abs(chan_bw) / 2), float(freqs.max() + abs(chan_bw) / 2), rng)
    if "cw_fluct" in cfg:   # within-subint modulation depth of carriers (fraction of their level)
        for ev in evs:
            if ev["kind"] == "cw":
                ev.setdefault("fluct", [float(x) for x in cfg["cw_fluct"]])
    total = np.zeros((nsub, nchan, nbin))
    pol = np.zeros((nsub, 3, nchan, nbin)) if npol == 4 else None
    for ev in evs:
        c = render_event(ev, freqs, chan_bw, times, t_sub, P, nbin, rng)
        total += c
        if pol is not None:
            pf = rng.uniform(0, 1) if cfg.get("pol_frac") is None else cfg["pol_frac"]
            d = rng.standard_normal(3)
            d /= np.linalg.norm(d)
            pol += pf * d[None, :, None, None] * c[:, None]
            ev["pol_frac"] = float(pf)
    if dedispersed:   # undispersed RFI seen through dedispersion: shift by minus the delay
        shift = np.round(-KDM * DM * (freqs ** -2.0 - fref ** -2.0) / P * nbin).astype(int)
        for ch in range(nchan):
            if shift[ch]:
                total[:, ch] = np.roll(total[:, ch], shift[ch], axis=-1)
                if pol is not None:
                    pol[:, :, ch] = np.roll(pol[:, :, ch], shift[ch], axis=-1)
    sig = np.broadcast_to(np.asarray(sigma, float), (nchan,))
    data[:, 0] += (total * sig[None, :, None]).astype(np.float32)
    if pol is not None:
        data[:, 1:] += (pol * sig[None, None, :, None]).astype(np.float32)
    level = total.mean(axis=-1).astype(np.float32)
    power = total.std(axis=-1).astype(np.float32)
    thr = float(cfg.get("mask_threshold", 0.1))
    prof = total.sum(axis=0)
    resid = prof - np.median(prof, axis=-1, keepdims=True)
    mask_ph = np.abs(resid) > float(cfg.get("mask_threshold_phase", 1.0)) * np.sqrt(nsub)
    for ev in evs:   # json-friendly
        for k, v in list(ev.items()):
            if isinstance(v, (np.floating, np.integer)):
                ev[k] = v.item()
    return data, {"rfi_mask": (power > thr).astype(np.uint8), "rfi_power": power, "rfi_level": level,
                  "events": evs, "rfi_profile": prof.astype(np.float32),
                  "rfi_mask_phase": mask_ph.astype(np.uint8)}
