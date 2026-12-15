"""Command line: inject RFI / instrument effects into archives, with exact ground truth.

    rfinject my_npz/*.npz --config configs/lband_site.yaml --out injected/ --period 0.156 --tobs 900
    rfinject obs.ar --config configs/lband_site.yaml --out injected/ --write-archive
    rfinject --list
    rfinject --demo --config configs/lband_site.yaml --out demo/ --plot

Inputs: rfi_cnn-format .npz (keys data (nsub, npol, nchan, nbin), weights, freqs, name, group,
source) or any PSRCHIVE archive (needs psrchive). The config holds `rfi:` and `instrument:`
blocks plus an optional `seed:`.

Writes <name>+rfi.npz with data, weights, freqs, name, group, source, rfi_mask, rfi_power,
rfi_level, dropped and meta (JSON with the events). With --write-archive and a PSRCHIVE input,
also writes <name>+rfi.<ext> with the RFI added and dropped cells zero-weighted.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from .inject import inject_into, jsonable, load_any, write_archive_copy
from .rfi import GROUPS, PRESETS


def list_presets():
    for n, p in PRESETS.items():
        bands = ", ".join(f"{lo:g}-{hi:g} MHz" if hi < 1e5 else "whole band" for lo, hi in p["bands"])
        print(f"{n:<20s} {p['kind']:<10s} {bands}")
    print()
    for g, names in GROUPS.items():
        print(f"environment {g}: {', '.join(names)}")
    print("environment random: in-band presets at random plus generic events")


def _label_sources(a, events, mask, freqs, fmin, fmax):
    """Name each band-limited RFI source that is visible in the mask, at the right edge of the panel."""
    span = fmax - fmin
    cen = {}
    for e in events:
        src = e.get("source", "user")
        if src == "user" or e["kind"] == "swept" or e["f_hi"] - e["f_lo"] > 0.5 * span:
            continue
        ch = (freqs >= e["f_lo"] - 1) & (freqs <= e["f_hi"] + 1)
        if not ch.any() or mask[ch].mean(axis=1).max() < 0.05:
            continue                     # too weak to show up: do not label it
        cen.setdefault(src, []).append(0.5 * (max(e["f_lo"], fmin) + min(e["f_hi"], fmax)))
    if not cen:
        return
    items = []
    for k, v in cen.items():             # one label per cluster (e.g. GLONASS has two bands)
        v = np.sort(v)
        for grp in np.split(v, np.flatnonzero(np.diff(v) > 0.05 * span) + 1):
            items.append((float(np.median(grp)), k))
    items.sort()
    gap = 0.03 * span
    ys = []
    for c, _ in items:   # push labels apart so they do not overlap
        ys.append(max(c, ys[-1] + gap) if ys else c)
    over = ys[-1] - (fmax - 0.01 * span)
    if over > 0:
        ys = [y - over for y in ys]
    for (c, k), y in zip(items, ys):
        a.annotate(k, xy=(1.0, c), xytext=(1.03, y), xycoords=("axes fraction", "data"),
                   textcoords=("axes fraction", "data"), fontsize=8, va="center",
                   arrowprops=dict(arrowstyle="-", lw=0.5, color="0.4"))


def plot(before, after, truth, freqs, title, path=None):
    """Three phase x frequency panels, summed over subints: pulse, pulse + RFI, RFI mask.

    Saves a PNG when path is given; always returns the matplotlib Figure."""
    from matplotlib.figure import Figure

    order = np.argsort(freqs)
    f = freqs[order]
    ext = [0, 1, f.min(), f.max()]

    def pf(d):
        x = d[:, 0].sum(axis=0)[order]
        return x - np.median(x, axis=1, keepdims=True)

    pb, pa = pf(before), pf(after)
    v = np.percentile(np.abs(pb), 99.5)           # same scale for both, set by the clean data
    tall = (f.max() - f.min()) > 1000
    fig = Figure(figsize=(16, 9.5 if tall else 4.8))
    ax = fig.subplots(1, 3, sharey=True)
    for a, img, t in ((ax[0], pb, "pulse"), (ax[1], pa, "pulse + injected RFI")):
        a.imshow(img, aspect="auto", origin="lower", extent=ext, vmin=-0.3 * v, vmax=v, interpolation="nearest")
        a.set(xlabel="phase (turns)", title=t)
    m = np.ones(truth["rfi_mask_phase"].shape + (3,))
    m[truth["rfi_mask_phase"][order] > 0] = [0.85, 0.1, 0.1]
    m[truth["dropped"].all(axis=0)[order]] = [0.5, 0.5, 0.5]
    ax[2].imshow(m, aspect="auto", origin="lower", extent=ext, interpolation="nearest")
    ax[2].set(xlabel="phase (turns)", title="RFI mask (red), dropped channels (grey)")
    ax[0].set_ylabel("frequency (MHz)")
    if tall:
        ax[0].set_yticks(np.arange(np.ceil(f.min() / 100) * 100, f.max(), 100))
    _label_sources(ax[2], truth.get("events", []), truth["rfi_mask_phase"], freqs, f.min(), f.max())
    fig.suptitle(title)
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=80)
    return fig


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="*")
    ap.add_argument("--config", help="YAML with rfi: / instrument: / seed: (and demo: for --demo)")
    ap.add_argument("--out", default="injected")
    ap.add_argument("--period", type=float, help="spin period, s (if not in the file)")
    ap.add_argument("--dm", type=float, help="DM (default: from the file, else 0)")
    ap.add_argument("--tobs", type=float, help="total integration, s (if not in the file)")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--write-archive", action="store_true", help="also write a modified PSRCHIVE archive")
    ap.add_argument("--plot", action="store_true", help="before/after PNG for each input")
    ap.add_argument("--list", action="store_true", help="list RFI presets and environments")
    ap.add_argument("--demo", action="store_true", help="inject into a built-in synthetic archive")
    a = ap.parse_args(argv)
    if a.list:
        list_presets()
        return
    if not a.config:
        ap.error("--config is required")
    if not a.inputs and not a.demo:
        ap.error("give input files or --demo")
    cfg = yaml.safe_load(Path(a.config).read_text()) or {}
    seed = a.seed if a.seed is not None else cfg.get("seed")
    out = Path(a.out)

    sources = []
    if a.demo:
        sources.append(("demo", demo_source(cfg.get("demo"))))
    for p in a.inputs:
        sources.append((p, load_any(p, a.period, a.dm, a.tobs)))

    for k, (path, src) in enumerate(sources):
        r = process(path, src, cfg, None if seed is None else seed + k, out, a.write_archive, a.plot)
        print(r["summary"])


def demo_source(demo_cfg=None):
    from .demo import demo_archive
    d = demo_archive(**(demo_cfg or {}))
    return dict(data=d["data"], weights=d["weights"], freqs=d["freqs"], name="demo", group="demo", source="DEMO",
                period=d["period"], dm=d["dm"], t_sub=d["t_sub"], dedispersed=True, centre_freq=None, archive=None)


def process(path, src, cfg, seed, out, write_archive=False, make_plot=True):
    """Inject into one loaded source and save npz (+ archive, + PNG). Returns a dict of results."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    data, w, truth = inject_into(src["data"], src["weights"], src["freqs"], src["period"], src["dm"],
                                 src["t_sub"], cfg, seed, dedispersed=src["dedispersed"],
                                 centre_freq=src["centre_freq"])
    name = src["name"] + "+rfi"
    meta = {"injected_into": str(path), "config": cfg, "period": src["period"], "dm": src["dm"],
            "t_sub": src["t_sub"], "dedispersed": src["dedispersed"], "rfi_events": truth["events"],
            "sigma_per_channel": truth["sigma"]}
    files = [out / f"{name}.npz"]
    np.savez(files[0], data=data, weights=w, freqs=src["freqs"], name=name, group=src["group"],
             source=src["source"], rfi_mask=truth["rfi_mask"], rfi_power=truth["rfi_power"],
             rfi_level=truth["rfi_level"], rfi_profile=truth["rfi_profile"],
             rfi_mask_phase=truth["rfi_mask_phase"], dropped=truth["dropped"].astype(np.uint8),
             meta=json.dumps(jsonable(meta)))
    if write_archive and src.get("archive") is not None:
        files.append(out / f"{name}{Path(str(path)).suffix or '.ar'}")
        write_archive_copy(src["archive"], data, w, files[-1])
    fig = None
    if make_plot:
        files.append(out / f"{name}.png")
        fig = plot(np.asarray(src["data"]), data, truth, np.asarray(src["freqs"]), name, files[-1])
    summary = (f"{path}: {len(truth['events'])} RFI events, {int(truth['rfi_mask'].sum())}/{truth['rfi_mask'].size} "
               f"cells in truth mask, {int(truth['dropped'].sum())} dropped -> " + ", ".join(str(f) for f in files))
    return dict(data=data, weights=w, truth=truth, files=files, figure=fig, summary=summary, name=name)


if __name__ == "__main__":
    main()
