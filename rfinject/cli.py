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


def _pf(d, order):
    """(npol, nchan, nbin) or summed cube -> channel x phase, baseline removed per channel."""
    pf = d[0][order]
    return pf - np.median(pf, axis=1, keepdims=True)


def pick_subint(truth):
    """Subint where the injected RFI is strongest (ignoring dropped cells)."""
    p = np.where(truth["dropped"], 0.0, truth["rfi_power"]).sum(axis=1)
    return int(np.argmax(p))


def plot(before, after, truth, freqs, title, path, subint=None):
    """Two rows x three columns.

    Columns 1-2 are phase x frequency (top: summed over all subints, bottom: one subint).
    Column 3 is subint x frequency: each cell is one (subint, channel) profile collapsed over
    phase (top: rms across phase, bottom: truth mask). The dashed line marks the subint shown
    in the bottom row.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = np.argsort(freqs)
    f = freqs[order]
    nsub = after.shape[0]
    k = pick_subint(truth) if subint is None else int(subint)
    fig, ax = plt.subplots(2, 3, figsize=(17, 8.6))
    ext_pf = [0, 1, f.min(), f.max()]

    rows = ((before.sum(axis=0), after.sum(axis=0), f"summed over all {nsub} subints"),
            (before[k], after[k], f"subint {k} only"))
    for r, (b, a, lab) in enumerate(rows):
        pb, pa = _pf(b, order), _pf(a, order)
        v = np.percentile(np.abs(pa), 99.5)
        for c, (img, t) in enumerate(((pb, "before"), (pa, "after"))):
            ax[r, c].imshow(img, aspect="auto", origin="lower", extent=ext_pf, vmin=-0.3 * v, vmax=v,
                            interpolation="nearest")
            ax[r, c].set(xlabel="pulse phase (turns)", ylabel="frequency (MHz)", title=f"{t}: {lab}")

    ext_sf = [0, nsub, f.min(), f.max()]
    rms = after[:, 0].std(axis=-1).T[order]
    rr = rms / np.median(rms)
    ax[0, 2].imshow(rr, aspect="auto", origin="lower", interpolation="nearest", extent=ext_sf, cmap="magma",
                    vmin=0.8, vmax=np.percentile(rr, 99))
    ax[0, 2].set(xlabel="subint (time)", ylabel="frequency (MHz)",
                 title="after: rms across phase, per subint x channel")
    m = np.ones(truth["rfi_mask"].T.shape + (3,))
    m[truth["rfi_mask"].T[order] > 0] = [0.85, 0.1, 0.1]
    m[truth["dropped"].T[order]] = [0.5, 0.5, 0.5]
    ax[1, 2].imshow(m, aspect="auto", origin="lower", interpolation="nearest", extent=ext_sf)
    ax[1, 2].set(xlabel="subint (time)", ylabel="frequency (MHz)",
                 title="truth mask per subint x channel: RFI red, dropped grey")
    for a in ax[:, 2]:
        a.axvline(k + 0.5, color="c", ls="--", lw=1.2)
    fig.suptitle(f"{title}   (columns 1-2: phase x frequency;  column 3: time x frequency, "
                 f"dashed line = subint {k} shown in the bottom row)")
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="*")
    ap.add_argument("--config", help="YAML with rfi: / instrument: / seed:")
    ap.add_argument("--out", default="injected")
    ap.add_argument("--period", type=float, help="spin period, s (if not in the file)")
    ap.add_argument("--dm", type=float, help="DM (default: from the file, else 0)")
    ap.add_argument("--tobs", type=float, help="total integration, s (if not in the file)")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--write-archive", action="store_true", help="also write a modified PSRCHIVE archive")
    ap.add_argument("--plot", action="store_true", help="before/after PNG for each input")
    ap.add_argument("--plot-subint", type=int, help="subint for the single-subint plot row "
                    "(default: the one with the strongest injected RFI)")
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
    out.mkdir(parents=True, exist_ok=True)

    sources = []
    if a.demo:
        from .demo import demo_archive
        d = demo_archive()
        sources.append(("demo", dict(data=d["data"], weights=d["weights"], freqs=d["freqs"], name="demo",
                                     group="demo", source="DEMO", period=d["period"], dm=d["dm"],
                                     t_sub=d["t_sub"], dedispersed=True, centre_freq=None, archive=None)))
    for p in a.inputs:
        sources.append((p, load_any(p, a.period, a.dm, a.tobs)))

    for k, (path, src) in enumerate(sources):
        data, w, truth = inject_into(src["data"], src["weights"], src["freqs"], src["period"], src["dm"],
                                     src["t_sub"], cfg, None if seed is None else seed + k,
                                     dedispersed=src["dedispersed"], centre_freq=src["centre_freq"])
        name = src["name"] + "+rfi"
        meta = {"injected_into": str(path), "config": cfg, "period": src["period"], "dm": src["dm"],
                "t_sub": src["t_sub"], "dedispersed": src["dedispersed"], "rfi_events": truth["events"],
                "sigma_per_channel": truth["sigma"]}
        np.savez(out / f"{name}.npz", data=data, weights=w, freqs=src["freqs"], name=name, group=src["group"],
                 source=src["source"], rfi_mask=truth["rfi_mask"], rfi_power=truth["rfi_power"],
                 rfi_level=truth["rfi_level"], dropped=truth["dropped"].astype(np.uint8),
                 meta=json.dumps(jsonable(meta)))
        msg = (f"{path}: {len(truth['events'])} RFI events, {int(truth['rfi_mask'].sum())}/{truth['rfi_mask'].size} "
               f"cells in truth mask, {int(truth['dropped'].sum())} dropped -> {out / (name + '.npz')}")
        if a.write_archive and src["archive"] is not None:
            ext = Path(path).suffix or ".ar"
            write_archive_copy(src["archive"], data, w, out / f"{name}{ext}")
            msg += f" + {name}{ext}"
        if a.plot:
            plot(np.asarray(src["data"]), data, truth, np.asarray(src["freqs"]), name, out / f"{name}.png",
                 subint=a.plot_subint)
            msg += f" + {name}.png"
        print(msg)


if __name__ == "__main__":
    main()
