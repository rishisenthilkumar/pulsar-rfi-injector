"""Point-and-click front end for Jupyter.

In a notebook:

    from rfinject.interactive import ui
    ui()

or without widgets:

    from rfinject.interactive import run
    r = run(environment="wideband_site", demo_fc=1900, demo_bw=2200, demo_nchan=1024)
    r["figure"]

Every run saves the injected npz, the PNG and the exact YAML config it used in the output folder,
so a setting you like can be re-run later with the command line tool.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import yaml

from .cli import demo_source, process
from .inject import jsonable, load_any
from .rfi import GROUPS, PRESETS

DEFAULTS = dict(
    # data: leave input empty to use the synthetic demo pulsar
    input="", period=0.0, dm=0.0, tobs=0.0,
    # synthetic demo pulsar
    demo_fc=1400.0, demo_bw=400.0, demo_nchan=128, demo_nbin=256, demo_nsub=32, demo_snr=3.0,
    demo_spectral_index=0.0,
    # RFI
    environment="lband_site", presets=(), strength_scale=1.0, cw_fluct=(0.02, 0.2), mask_threshold_phase=1.0,
    custom_events="",
    # instrument
    bandpass=False, drop_blocks=0, drop_subint_frac=0.0, drop_ranges="",
    # output
    seed=1, out="rfinject_out", write_archive=False, plot=True,
)

EXAMPLES = {
    "L-band site (1200-1600 MHz)": dict(environment="lband_site", demo_fc=1400.0, demo_bw=400.0, demo_nchan=128,
                                        demo_nbin=256, demo_snr=3.0, demo_spectral_index=0.0, strength_scale=1.0,
                                        cw_fluct=(0.02, 0.2), presets=(), seed=11),
    "Wideband busy site (800-3000 MHz)": dict(environment="wideband_site", demo_fc=1900.0, demo_bw=2200.0,
                                              demo_nchan=1024, demo_nbin=512, demo_snr=1.5,
                                              demo_spectral_index=-1.4, strength_scale=3.0, cw_fluct=(0.3, 1.0),
                                              presets=("Lightning",), seed=7),
    "Quiet site, lightning only": dict(environment="none", presets=("Lightning",), demo_fc=1400.0, demo_bw=400.0,
                                       demo_nchan=128, demo_nbin=256, demo_snr=3.0, demo_spectral_index=0.0,
                                       strength_scale=1.0, cw_fluct=(0.02, 0.2), seed=3),
}


def _ranges(text):
    """'1450-1470, 1600-1610' -> [[1450, 1470], [1600, 1610]]"""
    out = []
    for part in str(text or "").replace(";", ",").split(","):
        part = part.strip()
        if part:
            lo, hi = (float(x) for x in part.split("-"))
            out.append([lo, hi])
    return out


def build_config(**params) -> dict:
    """Turn the flat parameter set into an rfinject YAML-style config dict."""
    p = {**DEFAULTS, **params}
    unknown = set(p) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown parameters: {sorted(unknown)}")
    rfi = {"environment": p["environment"], "strength_scale": float(p["strength_scale"]),
           "cw_fluct": [float(x) for x in p["cw_fluct"]], "mask_threshold_phase": float(p["mask_threshold_phase"])}
    if p["presets"]:
        rfi["presets"] = list(p["presets"])
    if str(p["custom_events"]).strip():
        ev = yaml.safe_load(p["custom_events"])
        if isinstance(ev, dict):
            ev = [ev]
        if not isinstance(ev, list):
            raise ValueError("custom events must be a YAML list, e.g. - {kind: cw, f_lo: 1300, f_hi: 1301, strength: 5}")
        rfi["events"] = ev
    inst = {"bandpass": bool(p["bandpass"]), "drop_blocks": int(p["drop_blocks"]),
            "drop_subint_frac": float(p["drop_subint_frac"]), "drop_ranges_mhz": _ranges(p["drop_ranges"])}
    cfg = {"seed": int(p["seed"]), "rfi": rfi, "instrument": inst}
    if not str(p["input"]).strip():
        cfg["demo"] = {"fc": float(p["demo_fc"]), "bw": float(p["demo_bw"]), "nchan": int(p["demo_nchan"]),
                       "nbin": int(p["demo_nbin"]), "nsub": int(p["demo_nsub"]),
                       "snr_per_cell": float(p["demo_snr"]), "spectral_index": float(p["demo_spectral_index"])}
    return cfg


def run(**params) -> dict:
    """Inject with these parameters, save npz / PNG / config YAML, return the results.

    Returns dict(data, weights, truth, files, figure, summary, config, sources)."""
    p = {**DEFAULTS, **params}
    cfg = build_config(**p)
    path = str(p["input"]).strip()
    if path:
        opt = lambda x: float(x) if x else None   # noqa: E731  (0 means "take it from the file")
        src = load_any(path, opt(p["period"]), opt(p["dm"]), opt(p["tobs"]))
    else:
        path = "demo"
        src = demo_source(cfg["demo"])
    r = process(path, src, cfg, cfg["seed"], p["out"], p["write_archive"], p["plot"])
    cfg_path = Path(p["out"]) / f"{r['name']}.yaml"
    cfg_path.write_text(yaml.safe_dump(jsonable(cfg), sort_keys=False))
    r["files"].append(cfg_path)
    r["config"] = cfg
    r["sources"] = Counter(e.get("source", "user") for e in r["truth"]["events"])
    return r


def ui():
    """Show the form in a Jupyter notebook (needs ipywidgets)."""
    import ipywidgets as W
    from IPython.display import display

    style = {"description_width": "150px"}
    lay = W.Layout(width="460px")

    def fl(v, d, **k):
        return W.FloatText(value=v, description=d, style=style, layout=lay, **k)

    def it(v, d, **k):
        return W.IntText(value=v, description=d, style=style, layout=lay, **k)

    w = {
        "input": W.Text(value="", description="input file", placeholder="empty = synthetic demo pulsar",
                        style=style, layout=W.Layout(width="620px")),
        "period": fl(0.0, "period (s, 0 = file)"),
        "dm": fl(0.0, "DM (0 = file)"),
        "tobs": fl(0.0, "t_obs (s, 0 = file)"),
        "demo_fc": fl(1400.0, "centre freq (MHz)"),
        "demo_bw": fl(400.0, "bandwidth (MHz)"),
        "demo_nchan": it(128, "channels"),
        "demo_nbin": it(256, "phase bins"),
        "demo_nsub": it(32, "subints"),
        "demo_snr": fl(3.0, "pulse S/N per cell"),
        "demo_spectral_index": fl(0.0, "spectral index"),
        "environment": W.Dropdown(options=["none", "random", *GROUPS], value="lband_site",
                                  description="site environment", style=style, layout=lay),
        "presets": W.SelectMultiple(options=list(PRESETS), value=(), rows=8,
                                    description="extra emitters", style=style, layout=lay),
        "strength_scale": W.FloatLogSlider(value=1.0, base=10, min=-1, max=1, step=0.05,
                                           description="RFI strength x", style=style, layout=lay),
        "cw_fluct": W.FloatRangeSlider(value=(0.02, 0.2), min=0.0, max=1.5, step=0.01,
                                       description="carrier modulation", style=style, layout=lay),
        "mask_threshold_phase": W.FloatSlider(value=1.0, min=0.2, max=5.0, step=0.1,
                                              description="mask threshold (sigma)", style=style, layout=lay),
        "custom_events": W.Textarea(value="", description="your own emitters (YAML)",
                                    placeholder="- {kind: cw, f_lo: 1300, f_hi: 1301, strength: 5}\n"
                                                "- {kind: periodic, f_lo: 1280, f_hi: 1284, strength: 20, "
                                                "period_s: 0.0521, width_s: 2.0e-3}",
                                    style=style, layout=W.Layout(width="620px", height="90px")),
        "bandpass": W.Checkbox(value=False, description="bandpass shape + gain drift", style=style),
        "drop_blocks": W.IntSlider(value=0, min=0, max=10, description="dead channel blocks", style=style,
                                   layout=lay),
        "drop_subint_frac": W.FloatSlider(value=0.0, min=0.0, max=0.5, step=0.01, description="lost subints",
                                          style=style, layout=lay),
        "drop_ranges": W.Text(value="", description="dead ranges (MHz)", placeholder="1450-1470, 1600-1610",
                              style=style, layout=lay),
        "seed": it(1, "random seed"),
        "out": W.Text(value="rfinject_out", description="output folder", style=style, layout=lay),
        "write_archive": W.Checkbox(value=False, description="also write a PSRCHIVE archive", style=style),
    }
    example = W.Dropdown(options=["(keep my settings)", *EXAMPLES], description="load example",
                         style=style, layout=lay)

    def load_example(change):
        for k, v in EXAMPLES.get(change["new"], {}).items():
            w[k].value = v
    example.observe(load_example, names="value")

    tabs = W.Tab(children=[
        W.VBox([w["input"], w["period"], w["dm"], w["tobs"],
                W.HTML("<i>period, DM and t_obs are only needed for npz files without them.</i>")]),
        W.VBox([W.HTML("<i>Used when the input file is empty.</i>"), w["demo_fc"], w["demo_bw"], w["demo_nchan"],
                w["demo_nbin"], w["demo_nsub"], w["demo_snr"], w["demo_spectral_index"]]),
        W.VBox([w["environment"], w["presets"], w["strength_scale"], w["cw_fluct"], w["mask_threshold_phase"],
                w["custom_events"]]),
        W.VBox([w["bandpass"], w["drop_blocks"], w["drop_subint_frac"], w["drop_ranges"]]),
        W.VBox([w["seed"], w["out"], w["write_archive"]]),
    ])
    for i, t in enumerate(["Data", "Demo pulsar", "RFI", "Instrument", "Output"]):
        tabs.set_title(i, t)
    button = W.Button(description="Inject RFI", button_style="primary", icon="bolt")
    out = W.Output()

    def go(_):
        out.clear_output()
        with out:
            button.disabled = True
            try:
                r = run(**{k: v.value for k, v in w.items()})
                print(r["summary"])
                print("sources:", ", ".join(f"{k} x{n}" for k, n in sorted(r["sources"].items())) or "none")
                display(r["figure"])
            except Exception as e:   # show the problem in the form instead of a traceback wall
                print(f"Error: {e}")
            finally:
                button.disabled = False
    button.on_click(go)
    display(W.VBox([W.HTML("<b>rfinject</b>: pick settings, then press <b>Inject RFI</b>."), example, tabs,
                    button, out]))
    return w
