import json

import numpy as np
import pytest

from rfinject import PRESETS, inject_into
from rfinject.cli import main
from rfinject.demo import demo_archive
from rfinject.inject import channel_sigma


def _demo():
    return demo_archive(nsub=8, nchan=32, nbin=128)


def _inj(cfg, seed=0, **kw):
    d = _demo()
    return d, inject_into(d["data"], d["weights"], d["freqs"], d["period"], d["dm"], d["t_sub"], cfg, seed=seed, **kw)


def test_noise_measured_from_data():
    d = _demo()
    np.testing.assert_allclose(channel_sigma(d["data"]), 1.0, rtol=0.15)


def test_every_preset_renders_in_band():
    for name, p in PRESETS.items():
        lo, hi = p["bands"][0]
        hi = min(hi, 9000.0)
        fc = 0.5 * (max(lo, 100.0) + hi)
        d = demo_archive(nsub=16, nchan=16, nbin=64, fc=fc, bw=max(hi - max(lo, 100.0), 50.0))
        _, _, truth = inject_into(d["data"], d["weights"], d["freqs"], d["period"], d["dm"], d["t_sub"],
                                  {"rfi": {"presets": [name], "mask_threshold": 0.0}}, seed=0)
        assert truth["events"], name
        assert truth["rfi_power"].max() > 0, name


def test_cw_lands_in_right_channel_and_mask():
    d, (out, w, truth) = _inj({"rfi": {"events": [{"kind": "cw", "f_lo": 1400.1, "f_hi": 1400.3, "strength": 5}]}})
    ch = int(np.argmin(np.abs(d["freqs"] - 1400.2)))
    assert truth["rfi_level"][:, ch].min() > 4
    assert truth["rfi_mask"][:, ch].all()
    assert truth["rfi_mask"].sum() == d["data"].shape[0]          # only that channel
    assert np.allclose(out[:, 0, ch].mean(axis=-1) - d["data"][:, 0, ch].mean(axis=-1), truth["rfi_level"][:, ch], atol=0.3)


def test_impulse_sweeps_when_dedispersed_and_not_otherwise():
    cfg = {"rfi": {"events": [{"kind": "impulsive", "f_lo": 0, "f_hi": 1e5, "strength": 200, "width_s": 5e-4}]}}
    for dedisp, sweeps in ((True, True), (False, False)):
        d, (out, _, truth) = _inj(cfg, seed=4, dedispersed=dedisp)
        s = truth["events"][0]["subint"]
        pk = np.argmax(out[s, 0] - d["data"][s, 0], axis=-1)
        assert (pk[0] != pk[-1]) == sweeps


def test_drops_and_weights():
    d, (out, w, truth) = _inj({"instrument": {"drop_blocks": 1, "drop_block_chans": 4, "drop_subint_frac": 0.25}})
    assert (w[truth["dropped"]] == 0).all() and (w[~truth["dropped"]] == 1).all()
    assert (out[:, 0][truth["dropped"]] == 0).all()


def test_baseline_needs_level():
    with pytest.raises(ValueError):
        _inj({"instrument": {"baseline": True}})


def test_cli_demo(tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text("seed: 1\nrfi:\n  environment: lband_site\n")
    main(["--demo", "--config", str(cfg), "--out", str(tmp_path)])
    with np.load(tmp_path / "demo+rfi.npz") as f:
        assert f["data"].shape == (32, 1, 128, 256)
        assert f["rfi_mask"].shape == (32, 128)
        assert json.loads(str(f["meta"]))["rfi_events"]


def test_plot_and_empty_mask(tmp_path):
    pytest.importorskip("matplotlib")
    from rfinject.cli import plot
    d = demo_archive()
    _, _, t0 = inject_into(d["data"], d["weights"], d["freqs"], d["period"], d["dm"], d["t_sub"],
                           {"rfi": {"events": []}}, 1)
    assert t0["rfi_mask"].sum() == 0 and t0["rfi_mask_phase"].sum() == 0   # the pulse never enters the mask
    cfg = {"rfi": {"events": [{"kind": "impulsive", "f_lo": 1200.0, "f_hi": 1600.0, "strength": 20.0,
                               "width_s": 1.0e-3}]}}
    data, _, t = inject_into(d["data"], d["weights"], d["freqs"], d["period"], d["dm"], d["t_sub"], cfg, 2)
    nchan, nbin = t["rfi_mask_phase"].shape
    assert nbin == d["data"].shape[-1]
    assert t["rfi_mask_phase"].any(axis=1).mean() > 0.9          # broadband impulse hits nearly every channel
    assert t["rfi_mask_phase"].sum(axis=1).max() <= 0.1 * nbin   # but only a few phase bins per channel
    plot(d["data"], data, t, d["freqs"], "test", tmp_path / "p.png")
    assert (tmp_path / "p.png").stat().st_size > 1000


def test_wideband_demo_config(tmp_path):
    from pathlib import Path
    cfg = Path(__file__).resolve().parents[1] / "configs" / "wideband_800_3000.yaml"
    main(["--demo", "--config", str(cfg), "--out", str(tmp_path)])
    d = np.load(tmp_path / "demo+rfi.npz")
    assert d["data"].shape == (32, 1, 1024, 512)
    assert d["freqs"].min() > 800 and d["freqs"].max() < 3000
    srcs = {e["source"] for e in json.loads(str(d["meta"]))["rfi_events"]}
    assert {"GSM900", "WiFi_2G4", "GPS_L1", "Lightning"} <= srcs
    assert d["rfi_mask_phase"].shape == (1024, 512)


def test_interactive_run(tmp_path):
    pytest.importorskip("matplotlib")
    from rfinject.interactive import build_config, run
    cfg = build_config(environment="none", presets=["Lightning"], drop_ranges="1450-1470",
                       custom_events="- {kind: cw, f_lo: 1300, f_hi: 1301, strength: 30}")
    assert cfg["instrument"]["drop_ranges_mhz"] == [[1450.0, 1470.0]] and cfg["rfi"]["events"][0]["kind"] == "cw"
    r = run(environment="none", presets=["Lightning"], out=str(tmp_path), seed=3)
    assert r["sources"]["Lightning"] >= 1
    assert all(f.exists() for f in r["files"])            # npz, png and the yaml config
    with pytest.raises(ValueError):
        build_config(not_a_parameter=1)
