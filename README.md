# pulsar-rfi-injector (`rfinject`)

Realistic radio-frequency interference (RFI) and instrument effects for **folded pulsar
archives** `(nsub, npol, nchan, nbin)`, with **exact ground truth**. It is meant for training
and testing RFI excision (CNNs, pyzap/clfd-style flaggers, PSRSTATS thresholds) on data where
you know which cells are bad.

* Works on numpy arrays, `.npz` archives and any **PSRCHIVE** archive (PSRFITS, timer and so
  on). It can write a modified copy of the archive.
* Strengths are in units of each channel's **noise σ, measured from your data**, so a config
  means the same thing on any telescope.
* RFI is **not dispersed**. In dedispersed archives a broadband impulse appears as an inverted
  dispersion sweep, as it does in real data. In archives that are not dedispersed it stays
  vertical.
* Ground truth for every (subint, channel) cell: `rfi_mask`, `rfi_power`, `rfi_level`,
  `dropped`, plus the list of events with all their parameters.

![custom events](docs/demo_custom_events.png)

The `--plot` figure has three phase × frequency panels, summed over subints: the pulse, the
pulse with the injected RFI, and the RFI mask. The mask (`rfi_mask_phase`, saved in the output
npz) marks every (channel, phase bin) where the injected RFI is above 1σ of the summed profile's
noise (`mask_threshold_phase` in the `rfi:` config). It is built only from the injected RFI, so
the pulse never appears in it. The per-(subint, channel) mask `rfi_mask` is still saved too.

## Install

```bash
git clone https://github.com/rishisenthilkumar/pulsar-rfi-injector
cd pulsar-rfi-injector
pip install -e ".[plot]"          # numpy, pyyaml (+ matplotlib for --plot)
# for PSRCHIVE archives: conda install -c conda-forge psrchive
```

## Realistic wideband example (800–3000 MHz)

```bash
rfinject --demo --config configs/wideband_800_3000.yaml --out wideband/ --plot
```

A synthetic pulsar (spectral index −1.4, 1024 channels, 512 bins) observed at a busy site from
UHF to S band: LTE800, GSM900, DME, SSR/ADS-B, L-band ATC radar, GPS, GLONASS, Galileo, BeiDou,
Iridium, Inmarsat, LTE1800, UMTS2100, Wi-Fi 2.4 GHz, LTE2600, a drifting carrier and lightning.
The two curves are lightning strikes: they are not dispersed, so in a dedispersed archive they
show up as inverted dispersion sweeps that wrap around in phase. Sources that show up in the
mask are labelled on the right.

![wideband 800-3000 MHz](docs/demo_wideband_800_3000.png)

## Interactive notebook

If you would rather fill in a form than edit YAML:

```bash
pip install -e ".[notebook]"
jupyter lab notebooks/rfinject_interactive.ipynb
```

The form has tabs for the data (your own file, or the synthetic demo pulsar), the demo pulsar's
band, channels, bins and brightness, the RFI (site environment, extra emitters, strength, carrier
modulation, your own emitters), the instrument (bandpass, dead channels, lost subints) and the
output folder. **load example** fills in ready-made scenarios. Press **Inject RFI** to see the
plot. The output folder gets the npz, the PNG and the exact YAML config used, so you can re-run
any setting from the command line. From Python, `rfinject.interactive.run(...)` takes the same
fields as keywords.

## Quick start

```bash
rfinject --list                                                   # presets and environments
rfinject --demo --config configs/lband_site.yaml --out demo/ --plot   # try it on a synthetic archive
rfinject my_npz/*.npz --config configs/random_site.yaml --out injected/ --period 0.156 --tobs 900 --plot
rfinject obs.ar --config configs/lband_site.yaml --out injected/ --write-archive
```

From Python:

```python
from rfinject import inject_into

data2, weights2, truth = inject_into(
    data, weights, freqs_mhz, period_s, dm, t_sub_s,
    {"rfi": {"environment": "lband_site"},
     "instrument": {"drop_blocks": 1}},
    seed=1, dedispersed=True)
truth["rfi_mask"]      # (nsub, nchan) uint8
```

## RFI kinds

| kind | what it is | how it looks in a folded archive |
|---|---|---|
| `cw` | narrowband carriers (mobile, GNSS, satellite downlinks) | flat raised level plus a little structured noise in the affected channels |
| `bursty` | narrowband, part-time (Wi-Fi, 5G, transponder replies) | bumps, steps, spikes, ripples or extra noise in some subints |
| `impulsive` | broadband and very short (lightning, sparks) | one subint, all channels, a narrow spike that sweeps in phase after dedispersion |
| `periodic` | pulse trains (radar, DME, Iridium 90 ms frames, mains, electric fences) | folded exactly at P: near a harmonic of P it gives drifting stripes, otherwise a raised level |
| `swept` | drifting carriers (oscillators, intermodulation) | walks across channels from subint to subint |

## Presets and environments

There are 25 named emitters with realistic bands, duty cycles and strengths: LTE800, GSM900,
LTE1800, UMTS2100, LTE2600, 5G n78, DME, SSR/ADS-B, L-band ATC radar, GPS L1/L2/L5, GLONASS,
Galileo E6, BeiDou B1, Iridium, Inmarsat, C-band satellite downlinks, a drifting carrier, Wi-Fi
2.4/5 GHz, C-band weather radar, lightning, electric fences and mains harmonics.

The environments are `uhf_site`, `lband_site`, `sband_site`, `cband_site`, `wideband_site`
(800–3000 MHz), `quiet` and `all`.
`random` picks in-band presets at random and adds generic events, so each archive gets a
different site.

## Config

```yaml
seed: 1
rfi:
  environment: lband_site      # none | random | uhf_site | lband_site | sband_site | cband_site |
                               # wideband_site | quiet | all
  presets: [Iridium]           # extra named emitters (always added if in band)
  events:                      # your own emitters
    - {kind: cw,        f_lo: 1299.5, f_hi: 1300.5, strength: 3, duty: 1.0}
    - {kind: periodic,  f_lo: 1280,   f_hi: 1284,   strength: 20, period_s: 0.0521, width_s: 2.0e-3}
    - {kind: impulsive, f_lo: 0,      f_hi: 1.0e+5, strength: 60, width_s: 1.0e-3}
  strength_scale: 1.0          # multiply every strength
  n_random: 4                  # random mode: mean number of generic events
  p_preset: 0.5                # random mode: chance each in-band preset is active
  pol_frac: null               # npol=4: polarised fraction of the RFI (null = random)
  mask_threshold: 0.1          # rfi_mask = rfi_power > 0.1 sigma
  mask_threshold_phase: 1.0    # rfi_mask_phase = summed RFI > 1 sigma of the summed noise
  cw_fluct: [0.02, 0.2]        # carriers' modulation depth within a subint (larger = brighter rows)
demo:                          # only used with --demo: the synthetic archive
  fc: 1400.0                   # MHz
  bw: 400.0
  nchan: 128
  nbin: 256
  nsub: 32
  snr_per_cell: 3.0            # pulse peak / noise per cell at 1400 MHz
  spectral_index: 0.0
instrument:
  bandpass: true               # edge roll-off, dB slope, standing-wave ripple, gain drift
  edge_frac: 0.08
  slope_db: 2.0
  ripple_frac: 0.03
  ripple_mhz: 25.0
  gain_drift: 0.01
  baseline: false              # add a system level (needs baseline_level, in sigma)
  drop_chan_frac: 0.0          # dead channels
  drop_blocks: 1               # dead contiguous blocks (failed node)
  drop_block_chans: 8
  drop_ranges_mhz: []          # e.g. [[1450, 1470]]
  drop_subint_frac: 0.03       # lost subints
  drop_cell_frac: 0.0          # lost single cells
```

See `configs/` for ready-made examples.

## Ground truth (saved in every output `.npz`)

| key | shape | meaning |
|---|---|---|
| `rfi_mask` | (nsub, nchan) | `rfi_power > mask_threshold` |
| `rfi_power` | (nsub, nchan) | rms of the injected RFI across phase, in σ: the part that survives baseline removal |
| `rfi_level` | (nsub, nchan) | mean injected level, in σ (a flat offset, removed by `remove_baseline`) |
| `rfi_mask_phase` | (nchan, nbin) | where the injected RFI, summed over subints, is above `mask_threshold_phase` × the summed noise (the mask in the plot) |
| `rfi_profile` | (nchan, nbin) | the injected RFI summed over subints, in units of one subint's σ |
| `dropped` | (nsub, nchan) | dead or lost cells (also weight 0, data 0) |
| `meta` | JSON | config, period, DM, σ per channel, and every event with its parameters |

The output npz keys `data, weights, freqs, name, group, source` follow the layout used by the
rfi_cnn training pipeline.

## Notes and limits

* σ is measured per channel from first differences across phase. This is robust to the pulse
  and to RFI in a minority of subints. On archives that are already full of RFI it will be
  biased high.
* For npz input without stored metadata, give `--period` and `--tobs`. Periodic RFI and the
  dispersion sweep need them.
* With npol=4, RFI is added to Q, U and V with a random polarisation direction.
* The polarisation of the pulsar itself is untouched.

## Tests

```bash
pip install -e ".[test]"
python -m pytest tests
```
