# Poster and report figures

Rebuild everything (about 25 s, no simulations): `bash scripts/poster/make_all.sh`. It reads the
simulation ledgers in the gitignored `data/`, so it runs only where the simulations were run;
`numbers.json` and the figures are committed.

- **Formats:** each figure is a PDF (vector, editable text: use it on the poster and in the report)
  and a 300-dpi PNG.
- **Numbers:** every number is computed from the ledgers by `scripts/poster/poster_numbers.py` into
  `numbers.json`. Track A's designs come from `track_a_designs.json`, a snapshot of Leif's committed
  results that `track_a_snapshot.py` checks against his own combined total (1,018 designs, HV 160.13).

**Colors.**
- *Track B figures:* blue for Track B's designs (darker blue for the ML screen), orange for
  Track A, aqua for the no-ML nearest-first control, gray for public designs, hatched gray for
  random picks.
- *`hv_combined`:* the poster draft's colors, with Track A blue, Track B purple and Proxima orange.
- *`generators_pred_vs_real`:* light blue for the screen's prediction, dark blue for the real rate.

## Figures

| File | What it shows |
|---|---|
| `pipeline` | Both tracks, ML steps filled and non-ML steps outlined; Track B's control arms skip the screen |
| `hv_combined` | All fronts on one plot: full leaderboard (285.3), public 4×4 (205.5) with Track B's added area (208.9), Track A (160.1), Proxima's entry (129.8). Drawn at 11 × 6.4 in for the poster |
| `hv_track_b` | Track B's added area on the public 4×4 front, whole and zoomed (A 13.4–20); the footnote gives scope and who set the new front |
| `hv_track_a` | Track A's front against the paper's baseline, area gained and lost |
| `hv_scoreboard` | The hypervolumes, grouped by starting point, with the full leaderboard front |
| `screen_yield_gain` | Screen vs random vs nearest-first: new passing designs per simulation, and front gain |
| `score_vs_sims` | Front gain as simulations accumulate, per arm |
| `generators_pred_vs_real` | The screen's predicted pass rate vs the real one, per proposer (same frozen screen for every row) |
| `ml_methods_table`, `_poster` | Every ML method, its comparator, result, lift and verdict (text version: `ml_methods_table.md`) |
| `front_shapes` | 3D renders of three designs along the front, with their source |
| `novelty` | How far new designs sit from the nearest public design, and what 0.012 looks like |

## Definitions

- **Pass:** high fidelity, no crash, max normalized violation ≤ 0.01.
- **New (novel):** RMS surface distance ≥ 0.003 from every public 3-field-period design at any
  resolution; strict ≥ 0.01. The recorded runs selected on 4×4-only novelty, so `numbers.json`
  keeps both.
- **Hypervolume:** area between a front and the reference point (A 20, L∇B −1).
- **Front gain (arm comparisons):** hypervolume a run adds beyond the front every arm started from
  (public 4×4 designs plus the shared designs from `surface.py`'s no-ML batch of blends: 59, or 15
  at ≥ 0.01). Measured from the public front alone, random picks add more than the screen in every
  group.

The Track A rows of the methods table summarize Leif's Tests 1–17, checked against his committed
results on Nov 27.
