# phase_plot_analysis

Python tools to capture action potentials from whole-cell current-clamp recordings and
analyse their waveform as **phase-plane plots** (dV/dt against membrane potential),
including decomposition of the rising phase into its **axon initial segment (AIS)** and
**somatic** components.

These are the scripts behind the action potential waveform panels of Figure 2.

## Which action potential is analysed

One spike per neuron. For each neuron the current-clamp step series is examined in order of
injected current, the first step that evokes **at least four action potentials** is taken,
and the **first action potential of that step** is captured.

This anchor was chosen over rheobase deliberately. At rheobase some neurons only reach
threshold late in the step, after a long subthreshold ramp, and the latency to that first
spike differs between genotypes. Anchoring on a step that drives a train halves the median
latency from step onset (98 versus 198 ms) and removes the genotype difference in it
(p = 0.69 versus p = 0.09 at rheobase), so the spikes being compared carry comparable
subthreshold history.

Analysis is restricted to neurons recorded at 200 kHz behind a 30 kHz Bessel filter, so that
bandwidth is uniform and the fastest events are sampled far above their own frequency content,
and to neurons with a series resistance below 35 MOhm. Peak dV/dt falls with series resistance
in both groups (-7.8 mV/ms per MOhm in wild-type, -9.1 in dKO), so trimming the high-resistance
tail removes the cells where the electrode contributes most to the measured rate of rise. With
that restriction the groups are matched on series resistance (23.4 versus 23.7 MOhm, p = 0.77)
and the genotype difference in rate of rise is unchanged by adjusting for it (+105.5 mV/ms
unadjusted, +108.4 adjusted, p = 0.0025; genotype x Rs interaction p = 0.85).

Every captured spike is drug-free. All 93 cells of this set were recorded in sessions where a
drug was later washed on, and only runs recorded before any of it reached the cell are read:
`data/drug_free_runs.csv` lists them per cell, derived from each drug folder's catalogue and
notebook with three tests applied at once (series position at or before t = 0, rig clock at or
before the t = 0 run, and a run number strictly below the run the notebook marks '(drug on)').
No AxoGraph capture file is consulted; the spike is found, aligned and windowed from the raw
recording by `capture_action_potentials.py`. The set holds 84 captured cells, 40 wild-type and
44 dKO, from sessions 091126, 091426, 091526, 091626, 092326, 092526, 092826, 092926, 093026 and
100226; nine cells are dropped, six on the Rs ceiling and three for whole-recording quality
(listed in `data/cell_properties_and_exclusions.csv` with their reasons).

## Definitions

**Threshold** is the first sample of a spike's own contiguous rising phase at which dV/dt
reaches 20 mV/ms. Searching backwards from peak dV/dt instead finds the *last* crossing,
which is wrong for a spike carrying a prepotential; the code walks back to the foot of the
contiguous rise and takes the first crossing within it. Traces are aligned so that t = 0 is
threshold.

**Amplitude** is threshold to peak, **rate of rise** is the maximum of the first derivative,
and **repolarisation rate** is its minimum.

**Rising-phase components** follow published definitions (PMID: 40662949; see also
PMID: 22443507, 18204443). The **somatic component** is the maximum of the first derivative.
The **AIS component** is the value of the first derivative at the trough of the second
derivative occurring during the rising phase before it.

Note that the somatic component and the rate of rise are the same measurement; they
correlate at r = 0.9997 and differ by about 1% of the mean. The decomposition reports the
somatic component alongside the AIS component, which is why both names appear.

The second derivative only says *where* along the rising phase to look. The number reported
is always a first derivative. `rising_phase_method_figure.py` draws this on a single spike.

### Locating the trough

The trough is an **interior local minimum** of d2V/dt2 between threshold and the somatic
component, required to stand at least two standard deviations clear of the noise in d2V/dt2,
measured per trace over a quiet millisecond preceding the spike. Where more than one
candidate qualifies, the one with the **largest dV/dt** is taken, and it counts only if that
dV/dt reaches **15% of the somatic peak**.

The prominence criterion is necessary because d2V/dt2 is a second derivative taken across
roughly sixteen samples. Taking instead the single most negative sample of d2V/dt2 across
the window does not work: on these recordings that sample usually sits at the window's edge,
where the trace is still leaving its pre-spike trajectory, so a genuine trough further along
is never examined.

Selecting among qualifying troughs on **depth** does not work either, which is what the two
criteria above replace. d2V/dt2 grows in absolute magnitude through the upstroke, so the most
negative candidate is biased towards the earliest one. On these recordings that put the
landmark on a ripple at the foot of the spike in eight neurons, which reported an AIS
component of 11 to 41 mV/ms, 1 to 6% of the somatic peak, against 16 to 63% for every other
neuron; those traces rise monophasically and have no shoulder to find. Selecting on dV/dt
fixes the mislocation, and the ratio floor takes over the job of rejecting spurious troughs,
which is what lets the prominence bar come down from three standard deviations to two.

Resolution rate of the three rules on this dataset, wild-type and *Pten;Raptor* dKO:

| rule | wild-type | dKO |
|---|---|---|
| most negative sample of d2V/dt2 | 40% | 30% |
| local minimum, 3 SD, deepest | 90% | 77% |
| local minimum, 2 SD, largest dV/dt, >= 0.15 of somatic (used here) | 88% | 73% |

## Input

- AxoGraph `.axgd` current-clamp recordings, read via `neo.rawio.AxographRawIO`. Place them
  in `raw recordings/`. Only the capture step needs them; everything downstream reads the
  captures and tables already in `analysis/`, so the figures and statistics reproduce
  **without** the recordings.
- `data/cells.json` — the cells to analyse, as `{"cell id": "genotype"}`.
- `data/cell_properties_and_exclusions.csv` — per cell: series resistance, membrane
  resistance, capacitance, and whether the cell is excluded.
- `data/drug_free_runs.csv` — which runs of each cell were recorded before any drug reached it.

### Why drug_free_runs.csv exists

Every cell of this set comes from a session in which a drug was later washed on, so the run
that is read has to be chosen, and chosen on evidence rather than on which runs someone
happened to analyse. `data/drug_free_runs.csv` lists, per cell, the runs that pass three tests
at once in the cell's own drug folder: series position at or before t = 0, rig clock at or
before the start of the t = 0 run, and a run number strictly below the run the notebook
marks '(drug on)'. The third test is the one that bites - two cells have '(drug on)' written
against the very run the paired drug analysis calls t = 0, and for those the run before it
is listed instead. Where a cell has more than one drug-free rheobase run they are pooled and
ordered by injected current, as repeats of the same cell. No AxoGraph capture file is read
anywhere in this pipeline; the capture is made fresh from the raw recording.

## Output (written into `analysis/`)

- `AP captures [absolute|baselined] - <genotype>.axgx` — the captured action potentials,
  threshold-aligned, in absolute mV or baselined to threshold. Open in AxoGraph and use
  *Utilities > Group Transforms > Phase Plot*.
- `ap_properties.csv` — one row per neuron: the source recording and step, amplitude,
  threshold, peak and minimum dV/dt, upstroke samples, series resistance.
- `rising_phase_components.csv` — AIS and somatic components per neuron, with the reason
  where a trough could not be resolved.
- Figure panels and the phase-plot overlay, as PNG at 500 dpi and vector PDF.

## Requirements

```
pip install numpy scipy pandas statsmodels matplotlib openpyxl neo
```

`neo` is only needed by the capture step, which reads raw `.axgd` files.

## Usage

Run in order. Only the first step needs the raw recordings.

```
python capture_action_potentials.py        # capture and align one spike per neuron
python rising_phase_components.py          # AIS and somatic components
python graph_ap_properties.py              # the six panels
python peak_dvdt_vs_series_resistance.py   # rate of rise against series resistance
python phase_plot_overlay.py               # overlaid phase plots
python phase_plot_mean_sem.py              # mean +- SEM phase plot (Figure 2g)
python ahp_amplitude_location.py           # fAHP amplitude and where it is read
python rising_phase_method_figure.py       # how the two components are measured
```

## Statistics

Each neuron contributes a single action potential, so genotypes are compared with Welch's
unequal-variance t test. Where a dataset gives several spikes per neuron, a mixed-effects
model with a random intercept for cell is the appropriate comparison instead.

## The AxoGraph step (manual)

The overlaid phase plot in the figure was made in AxoGraph rather than by these scripts.
Open `analysis/AP captures baselined - <genotype>.axgx`; all traces in a file share one
column name, so AxoGraph reads them as a single group of episodes. *Utilities > Group
Transforms > Phase Plot* creates the phase plot, and the two genotypes can then be combined
in one window. `phase_plot_overlay.py` renders the same thing directly, which is useful
because it puts the axis limits under your control.

Two things to know before publishing an AxoGraph phase plot:

- AxoGraph places **dV/dt on the x axis and membrane potential on the y axis**, transposed
  from the conventional presentation used by `phase_plot_overlay.py`.
- With the source in volts against a seconds time axis, the derivative column is written as
  millivolts per second but labelled `V s^-1`, so the displayed numbers are 1000x the value
  in V/s. Check the axis scale against the reported peak dV/dt before the figure goes out.

Note also that AxoGraph autoscales to the widest trace, so a single fast neuron can stretch
the dV/dt axis and compress the repolarising half of the loop where the fAHP difference
lies. Setting the axis manually, and saying so in the legend, is preferable to removing the
cell.

## Mean phase plot

`phase_plot_overlay.py` draws every neuron. `phase_plot_mean_sem.py` draws one averaged
trajectory per genotype with a standard error bar hung off it, which is the presentation used
where the point is the difference between the group means rather than the spread of the cells.

A phase plot is a parametric curve and cannot be averaged along either axis: the rising and
falling limbs pass through the same voltage twice, so averaging within voltage bins mixes
them. Averaging is done in time instead. Every capture is already aligned on its own
threshold and baselined to it, so sample k of every trace refers to the same moment of the
spike. The mean trajectory is therefore the mean voltage at sample k against the mean dV/dt at
sample k, and the bar is the standard error of dV/dt across neurons at that same sample.

Error bars are spaced by **arc length along the trajectory, not by time**. One bar per
acquired sample gives a comb that is sparse on the upstroke and crowded on the downstroke,
because the spike crosses 80 mV in about 0.4 ms and then takes several milliseconds to return:
at 200 kHz that is roughly eighty samples for the whole rising limb against well over a
thousand for the fall. Interpolating between samples to place the bars evenly is legitimate
here because the signal is band-limited at 30 kHz and so is fully determined by the 200 kHz
samples; no bar asserts more than the recording contains.

Type is sized for the panel as it will sit on the page, so the labels look oversized when the
file is viewed alone and correct once placed. Everything adjustable - axis wording and limits,
tick positions, the font sizes, the line weights, and the size, position and time compression
of the trace inset - is a named constant in one block at the top of the script.

Note that the x axis is Vm - Vth, so zero on it is threshold rather than 0 mV absolute.

## Acquisition requirements

Resolving the rising-phase components is limited by **sampling rate, not by recording
quality**. Acquire at **200 kHz or higher behind a 30 to 40 kHz Bessel filter**.

Whether a trough is resolvable is unrelated to noise in the second derivative (p = 0.21)
and, under the rule used here, to how finely the rising phase is sampled (35.2 versus 40.5
samples between threshold and peak dV/dt, p = 0.25). Series resistance is marginally higher
in the spikes where no trough resolved (25.6 versus 23.0 MOhm, p = 0.05). No spike in this
dataset carries fewer than 25 samples across the rising phase.

| samples across the rising phase | 25-29 | 30-34 | 35-39 | 40-44 | >= 45 |
|---|---|---|---|---|---|
| trough resolved | 63% (n = 19) | 90% (n = 30) | 89% (n = 19) | 100% (n = 5) | 55% (n = 11) |

The earlier deepest-trough rule did show a strong association with sample count (37.6 versus
29.9 samples, p = 2 x 10^-5, rising monotonically across the table above). That association
was largely manufactured by the artefact the rule carried: the more finely a slow spike is
sampled, the more opportunity a ripple at its foot has to be the deepest candidate and be
accepted. Once the landmark is required to be a genuine shoulder, the association disappears
and the spikes that fail are the ones that rise monophasically, at any sampling rate.

The case for 200 kHz therefore does not rest on that table. It rests on the quantity being
measured: the AIS-to-somatic separation has a median of about 85 microseconds here, which at
80 kHz is crossed by roughly seven samples, too few to place a local minimum of a second
derivative at all.

Reliable detection needs roughly 35 to 40 samples across the rising phase. At the
AIS-to-somatic separations measured here (median about 85 microseconds in the spikes where
both were resolved) that corresponds to at least 200 kHz; at 80 kHz the same rising phase
is crossed by about sixteen samples and a trough resolves in well under half of spikes. The
filter has to pass the second derivative, so 30 to 40 kHz rather than the 20 kHz that is
adequate for spike counting and amplitude.

**This has a consequence for group comparisons.** A trough is not resolvable in every spike,
and the spikes in which it resolves are not a random subset. In this dataset wild-type spikes
carry 39.6 +/- 2.0 samples across the rising phase and Pten;Raptor dKO spikes 33.3 +/- 1.3,
and a trough resolved in 88% and 73% of them. The AIS component did not differ between
genotypes (228 versus 247 mV/ms, p = 0.25), but that comparison rests on the subsets in
which a trough resolved, so it is reported with that caveat rather than as a clean null.

## Reusing this on other data

These scripts were written for one dataset and **will not run unmodified on another**. The
algorithms transfer; the plumbing does not. What has to be replaced:

| what | where | why |
|---|---|---|
| `data/cells.json` | repository | the cell list and genotype of every cell to analyse |
| `data/cell_properties_and_exclusions.csv` | repository | series resistance and per-cell exclusion flags. **No script here generates it** — supply a CSV with at least `cell`, `Rs`, `exclude` |
| `data/drug_free_runs.csv` | repository | which runs of each cell to read: the drug-free ones. Built from the drug folders' catalogues and notebooks; for a drug-free dataset, list every run |
| cell-name pattern | `capture_action_potentials.py` | assumes `MMDDYYNnnnAA` filenames |
| pulse parsing | `capture_action_potentials.py` | reads step onset, width, amplitude and increment from the `Pulse #n :` block of the AxoGraph notes |
| genotype labels | throughout | hard-coded as `Uninfected` and `dKO`, with output files named `Uninfected` and `Pten Raptor dKO` |

The two steps that transfer with only the table above changed are
`capture_action_potentials.py` and `rising_phase_components.py`, which is where the analysis
actually lives.

## Notes

Development of this code was assisted by an AI tool under author direction and validation;
see `AI assistance.md`.

## Citation / availability

The source recordings are large and are not included here; they are available on request.
`data/drug_free_runs.csv` records which run of each neuron was read, so a reader with the
recordings can reproduce every number in `analysis/` by running the scripts in the order above.

## License

Released under the MIT License (see `LICENSE`).
