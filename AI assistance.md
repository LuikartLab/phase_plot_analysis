# Provenance / AI-assisted development

## Summary

This repository contains analysis scripts that capture action potentials from AxoGraph
current-clamp recordings and analyse their waveform as phase-plane plots.

The scripts were developed through an iterative, tool-assisted workflow: I (the repository
author) used Claude (Anthropic) as a coding assistant to draft and refine them, then tested
them against the recordings, inspected the captured traces in AxoGraph, reported errors and
disagreements, and requested corrections until the outputs matched the intended analysis.

The assistant did not run the electrophysiology experiments or decide the biological
interpretation. I am responsible for verifying correctness, maintaining the code, and
interpreting results.

## Scripts covered

- `capture_action_potentials.py`
- `rising_phase_components.py`
- `graph_ap_properties.py`
- `peak_dvdt_vs_series_resistance.py`
- `phase_plot_overlay.py`
- `rising_phase_method_figure.py`

## Development process (high level)

1. **Reading and writing AxoGraph files**
   Worked out the `.axgx` container format so captured action potentials could be written
   back in a form AxoGraph opens and groups correctly. The decisive detail is that column 0
   must be a type-9 series column; a type-7 column 0 is plotted as data.

2. **Threshold definition and alignment**
   Traces were initially aligned at the peak, then at threshold. A trace with a prepotential
   revealed that searching backwards from peak dV/dt finds the *last* criterion crossing
   rather than the first; corrected to walk back to the foot of the contiguous rise and take
   the first crossing within it.

3. **Choosing which action potential to analyse**
   Rheobase was replaced by the first spike of the first step evoking at least four spikes,
   after checking that this shortens the latency to the captured spike and removes a
   genotype difference in that latency.

4. **Attributing recordings to cells**
   Reading every raw run of a cell can anchor it on a run recorded under a drug, or on an
   earlier abandoned recording saved under the same filename. The run each cell is read
   from is therefore named explicitly in `data/drug_free_runs.csv`, built from the
   recording clock and the experimental notebook so that only runs made before any drug
   reached the neuron are used. No AxoGraph capture file is consulted; the spike is found,
   aligned and windowed from the raw recording.

5. **Locating the AIS landmark**
   The first implementation took the most negative sample of the second derivative and
   required it to be interior. Inspection of an overlaid phase plot showed a visible
   shoulder in many traces the rule rejected; the most negative sample usually sits at the
   window edge. Corrected to the deepest interior local minimum with a noise-scaled
   prominence threshold, which roughly tripled the yield.

6. **Series resistance and detectability**
   Every waveform measure was checked against series resistance before being interpreted,
   and the dependence of AIS detectability on sampling rather than on recording quality was
   established explicitly, including the consequence that detectability cannot be compared
   between groups whose spikes differ in speed.

## How to cite / acknowledge

Recommended language:

> "This code was developed by the repository author with iterative assistance from Claude
> (Anthropic) for drafting and refactoring."
