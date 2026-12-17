# Evaluation Protocol: Why Subject-Independent Splits

**Added:** December 2026

## The problem with the original evaluation

The capstone report evaluated pain-intensity classifiers with random, class-stratified
cross-validation. The BioVid protocol records several trials per participant, so a
random split places trials from the *same participant* in both the training and the
test folds.

That is not a neutral choice. Physiological signals carry a strong per-participant
fingerprint:

- **ECG** — resting heart rate and RR-interval distribution are individual traits.
- **EDA** — tonic conductance level varies several-fold between people.
- **EMG** — electrode placement and subcutaneous tissue set a per-channel gain.

A classifier does not need to detect pain to score well on a leaky split. It only
needs to recognise *who the trial belongs to*, then exploit that person's baseline.
The reported 30.33% accuracy is therefore an upper bound contaminated by identity
leakage, and the true generalisation number is unknown but lower.

This is the standard criticism in the affective-computing literature on biosignals:
subject-independent evaluation is treated as the only defensible protocol for
within-dataset claims, and cross-dataset evaluation for transfer claims.

## What this repository now does

`evaluate_models` reports three regimes side by side for every model:

1. **Stratified holdout** — reproduces the original protocol.
2. **Stratified k-fold** — the same protocol with variance reduction.
3. **Leave-one-subject-out (LOSO)** — each fold trains on every participant except
   one, and scores that participant's held-out trials.

LOSO metrics are computed by **pooling** predictions across folds before scoring,
not by averaging per-fold scores. With one participant per fold, a fold contains
too few trials for per-fold macro-F1 to be stable, and averaging would silently
weight participants by how many classes they happened to contain.

Rows are sorted by `loso_macro_f1` descending, so the "best model" in
`summary.json` is the one that transfers to an unseen person. The
`optimism_gap_macro_f1` field quantifies how much the leaky protocol flattered it.

## What the synthetic demo shows — and what it does not

Running the demo on the synthetic generator gives a mean optimism gap of about
**0.026 macro-F1** across all model/feature-set combinations, with a maximum of
**0.19** for Nearest Centroid on all features, and several models scoring slightly
*better* under LOSO than on the holdout.

Read that result carefully. It does **not** mean the leakage problem is small.

The synthetic generator injects a per-subject offset and a per-subject channel gain,
so the identity signal is present but weak relative to a clean, low-noise synthetic
waveform. Real BioVid data has far stronger individual differences and far more
noise, which is exactly the regime where a leaky split inflates accuracy most.
Equally, the generator's subject effects are drawn from narrow distributions, so a
held-out subject is not very different from the training subjects — an unrealistically
favourable condition for generalisation.

The honest statement is: **the synthetic demo validates that the LOSO machinery runs
and reports sane numbers. It cannot quantify the leakage, and only the restricted
dataset can.** That is a limitation of the demo, not of the protocol.

## What to report from real data

When the authorised BioVid-style data is available:

- Report LOSO as the **primary** metric. Holdout and k-fold may appear as secondary
  columns for comparison with the original report, never as the headline.
- Report the optimism gap explicitly. A large gap is a finding about the original
  protocol, not an inconvenience.
- Report per-subject accuracy alongside the pooled number. If a handful of
  participants account for most of the correct predictions, pooled macro-F1 hides it.
- Keep the class-balance caveat visible: with 5 pain levels and few trials per
  participant, some folds will be missing classes entirely.

## Next steps in this direction

The proposal identifies four gaps; LOSO evaluation is the first. The remaining three
build on it:

1. ~~Subject-independent evaluation~~ — implemented December 2026.
2. **Cross-dataset transfer** — train on BioVid, evaluate on UNIMIB or DEAP-style data.
3. **Missing-modality robustness** — drop channels at test time and measure decay.
4. **Calibrated uncertainty** — reliability diagrams and expected calibration error
   under LOSO, since a 30% accurate model that knows it is unsure is more useful
   than one that is confidently wrong.
