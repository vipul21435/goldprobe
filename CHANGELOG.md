# Changelog

## 0.1.0 - 2026-12-24

First release.

- `score`: accuracy per annotator on gold items with Clopper-Pearson and Jeffreys intervals,
  empirical-Bayes shrinkage from a beta-binomial prior fitted by maximum likelihood, and flags
  for annotators whose exact upper bound is below a threshold, corrected across annotators by
  Benjamini-Hochberg.
- Gold item difficulty: expected against observed correct answers with an exact p-value, and a
  "check gold" verdict when most answers agree on another label.
- `monitor`: Wald's sequential probability ratio test per annotator, with the decision, the
  number of gold items it took, and exact operating characteristics by dynamic programming.
- `plan`: the smallest exact binomial test that tells an unacceptable accuracy from an
  acceptable one with a given size and power, its share of a workload, and the sequential
  alternative.
- `exposure`: a repeat trend within annotator and item, a per-item and pooled circulation trend
  on first-time answers, and the gap between gold accuracy and agreement with the other
  annotators on ordinary items.
- `simulate`: a seeded simulator that plants weak annotators, a gold spotter, a wrong gold
  answer, a hard item, a leaked item and remembered repeats.
- JSON lines and CSV input with file and line numbers in error messages; text, Markdown and JSON
  output.
