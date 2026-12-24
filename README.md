# goldprobe

Measure annotator quality from hidden gold items: items with a known answer, seeded into ordinary
work. goldprobe scores each annotator with exact intervals and shrinkage across annotators, watches
each one with a sequential test that stops as soon as the evidence is enough, says how many gold
items a fixed test needs, and looks for signs that the gold set has leaked or been memorised.

## Why this is hard

An annotator sees few gold items, so the raw score says little: 18 correct of 20 is compatible
with any true accuracy from 0.68 to 0.99 (exact 95 % interval). With many annotators the lowest
score is low by chance alone. If 40 annotators all have a true accuracy of 0.9 and each answers 20
gold items, the chance that at least one of them scores 15 or fewer is 0.83. Looking at the
running score after every answer and acting when it dips makes false alarms more likely still,
unless the stopping rule was designed for repeated looks.

The gold set also fails in its own ways. A wrong gold answer punishes the careful annotators. A
small pool means the same items come round again and are remembered. Answers get passed on. Some
annotators learn to tell gold items from ordinary ones and take care only there. Each of these
makes gold accuracy say something different from the quality of the ordinary work.

## Install

```
pip install git+https://github.com/vipul21435/goldprobe
```

Python 3.10 or later, no runtime dependencies.

## Quickstart

The examples use `examples/judgements.csv`, written by the built-in simulator: 30 annotators each
label 240 items, one in five of them drawn from a pool of 30 gold items. The simulator plants
faults and says which.

```
$ goldprobe simulate --seed 3 --out examples/judgements.csv
Wrote 7200 rows to examples/judgements.csv (seed 3). Planted: weak annotators a26, a27; gold spotters a24; wrong gold answer g013; hard gold item g004; leaked gold item g011.
```

Score the annotators against a required accuracy of 0.85 (the output goes on with the table of
all 30 annotators, shown further down):

```
$ goldprobe score examples/judgements.csv --threshold 0.85 | head -n 23
30 annotators, 30 gold items, 1412 answers to gold items.

Annotators whose upper bound is below 0.85
annotator    raw  upper bound (95 %)        p  q (BH)  flagged
---------  -----  ------------------  -------  ------  -------
a26        0.574               0.697  5.2e-06  0.0002  yes
a27        0.654               0.763   0.0004  0.0054  yes

2 of 30 annotators flagged at a false discovery rate of 0.05 (Benjamini-Hochberg).

Gold items, hardest first (8 of 30)
item  gold  answers  correct  accuracy  expected        p   q (BH)  top wrong answer  its count  verdict
----  ----  -------  -------  --------  --------  -------  -------  ----------------  ---------  ----------
g013  A          35       10     0.286      31.4  2.5e-18  7.6e-17  B                        25  check gold
g004  A          39       21     0.538      34.6  1.9e-08  2.8e-07  D                        16  hard
g012  D          50       43     0.860      44.5   0.2990   0.9903  B                         6  -
g010  C          55       48     0.873      48.8   0.4315   0.9903  D                         4  -
g025  C          48       42     0.875      42.7   0.4375   0.9903  D                         5  -
g016  C          43       38     0.884      37.9   0.6006   0.9903  D                         5  -
g021  D          53       47     0.887      46.6   0.6372   0.9903  B                         5  -
g022  C          36       32     0.889      31.5   0.6706   0.9903  A                         4  -

Most answers agree on one other label for g013: check the gold answer.
```

Both weak annotators are flagged, and the item whose recorded answer is wrong is told apart from
the item that is merely hard. The command exits with status 1 because it has findings. The rest
of the output gives every annotator's raw accuracy with two intervals and the shrunk estimate:

```
$ goldprobe score examples/judgements.csv --threshold 0.85 | sed -n '25,31p;55,59p'
Shrinkage prior fitted by maximum likelihood: Beta(15.67, 1.97), mean 0.889, worth 17.6 answers.

Accuracy on gold items (95 % intervals)
annotator  gold  correct    raw  Clopper-Pearson  Jeffreys        shrunk  shrunk interval  own weight
---------  ----  -------  -----  ---------------  --------------  ------  ---------------  ----------
a01          41       32  0.780  0.624 to 0.894   0.638 to 0.885   0.813  0.705 to 0.901         0.70
a02          60       50  0.833  0.715 to 0.917   0.724 to 0.911   0.846  0.758 to 0.917         0.77
a26          47       27  0.574  0.422 to 0.717   0.432 to 0.708   0.660  0.541 to 0.770         0.73
a27          52       34  0.654  0.509 to 0.780   0.519 to 0.772   0.713  0.602 to 0.812         0.75
a28          36       32  0.889  0.739 to 0.969   0.757 to 0.961   0.889  0.793 to 0.957         0.67
a29          53       46  0.868  0.747 to 0.945   0.758 to 0.939   0.873  0.787 to 0.940         0.75
a30          46       41  0.891  0.764 to 0.964   0.778 to 0.957   0.891  0.804 to 0.954         0.72
```

Watch each annotator as the gold answers arrive, and stop as soon as the evidence is enough
(annotators who fail are listed first; the 18 who pass are cut off here):

```
$ goldprobe monitor examples/judgements.csv --p0 0.9 --p1 0.75 | head -n 30
Sequential test of accuracy 0.9 (acceptable) against 0.75 (unacceptable), nominal alpha 0.05 and beta 0.05.
A correct answer adds -0.1823 to the log likelihood ratio and a wrong one +0.9163; fail at 2.9444 or more, pass at -2.9444 or less.
From the start, 17 correct in a row pass and 4 wrong in a row fail.

Exact operating characteristic
true accuracy  P(pass)  P(fail)  mean gold items  median  90th percentile
-------------  -------  -------  ---------------  ------  ---------------
        0.675   0.0038   0.9962             18.9      17               35
        0.750   0.0442   0.9558             32.5      25               65
        0.825   0.4224   0.5776             58.5      44              119
        0.900   0.9629   0.0371             39.3      35               71
        0.975   1.0000   0.0000             20.0      17               29

30 annotators: 4 fail, 8 undecided, 18 pass.

Decision per annotator
annotator  decision   after gold items  wrong by then  gold seen  log ratio  correct in a row to pass  wrong in a row to fail
---------  ---------  ----------------  -------------  ---------  ---------  ------------------------  ----------------------
a01        fail                     35              9         41      3.506                         -                       -
a12        fail                      7              4         43      3.118                         -                       -
a26        fail                      6              4         47      3.301                         -                       -
a27        fail                     18              6         52      3.310                         -                       -
a02        undecided                60             10         60      0.047                        17                       4
a07        undecided                45              6         45     -1.613                         8                       5
a08        undecided                43              5         43     -2.347                         4                       6
a16        undecided                43              5         43     -2.347                         4                       6
a20        undecided                50              7         50     -1.426                         9                       5
a28        undecided                36              4         36     -2.169                         5                       6
a29        undecided                53              7         53     -1.973                         6                       6
a30        undecided                46              5         46     -2.894                         1                       7
```

The weak annotators fail after 6 and 18 gold items. Two others fail as well, a01 and a12, and the
cause is the gold set: each of them was shown the wrongly keyed item g013 twice and both times
answered B, the label most annotators give it. With that item's rows taken out, only the planted
pair fails:

```
$ grep -v ',g013,' examples/judgements.csv > fixed.csv
$ goldprobe monitor fixed.csv --p0 0.9 --p1 0.75 | sed -n '14p'
30 annotators: 2 fail, 6 undecided, 22 pass.
```

How many gold items would a fixed test need, and what share of a workload of 400 items is that?

```
$ goldprobe plan --p0 0.9 --p1 0.75 --workload 400
Fixed test: show each annotator 55 gold items and flag those with at most 45 correct.
Chance of flagging an annotator at accuracy 0.9: 0.0444 (limit 0.05). Chance of flagging one at 0.75: 0.9112 (target 0.9).

Power dips below the target again for some larger n; it holds for every n from 59 to 110, the range checked.

Share of a workload of 400 items: 55 gold items, 13.8 %.

Gold items needed, by target power
power  gold items  flag at most    size  real power  stable from  share of workload
-----  ----------  ------------  ------  ----------  -----------  -----------------
  0.8          40            32  0.0419      0.8180           44  10.0 %
  0.9          55            45  0.0444      0.9112           59  13.8 %
 0.95          70            58  0.0441      0.9561           74  17.5 %
 0.99         101            85  0.0432      0.9903          106  25.2 %

Sequential alternative (see `goldprobe monitor`, alpha 0.05, beta 0.1): on average 29.7 gold items at accuracy 0.9 and 29.4 at 0.75; 90 % of tests stop within 55 and 58 items. Its real error rates are 0.0372 and 0.0912.
```

Look for exposure of the gold set (the last table goes on for all 30 annotators):

```
$ goldprobe exposure examples/judgements.csv | head -n 28
Findings: repeat trend, item g011, annotator a24.

Accuracy by the number of times the annotator has been shown the gold item
showing  answers  correct  accuracy  Jeffreys interval
-------  -------  -------  --------  -----------------
1            702      592     0.843  0.815 to 0.869
2            417      386     0.926  0.898 to 0.948
3            188      181     0.963  0.928 to 0.983
4+           105       97     0.924  0.861 to 0.963

Repeat trend within annotator and item: z = 3.59, one-sided p = 0.0002 (78 annotator-item pairs with both a correct and a wrong answer).

First-time accuracy on a gold item as it is used more (5 of 30 items tested)
item  first answers  correct  earlier half  later half       p  q (BH)  flagged
----  -------------  -------  ------------  ----------  ------  ------  -------
g011             25       20         0.583       1.000  0.0005  0.0164  yes
g024             23       19         0.636       1.000  0.0487  0.7301  no
g020             22       20         0.818       1.000  0.1299  0.9000  no
g012             25       22         0.750       1.000  0.1365  0.9000  no
g026             20       19         0.900       1.000  0.1500  0.9000  no

Circulation trend over all gold items: z = -1.09, one-sided p = 0.8618 (29 items with both a correct and a wrong answer).

Gold accuracy against agreement with the other annotators (median gap +0.013)
annotator  gold accuracy  agreement on ordinary items     gap  excess over median      z        p   q (BH)  flagged
---------  -------------  ---------------------------  ------  ------------------  -----  -------  -------  -------
a24        0.918 (45/49)  0.557 (102/183)              +0.361              +0.348   4.51  3.2e-06  9.7e-05  yes
a27        0.654 (34/52)  0.454 (84/185)               +0.200              +0.187   2.38   0.0086   0.1170  no
```

All three planted exposures show: repeated gold items are answered better the second time, the
leaked item g011 goes from 58 % to 100 % among first-time answers, and a24 is 92 % accurate on
gold items while agreeing with colleagues on only 56 % of ordinary ones.

`score`, `monitor`, `plan` and `exposure` take `--format json` or `--format markdown`, and the
three that read a file accept `-` for standard input. `python -m goldprobe` works as well, and
`goldprobe <command> --help` lists the options.

## How it works

**Intervals for one annotator.** With k correct of n gold answers, the Clopper-Pearson interval
is exact: its lower limit L solves P(X >= k | L) = alpha / 2 and its upper limit U solves
P(X <= k | U) = alpha / 2 for X binomial(n, p). Both are beta quantiles, L = B(alpha / 2; k, n - k + 1)
and U = B(1 - alpha / 2; k + 1, n - k). Its coverage is never below the nominal level and usually
above it. The Jeffreys interval takes the alpha / 2 and 1 - alpha / 2 quantiles of
Beta(k + 1/2, n - k + 1/2), with the lower limit set to 0 when k = 0 and the upper to 1 when
k = n; it is shorter and its coverage is close to nominal on average. The beta distribution
function is computed from its continued fraction and inverted by bracketed Newton steps, in pure
Python.

**Shrinkage across annotators.** Each annotator's true accuracy is taken as a draw from
Beta(a, b), so the count correct is beta-binomial with probability
C(n, k) B(k + a, n - k + b) / B(a, b). The two parameters are fitted by maximum likelihood over
all annotators (Nelder-Mead on the logit of the mean and the log of a + b, from three starting
points). An annotator's posterior is Beta(a + k, b + n - k). The shrunk estimate is its mean,

    (a + k) / (a + b + n) = w (k / n) + (1 - w) a / (a + b),   w = n / (n + a + b),

so an annotator with few gold answers is pulled further towards the group mean. The column
"own weight" is w, and the shrunk interval is the equal-tailed interval of the posterior. When
the likelihood is no better than that of a single shared accuracy, the data show no spread
between annotators beyond binomial noise; goldprobe says so and reports the pooled accuracy for
everyone.

**Flags.** For a required accuracy t, each annotator gets the exact one-sided p-value
p = P(X <= k | n, t). It is below alpha exactly when the one-sided Clopper-Pearson upper bound at
confidence 1 - alpha is below t, which is the bound the table prints. Across m annotators the
Benjamini-Hochberg step-up procedure sorts the p-values, finds the largest r with
p(r) <= r q / m, and flags the r smallest; the adjusted value q(i) = min over j >= i of
m p(j) / j is printed as "q (BH)". Flags rest on the exact test and never on the shrunk values.

**Gold items.** For each gold item the expected number of correct answers is the sum, over the
answers it received, of that annotator's shrunk accuracy on the other gold items,
(a + k - x) / (a + b + n - r), where r and x are the annotator's answers and correct answers on
this item (with a single annotator there is no fitted prior and a = b = 1/2). The p-value is the exact probability of this few correct answers for a sum of
independent trials with those chances (computed by convolution), corrected across items by
Benjamini-Hochberg. The verdict follows this table:

| condition | verdict |
| --- | --- |
| at least `--min-responses` answers, and one label other than the gold has more than half of them | check gold |
| otherwise: q at most the false discovery rate, or fewer than half of the answers correct | hard |
| otherwise | - |

**Sequential test.** Wald's sequential probability ratio test decides between an acceptable
accuracy p0 and an unacceptable accuracy p1 < p0. After n gold answers with w wrong, the log
likelihood ratio of p1 against p0 is

    w ln((1 - p1) / (1 - p0)) + (n - w) ln(p1 / p0).

The annotator fails when it reaches ln((1 - beta) / alpha) and passes when it falls to
ln(beta / (1 - alpha)); otherwise the test goes on. alpha is the nominal chance of failing an
annotator at p0 and beta that of passing one at p1. Because the ratio moves in steps and jumps
over the thresholds, the real chances differ from the nominal ones; Wald's inequalities bound
them by alpha / (1 - beta) and beta / (1 - alpha). goldprobe computes the real values: the
probability of every undecided state (n, w) is carried forward one answer at a time, which gives
the probability of each decision and the whole distribution of the stopping time for any true
accuracy, with no simulation error. In the quickstart the nominal 5 % risks are really 3.7 % at
0.9 and 4.4 % at 0.75. `--max-items` truncates the test; whoever is undecided by then stays
undecided and the table gains a column for that probability.

**Fixed test.** The test "flag when at most c of n gold answers are correct" has size
P(X <= c | n, p0) and power P(X <= c | n, p1). For each n the largest c with size at most alpha is
used, and `plan` returns the smallest n whose power reaches the target. Because c is a whole
number, power as a function of n is saw-toothed and can fall below the target again just above
that n. The column "stable from" is the smallest n from which every n meets the target, checked
up to twice the first solution (or 50 beyond it, if that is more).

**Exposure.** Rows are taken in time order. Two trends are rank-sum tests. In a sequence of n
answers of which k are correct, let W be the sum of the positions of the correct ones. If time
does not matter, every placement of the k correct answers is equally likely, E[W] = k (n + 1) / 2
and Var[W] = k (n - k) (n + 1) / 12.

- Repeat trend: one sequence per annotator and gold item, holding that annotator's successive
  answers to that item. The statistic is the sum of W - E[W] over the sequences divided by the
  square root of the summed variances, referred to the normal distribution, one-sided.
- Circulation trend: one sequence per gold item, holding each annotator's first answer to it in
  the order given. Each item with at least `--min-answers` first answers gets its own p-value,
  P(W >= observed), exact by counting subsets for up to 40 answers, and the items are corrected
  by Benjamini-Hochberg. A pooled statistic over all items is formed as for the repeat trend.

The third check compares an annotator's gold accuracy k / n with their agreement m / N on
ordinary items, where an answer agrees when it equals the most common answer of the other
annotators on that item (items with fewer than two other answers, or a tie, are left out for
that annotator). Honest annotators also show a gap, since the majority is sometimes wrong, so the
baseline d is the median gap over all annotators. The statistic is

    z = (k / n - m / N - d) / sqrt(p (1 - p) / n + a (1 - a) / N),
    a = (k + m - n d) / (n + N),   p = a + d,

with the variance evaluated under the hypothesis that the gap equals the baseline (for d = 0
this is the pooled two-proportion z-test). One-sided p-values are corrected across annotators by
Benjamini-Hochberg.

`exposure` reports a finding, and exits with status 1, when a pooled trend has p at most
`--alpha` or when an item or an annotator is flagged after correction.

**Checks on simulated data.** The simulator draws each annotator's accuracy from a beta
distribution (mean 0.92), makes a wrong answer the item's one confusable label with probability
0.7 and any wrong label otherwise, and plants
the faults named in the quickstart: two weak annotators (accuracy 0.5), one annotator who is 97 %
accurate on gold items and 60 % on ordinary ones, one gold item with a wrong recorded answer, one
hard gold item, one gold item that starts hard and is answered correctly by nearly everyone after
its tenth showing, and a 50 % chance that an annotator who has seen a gold item before repeats its
recorded answer. Over 200 seeds:

```
$ python examples/recovery.py 200
200 simulations with the default settings (seeds 0 to 199)

| planted fault | check | found | flagged without the fault | mean false share |
| --- | --- | --- | --- | --- |
| weak annotator | score, all answers | 318 of 400 | 2 of 5600 annotators, 0 of them with a drawn accuracy of 0.85 or more | 0.000 |
| weak annotator | score --first-only | 345 of 400 | 18 of 5600 annotators, 4 of them with a drawn accuracy of 0.85 or more | 0.007 |
| wrong gold answer | score, verdict check gold | 200 of 200 | 0 items | - |
| leaked gold item | exposure, item trend | 144 of 200 | 14 items | 0.041 |
| gold spotter | exposure, gold gap | 199 of 200 | 4 of 5400 other annotators, and 52 of 400 weak ones | 0.010 |
| remembered repeats | exposure, repeat trend | 195 of 200 runs | - | - |
```

The last column is the share of a run's flags that are false, averaged over the runs; it stays
below the 0.05 the procedures aim for. One in five weak annotators escapes when all answers are
counted, because remembered repeats lift their gold accuracy; counting first answers only finds
more of them with fewer answers. The same memory gives weak annotators a real gap between gold
and ordinary work, which is why 52 of them are flagged by the gap check. A leaked item is found
in 72 % of the runs: a gold item in the example file has 23 first-time answers on average, and
that is little evidence. These figures describe this simulator, which builds in the effects the checks look
for; they are no substitute for a study on real annotation logs.

**Tests.** The suite cross-checks the beta and binomial functions, both intervals, the one-sided
bound and the exact test against scipy and statsmodels, the Benjamini-Hochberg values against
statsmodels, the beta-binomial likelihood and its maximum against scipy, the rank-sum p-values
against scipy's exact Mann-Whitney test, the gap statistic against statsmodels' two-proportion
test, the fixed plan against exhaustive search, and the sequential test's exact operating
characteristic against enumeration of every answer sequence and against seeded simulation.
Wald's inequalities are checked as a property over random tests.

## Input formats

One row per answer, as JSON lines (`.jsonl`, `.ndjson`, `.json`) or CSV with a header (`.csv`;
`.tsv` for tabs). A file with another name, and standard input, is read as JSON lines when it
starts with `{` and as CSV otherwise.

| field | meaning |
| --- | --- |
| `annotator` | who answered |
| `item` | which item |
| `label` | the answer given; rows with an empty label are counted and left out |
| `gold` | the known answer, on gold items only; empty or absent on ordinary items |

```
{"annotator": "ann", "item": "q17", "label": "spam", "gold": "spam"}
{"annotator": "bob", "item": "q17", "label": "ham", "gold": "spam"}
{"annotator": "ann", "item": "m204", "label": "ham"}
```

The known answers can instead come from a second file with `item` and `gold` fields, passed as
`--gold FILE`. `--annotator-col`, `--item-col`, `--label-col` and `--gold-col` rename the
fields. Rows are taken to be in time order; `--order-col NAME` sorts them by a field first (as
numbers when every value is one, as text otherwise). Labels are compared as exact strings after
trimming, or without regard to case with `--ignore-case`. An item counts as a gold item when any
of its rows, or the gold file, gives it an answer; two different answers for one item are an
error.

A malformed file stops the run with the file name and line number, for example:

```
$ goldprobe score broken.jsonl
goldprobe: error: broken.jsonl: line 2: not valid JSON (Expecting value)
```

## Python API

```python
from goldprobe import Sprt, clopper_pearson, exposure, find_plan, load, score
from goldprobe.special import binom_cdf

clopper_pearson(18, 20)                    # (0.683..., 0.987...)
1 - (1 - binom_cdf(15, 20, 0.9)) ** 40     # 0.828..., the second figure of the introduction

data = load("examples/judgements.csv")     # or from_rows(list_of_dicts)
result = score(data, threshold=0.85)
result.fit                                 # BetaBinomialFit(alpha=..., beta=..., ...)
result.flagged                             # list of AnnotatorScore
result.suspect_items                       # list of ItemScore with verdict "check gold"

test = Sprt(p0=0.9, p1=0.75, alpha=0.05, beta=0.05)
test.run([True, True, False, True])        # SprtRun(decision="undecided", ...)
test.oc(0.9)                               # exact P(pass), P(fail), mean and distribution of items

find_plan(p0=0.9, p1=0.75, alpha=0.05, power=0.9)   # FixedPlan(n=55, flag_at_most=45, ...)
exposure(data).findings                    # ["repeat trend", "item g011", "annotator a24"]
```

`examples/quickstart.py` runs these on the bundled file:

```
$ python examples/quickstart.py
prior Beta(15.67, 1.97), mean 0.889
a26: 27/47 correct, raw 0.574, shrunk 0.660, upper bound 0.697, q = 0.0002
a27: 34/52 correct, raw 0.654, shrunk 0.713, upper bound 0.763, q = 0.0054
g013: gold A, but 25 of 35 answers say B
a01: failed the sequential test after 35 gold items
a12: failed the sequential test after 7 gold items
a26: failed the sequential test after 6 gold items
a27: failed the sequential test after 18 gold items
at accuracy 0.9 the test fails 0.0371 of annotators, after 39.3 gold items on average
fixed test: 55 gold items, flag at most 45 correct
exposure findings: repeat trend, item g011, annotator a24
```

Other entry points: `jeffreys`, `upper_bound`, `lower_tail_p`, `benjamini_hochberg`,
`fit_beta_binomial`, `best_test`, `pooled_trend`, `sequence_p`, `majority_agreement`, `simulate`
and `load_gold`.

## Exit codes

| code | meaning |
| --- | --- |
| 0 | the command ran and has nothing to report |
| 1 | a finding: `score` flagged an annotator or marked a gold item "check gold"; `monitor` failed an annotator; `exposure` raised a signal; `plan` needs more gold items than the workload holds |
| 2 | a usage error or an input file that could not be read |

## Limits

- Gold accuracy is accuracy on the gold items. It transfers to ordinary work only as far as the
  gold items resemble it in difficulty and cannot be told apart from it.
- The intervals and tests treat an annotator's gold answers as independent trials with one
  success chance. Items differ in difficulty and repeated showings of one item are dependent.
  `--first-only` removes the repeats at the cost of fewer answers.
- A wrong or ambiguous gold answer lowers the score of everyone who meets it. `score` reports
  such items but does not remove them; fix the gold set and run again, as in the quickstart.
- Benjamini-Hochberg controls the expected share of false flags for independent or positively
  dependent tests. Exact p-values are discrete, which makes the procedure conservative. The
  threshold accuracy is a single number: an annotator just below it is rarely flagged.
- The shrinkage prior is one beta distribution fitted to the same annotators it is applied to.
  With few annotators it is poorly determined, and the shrunk intervals ignore that uncertainty.
  A separate cluster of poor annotators is pulled towards the majority.
- "check gold" is a majority rule. It needs enough answers to mean anything, and annotators who
  copy one another would trigger it as well. The expected count for an item uses the accuracy
  estimated from the same data.
- The sequential test decides between two accuracies and promises nothing for values between
  them. It gives one decision per annotator; starting it again after every pass raises the
  chance of an eventual false fail. It assumes a constant accuracy, so a slow decline is
  detected late.
- The fixed plan is one-sided and checks the stability of power only over a limited range above
  the first solution.
- The exposure checks trust the order of the rows. Honest learning on the job produces the same
  rising trends as memorising or leaking, and the checks cannot tell them apart. A leak that
  happened before the first answer in the file leaves no trend. The per-item test needs many
  first-time answers: with 23 per item on average it found the simulated leak in 72 % of runs.
- The gold gap uses a normal approximation and treats the median gap as known. Agreement with
  the majority is a rough stand-in for accuracy, and it breaks down when most annotators are
  poor or when few ordinary items are shared between annotators.
- Normal approximations replace the exact computation for a rank-sum sequence of more than 40
  answers and for a gold item with more than 1000 answers.
- The recovery figures come from the tool's own simulator. No real annotation log was analysed.
- Labels are compared as whole strings: no partial credit, no multi-label or span answers.
- A file ending in `.json` is read as JSON lines, one object per line.
- goldprobe looks only at known-answer items. It does not combine several annotators' labels
  into one ([labelfuse](https://github.com/vipul21435/labelfuse) does), fit a rater model to
  rubric scores ([raterfit](https://github.com/vipul21435/raterfit)) or plan the inspection of a
  finished batch ([qasample](https://github.com/vipul21435/qasample)).

## References

- C. J. Clopper and E. S. Pearson, "The use of confidence or fiducial limits illustrated in the
  case of the binomial", Biometrika 26(4), 1934, 404-413.
- L. D. Brown, T. T. Cai and A. DasGupta, "Interval estimation for a binomial proportion",
  Statistical Science 16(2), 2001, 101-133 (the Jeffreys interval and its end-point rule).
- Y. Benjamini and Y. Hochberg, "Controlling the false discovery rate: a practical and powerful
  approach to multiple testing", Journal of the Royal Statistical Society, Series B 57(1), 1995,
  289-300.
- Y. Benjamini and D. Yekutieli, "The control of the false discovery rate in multiple testing
  under dependency", Annals of Statistics 29(4), 2001, 1165-1188 (positive dependence).
- A. Wald, "Sequential tests of statistical hypotheses", Annals of Mathematical Statistics
  16(2), 1945, 117-186.
- H. B. Mann and D. R. Whitney, "On a test of whether one of two random variables is
  stochastically larger than the other", Annals of Mathematical Statistics 18(1), 1947, 50-60
  (the rank-sum distribution).
- J. A. Nelder and R. Mead, "A simplex method for function minimization", The Computer Journal
  7(4), 1965, 308-313.
- NIST Digital Library of Mathematical Functions, [section 8.17](https://dlmf.nist.gov/8.17)
  (the incomplete beta function and its continued fraction).

## Development

```
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/ruff check .
.venv/bin/pytest -q --cov=goldprobe --cov-report=term-missing
```

The suite has 177 tests and covers 99 % of the lines (measured with the commands above on
Python 3.12; it also passes on Python 3.10). scipy, statsmodels and numpy are needed only by the
tests. `python examples/recovery.py 200` reruns the simulation table and takes under a minute.

MIT licence. Copyright (c) 2026 Vipul Raj Jha.
