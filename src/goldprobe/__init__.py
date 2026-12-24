"""goldprobe: annotator quality from hidden gold (known-answer) items."""

from .data import Columns, Dataset, InputError, Judgement, from_rows, load, load_gold
from .exposure import (
    ExposureResult,
    GapRow,
    ItemTrend,
    ShowingRow,
    Trend,
    exposure,
    majority_agreement,
    pooled_trend,
    sequence_p,
)
from .intervals import (
    benjamini_hochberg,
    clopper_pearson,
    jeffreys,
    lower_tail_p,
    upper_bound,
)
from .plan import FixedPlan, best_test, critical_count, find_plan
from .score import AnnotatorScore, ItemScore, ScoreResult, score
from .shrink import BetaBinomialFit, beta_binomial_loglik, fit_beta_binomial
from .simulate import Simulation, simulate
from .sprt import Sprt, SprtOC, SprtRun

__version__ = "0.1.0"

__all__ = [
    "AnnotatorScore",
    "BetaBinomialFit",
    "Columns",
    "Dataset",
    "ExposureResult",
    "FixedPlan",
    "GapRow",
    "InputError",
    "ItemScore",
    "ItemTrend",
    "Judgement",
    "ScoreResult",
    "ShowingRow",
    "Simulation",
    "Sprt",
    "SprtOC",
    "SprtRun",
    "Trend",
    "__version__",
    "benjamini_hochberg",
    "best_test",
    "beta_binomial_loglik",
    "clopper_pearson",
    "critical_count",
    "exposure",
    "find_plan",
    "fit_beta_binomial",
    "from_rows",
    "jeffreys",
    "load",
    "load_gold",
    "lower_tail_p",
    "majority_agreement",
    "pooled_trend",
    "score",
    "sequence_p",
    "simulate",
    "upper_bound",
]
