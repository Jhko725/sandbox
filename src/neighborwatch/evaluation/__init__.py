"""The evaluation of a model: the metric contract, the reference, the shared rollouts,
the metrics, and the evaluation of a run directory."""

from .collect import (
    collect_runs as collect_runs,
    summarize_seeds as summarize_seeds,
)
from .distribution import (
    KLDivergence as KLDivergence,
    MaximumMeanDiscrepancy as MaximumMeanDiscrepancy,
    SinkhornDivergence as SinkhornDivergence,
    SpectralHellinger as SpectralHellinger,
)
from .evaluate import (
    evaluate_run as evaluate_run,
    EvaluationSettings as EvaluationSettings,
    read_evaluation as read_evaluation,
    write_evaluation as write_evaluation,
)
from .lyapunov import LyapunovError as LyapunovError
from .metric import (
    AbstractMetric as AbstractMetric,
    evaluate_model as evaluate_model,
)
from .pointwise import (
    CosineSimilarity as CosineSimilarity,
    FlowMapJacobianError as FlowMapJacobianError,
    JacobianError as JacobianError,
    ValidPredictionTime as ValidPredictionTime,
    VectorFieldError as VectorFieldError,
)
from .reference import (
    EvaluationReference as EvaluationReference,
    LongRun as LongRun,
    LongRunSettings as LongRunSettings,
    ReferenceLongRun as ReferenceLongRun,
)
from .rollouts import forecast as forecast, long_run as long_run, Rollouts as Rollouts
