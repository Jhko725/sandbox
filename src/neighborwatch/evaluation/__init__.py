"""The evaluation of a model: the metric contract, the reference, the shared rollouts
and the metrics."""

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
from .reference import EvaluationReference as EvaluationReference
from .rollouts import forecast as forecast, Rollouts as Rollouts
