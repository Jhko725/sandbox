"""The losses: named weighted terms over one shared prediction of a batch, with the
method of neighborhood evolution chosen apart from the neighborhood discrepancy."""

from .discrepancies import (
    AbstractNeighborhoodDiscrepancy as AbstractNeighborhoodDiscrepancy,
    MMDDiscrepancy as MMDDiscrepancy,
    PairedDisplacementDiscrepancy as PairedDisplacementDiscrepancy,
)
from .evolution import (
    evolve_neighborhood as evolve_neighborhood,
    exact_neighbor_solve as exact_neighbor_solve,
    required_model_class as required_model_class,
)
from .loss import Loss as Loss
from .prediction import Prediction as Prediction, rollout as rollout
from .terms import (
    AbstractTerm as AbstractTerm,
    ConditionalRegularization as ConditionalRegularization,
    JacobianMatchingTerm as JacobianMatchingTerm,
    NeighborhoodTerm as NeighborhoodTerm,
    TrajectoryTerm as TrajectoryTerm,
    UnconditionalRegularization as UnconditionalRegularization,
)
