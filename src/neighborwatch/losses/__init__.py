"""The losses: named weighted terms over one shared prediction of a batch, with the
propagation of neighbors chosen apart from the neighborhood discrepancy."""

from .discrepancies import (
    AbstractNeighborhoodDiscrepancy as AbstractNeighborhoodDiscrepancy,
    MMDDiscrepancy as MMDDiscrepancy,
    PairedDisplacementDiscrepancy as PairedDisplacementDiscrepancy,
)
from .loss import Loss as Loss
from .prediction import Prediction as Prediction, rollout as rollout
from .propagation import (
    exact as exact,
    exact_neighbor_solve as exact_neighbor_solve,
    first_order as first_order,
    get_propagation as get_propagation,
    Propagation as Propagation,
    PROPAGATIONS as PROPAGATIONS,
    second_order as second_order,
)
from .terms import (
    AbstractTerm as AbstractTerm,
    ConditionalRegularization as ConditionalRegularization,
    JacobianMatchingTerm as JacobianMatchingTerm,
    JacobianTargets as JacobianTargets,
    NeighborhoodTerm as NeighborhoodTerm,
    TrajectoryTerm as TrajectoryTerm,
    true_system_targets as true_system_targets,
    UnconditionalRegularization as UnconditionalRegularization,
)
