import equinox as eqx

from ..continuous import AbstractVectorField
from .bijections import AbstractBijection


class TransformedODE(AbstractVectorField):
    """For a base ode dv/dt = f(v) and a bijection u = g(v),
    represent the ODE for u: du/dt = grad(g)*f(v)"""

    ode: AbstractVectorField
    bijection: AbstractBijection

    def vector_field(self, u):
        v = self.bijection.inverse(u)
        _, dv = eqx.filter_jvp(self.bijection, (v,), (self.ode.vector_field(v),))
        return dv

    @property
    def dim(self):
        return self.ode.dim
