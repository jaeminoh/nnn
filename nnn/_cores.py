from typing import Union

import jax
import jax.numpy as jnp
import numpy as np
import equinox as eqx
from beartype import beartype
from jaxtyping import ArrayLike, Float, jaxtyped, Array
from tqdm import trange


class DynamicalCore:
    """Numerical implementation of a physical model.

    Attributes:
        Nx: Number of spatial grid points
        dt: Time step size
        inner_steps: Number of substeps between observations
    """

    def __init__(
        self,
        *,
        Nx: int,
        dt: float,
        inner_steps: int,
    ) -> None:
        self.Nx = Nx
        self.dt = dt
        self.inner_steps = inner_steps
        self._step = jax.jit(self._step)  # compile

    def __call__(self, u: Float[ArrayLike, "..."]):
        """Compute time derivative."""
        raise NotImplementedError

    def _step(self, u0: Float[ArrayLike, "..."]):
        """Single time step."""
        raise NotImplementedError

    def observe(self, u: Float[ArrayLike, "..."]):
        """Apply observation operator."""
        raise NotImplementedError

    def forecast(self, u0: Float[ArrayLike, "*Nx"]) -> Float[Array, "*Nx"]:
        """Repeated application of the `_step` for `self.inner_steps` times.

        Args:
            u0: Initial state

        Returns:
            Forecast state after inner_steps
        """

        def scan_fn(u, _):
            u_next = self._step(u)
            return u_next, None

        u0, _ = jax.lax.scan(scan_fn, u0, None, length=self.inner_steps)
        return u0

    def solve(
        self,
        u0: Float[ArrayLike, " *Nx"],
        tt: Float[ArrayLike, " Nt"],
    ):
        """Solve initial value problem following the time discretization `tt`.

        Args:
            u0: Initial condition
            tt: Time points

        Returns:
            Solution trajectory at times tt[1:]
        """
        ulist = [u0]
        for _ in tt[1:] - tt[:-1]:
            ulist.append(self.forecast(ulist[-1]))
        return np.stack(ulist[1:])


class ObservationOperator:
    pass


class NudgingTerm(eqx.Module):
    pass


class Filter:
    """
    This class defines how to combine:
    1) Dynamical Core
    2) Observation Operator
    3) Nudging term
    to produce analyses.
    Also this class defines loss function to train the nudging term.

    Attributes:
        model: Dynamical model
        observe: Observation operator
        mean: Normalization mean
        std: Normalization standard deviation
    """

    def __init__(
        self,
        model: DynamicalCore,
        observe: ObservationOperator,
        mean: Union[ArrayLike, float] = 0.0,
        std: Union[ArrayLike, float] = 1.0,
    ) -> None:
        self.model = model
        self.observe = observe
        self.mean = mean
        self.std = std
        self.unroll = jax.jit(self._unroll)  # compile

    def analysis(
        self,
        net: NudgingTerm,
        u_f: Float[ArrayLike, " *Nx"],
        y: Float[ArrayLike, " *No"],
    ) -> Float[Array, " *Nx"]:
        """Compute analysis from forecast and observation.

        Args:
            net: Nudging network
            u_f: Forecast state
            y: Observation

        Returns:
            Analysis state
        """
        b_in = (u_f - self.mean) / self.std
        return (
            u_f
            + net(b_in, y - self.observe(u_f)) * self.model.dt * self.model.inner_steps
        )

    def _scan_fn(
        self,
        net: NudgingTerm,
        u0: Float[ArrayLike, " *Nx"],
        y: Float[ArrayLike, " *No"],
    ) -> tuple[Float[Array, " *Nx"], Float[Array, " 2 *Nx"]]:
        """Single forecast-analysis cycle for scan.

        Args:
            net: Nudging network
            u0: Current state
            y: Observation

        Returns:
            Analysis state and stacked [forecast, analysis]
        """
        u_f = self.model.forecast(u0)
        u_a = self.analysis(net, u_f, y)
        return u_a, jnp.stack([u_f, u_a])

    @jaxtyped(typechecker=beartype)
    def _unroll(
        self,
        net: NudgingTerm,
        u0: Float[ArrayLike, " *Nx"],
        yy: Float[ArrayLike, " Nt *No"],
    ) -> tuple[Float[ArrayLike, " Nt *Nx"], Float[ArrayLike, " Nt *Nx"]]:
        """
        Fast (differentiable) for-loop for forecast and analysis.
        Returns `u_f` and `u_a`.

        The number of iterations, the number of rows of `out` and `yy` are the same.
        """
        _, out = jax.lax.scan(lambda u0, y: self._scan_fn(net, u0, y), u0, yy)
        return out[:, 0], out[:, 1]

    @jaxtyped(typechecker=beartype)
    def _compute_loss(
        self,
        net: NudgingTerm,
        u0: Float[ArrayLike, " *Nx"],
        uu: Float[ArrayLike, " Nt ..."],
        yy: Float[ArrayLike, " Nt ..."],
    ):
        u_f, u_a = self.unroll(net, u0, yy)
        j0 = u_a[0] - uu[0]
        j1 = u_f[1:] - uu[1:]
        # tt = jnp.arange(yy.shape[0] - 1)
        return j0, j1

    @jaxtyped(typechecker=beartype)
    def compute_loss(
        self,
        net: NudgingTerm,
        u0: Float[ArrayLike, " Ne *Nx"],
        uu: Float[ArrayLike, " Ne Nt *Nx"],
        yy: Float[ArrayLike, " Ne Nt *No"],
    ) -> Float[ArrayLike, ""]:
        """
        Loss function motivated by the 4DVAR method.

        **args**
        - net: neural network
        - u0: initial conditions of an ensemble
        - yy: observations of an ensemble

        **returns**
        - loss: mean squared error of the fit
        """
        j0, j1 = jax.vmap(lambda u0, uu, yy: self._compute_loss(net, u0, uu, yy))(
            u0, uu, yy
        )
        return (j0**2).mean() + (j1**2).mean()

    def test(
        self,
        net: NudgingTerm,
        u0: Float[ArrayLike, " *Nx"],
        yy: Float[ArrayLike, " Nt *No"],
    ) -> tuple[Float[ArrayLike, " Nt *Nx"], Float[ArrayLike, " Nt *Nx"]]:
        """Test the filter on a single trajectory."""
        pbar = trange(yy.shape[0])
        # warm up
        scan_fn = jax.jit(lambda u0, y: self._scan_fn(net, u0, y))
        _, _ = scan_fn(u0, yy[0])

        u_f = []
        u_a = [u0]
        for it in pbar:
            _, out = scan_fn(u_a[-1], yy[it])
            u_f.append(out[0])
            u_a.append(out[1])

        return jnp.stack(u_f), jnp.stack(u_a[1:])
