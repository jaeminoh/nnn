import time
from typing import Union, Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import jaxopt
import matplotlib.pyplot as plt
import numpy as np
import optax
from tqdm import trange
from jaxtyping import Float, ArrayLike, jaxtyped, Scalar
from beartype import beartype as typechecker

from nnn.data_utils import DataLoader, Solution
from nnn import Filter


def _error(u):
    return jnp.linalg.norm(u.ravel())


@jaxtyped(typechecker=typechecker)
def rmse(
    uu_pred: Float[ArrayLike, " Nt *Nx"],
    uu: Float[ArrayLike, " Nt *Nx"],
    normalize: bool = False,
) -> Scalar:
    ee = jax.vmap(_error)(uu_pred - uu)
    if normalize:
        ee = ee / jax.vmap(_error)(uu)
    else:
        ee = ee / np.sqrt(np.prod(uu.shape[1:]))
    return ee.mean()


def test_on(
    train_or_test: str,
    filter: Filter,
    net: eqx.Module,
    data_loader: DataLoader,
    unroll_length: int = 60,
) -> Solution:
    """Test trained filter on data.

    Args:
        train_or_test: Path to test data
        filter: Filter object
        net: Trained neural network
        data_loader: Data loader instance
        unroll_length: Number of time steps

    Returns:
        Solution object with results
    """
    tt, u0, uu_ref, yy = data_loader.load_test(f"{train_or_test}", unroll_length)
    uu_base = filter.model.solve(u0, tt)
    # warm up
    filter.unroll(net, u0, yy[:1])
    tic = time.time()
    uu_f, uu_a = filter.unroll(net, u0, yy)
    toc = time.time()
    print(f"elapsed time: {toc - tic:.3e}s, {unroll_length / (toc - tic):.2f}it/s.")
    uu = Solution(tt, uu_ref, uu_base, uu_f, uu_a, yy)
    return uu


def visualize(
    uu: Solution,
    loss_traj: Union[list, np.ndarray],
    fname: str = "base",
) -> None:
    """Visualize solution quality and learning curve.

    Args:
        uu: Solution object with reference and predicted trajectories
        loss_traj: Training loss trajectory
        fname: Output filename for figure
    """
    plt.cla()
    _, (axs0, axs1) = plt.subplots(ncols=3, nrows=2, figsize=(12, 8))
    plt.suptitle(fname)

    titles = ["Forward Euler", "Forecast"]
    scale = abs(uu.reference).max()
    errors = (
        np.stack([abs(uu.reference - uu.baseline), abs(uu.reference - uu.forecast)])
        / scale
    )
    vmax = errors[1].max()
    for ax, title, error in zip(axs0[:-1], titles, errors):
        ax.imshow(error, vmax=vmax, vmin=0, aspect="auto")
        ax.set_xlabel(r"$x$")
        ax.set_ylabel(r"$t$")
        ax.set_title(f"{title}, max: {error.max():.2e}")

    ax = axs0[-1]
    ax.semilogy(loss_traj)
    ax.set_title(f"Learning Curve, min: {loss_traj.min():.3e}")
    ax.set_xlabel("5 Iterations")

    indices = [15, 30]
    for i, ax in zip(indices, axs1[:-1]):
        ax.plot(uu.tt[1:], uu.reference[:, i], label="Reference", linewidth=3)
        ax.plot(uu.tt[1:], uu.forecast[:, i], ":", label="Forecast", linewidth=2)
        # ax.plot(uu.tt[1:], uu.observation[:, i], "--", label="Observation", linewidth=1)
        ax.set_xlabel(r"$t$")
        ax.set_ylabel(r"$u(x_i)$")
        ax.set_title(f"{i}th position")

    ax = axs1[-1]
    ax.plot(uu.tt[1:], uu.reference[:, 0], label="Reference", linewidth=3)
    ax.plot(uu.tt[1:], uu.forecast[:, 0], ":", label="Forecast", linewidth=2)
    ax.plot(uu.tt[1:], uu.observation[:, 0], "--", label="Observation", linewidth=1)
    ax.legend()
    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"$u(x_i)$")
    ax.set_title(f"{0}th position")

    plt.tight_layout()
    plt.savefig(f"{fname}.pdf", format="pdf")


class Optimization:
    """Training optimization wrapper.

    Attributes:
        epoch: Number of training epochs
        algorithm: Optax optimizer
    """

    def __init__(
        self,
        lr0: float = 1e-3,
        algorithm: type = optax.lion,
        epoch: int = int(2e2),
    ) -> None:
        lr = optax.cosine_decay_schedule(lr0, epoch)
        self.epoch = epoch
        self.algorithm = algorithm(lr)

    def solve(
        self,
        fname: str,
        filter: Filter,
        net: eqx.Module,
        data: tuple,
    ) -> tuple[eqx.Module, np.ndarray]:
        """Run optimization loop.

        Args:
            fname: File name to serialize solution
            filter: Filter object with compute_loss method
            net: Initial neural network parameters
            data: Training data tuple

        Returns:
            Tuple of (optimized network, loss trajectory)
        """
        solver = jaxopt.OptaxSolver(filter.compute_loss, self.algorithm)

        state = solver.init_state(net, *data)
        net, state, loss_traj = _solve(
            solver.update, net, state, *data, maxiter=self.epoch
        )

        eqx.tree_serialise_leaves(f"{fname}.eqx", net)  # save checkpoint
        return net, loss_traj


def _solve(
    solver_step: Callable,
    net: eqx.Module,
    state,
    *args,
    maxiter: int = 200,
):
    """Iterative minimization loop.

    Args:
        solver_step: One step of the optimizer
        net: Initial neural network parameters
        state: Optimizer state (momentum, past gradients, etc.)
        *args: Inputs for optimization objective
        maxiter: Maximum number of iterations

    Returns:
        Tuple of (optimized network, final state, loss trajectory)
    """
    solver_step = jax.jit(solver_step)
    loss_traj = []
    min_loss = np.inf
    for it in (pbar := trange(1, 1 + maxiter)):
        net, state = solver_step(net, state, *args)
        if it % 5 == 0:
            pbar.set_postfix({"loss": f"{(loss := state.value):.3e}"})
            loss_traj.append(loss)
            if np.isnan(loss):
                break
            elif loss < min_loss:
                min_loss = loss
                opt_net = net

    print(f"Done! min_loss: {min_loss:.3e}, final_loss: {state.value:.3e}")
    return opt_net, state, np.stack(loss_traj)


def print_device_info() -> None:
    """Print JAX device and backend information."""
    devices = jax.devices()
    for i, device in enumerate(devices):
        if device.platform == "gpu":
            print(f"GPU Device {i}: {device.device_kind}")
        else:
            print(f"Device {i} is not a GPU: {device.device_kind}")

    print(f"JAX is using the default backend: {jax.default_backend()}")
    print(f"Precision: {jax.numpy.zeros(()).dtype}")
