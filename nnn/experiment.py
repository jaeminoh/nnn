from typing import Optional
import equinox as eqx
import numpy as np
import optax
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt

import nnn
from nnn.nudgings import NNNTerm, LinearTerm
from nnn.utils import DataLoader, Optimization, test_on, rmse


def run_nudging_experiment(
    model,
    observe,
    data_path: str,
    Nx: int,
    filter_type: str = "nonlinear",
    noise_level: float = 0.5,
    sensor_every: int = 1,
    rank: int = 20,
    lr0: float = 1e-3,
    epoch: int = 300,
    include_training: bool = True,
    unroll_length: int = 10,
    test_unroll_length: Optional[int] = None,
    num_spatial_dims: int = 1,
    additional_tests: Optional[list[tuple[str, int]]] = None,
    max_num_samples: Optional[int] = None,
    config_extras: Optional[dict] = None,
    save_results: bool = True,
) -> dict:
    """Run a complete nudging experiment with training and testing.

    Args:
        model: Dynamical model (Lorenz96, Kursiv, etc.)
        observe: Observation operator
        data_path: Path to data directory
        Nx: State dimension
        filter_type: 'linear' or 'nonlinear'
        noise_level: Observation noise standard deviation
        sensor_every: Observation subsampling rate
        rank: Network rank/channels
        lr0: Learning rate
        epoch: Training epochs
        include_training: Whether to train or load existing model
        unroll_length: Training sequence length
        test_unroll_length: Test sequence length (default: unroll_length * 40)
        num_spatial_dims: 1D or 2D problem
        additional_tests: Additional test cases as [(suffix, length), ...]
        config_extras: Extra configuration to print

    Returns:
        Dictionary with test results and metrics
    """
    if test_unroll_length is None:
        test_unroll_length = unroll_length * 40

    fname = f"{data_path}/{filter_type}_Noise{noise_level}Obs{sensor_every}Rank{rank}"

    # Print configuration
    config = {
        "filter_type": filter_type,
        "noise_level": noise_level,
        "sensor_every": sensor_every,
        "rank": rank,
        "lr0": lr0,
        "epoch": epoch,
        "include_training": include_training,
        "unroll_length": unroll_length,
    }
    if config_extras:
        config.update(config_extras)

    print("=" * 50)
    print("Configurations:")
    for key, val in config.items():
        print(f"  {key}: {val}")
    print("=" * 50)

    # Create filter
    filter = nnn.Filter(model=model, observe=observe)

    # Create network
    if filter_type == "nonlinear":
        net = NNNTerm(
            stride=sensor_every,
            Nx=Nx,
            num_channels=rank,
            num_spatial_dims=num_spatial_dims,
        )
    elif filter_type == "linear":
        net = LinearTerm(
            d_in=num_spatial_dims,
            Nx=Nx,
            sensor_every=sensor_every,
        )
    else:
        raise ValueError(f"Unknown filter type: {filter_type}")

    # Load data
    data_loader = DataLoader(data_path, observe, noise_level=noise_level)

    # Training
    if include_training:
        opt = Optimization(lr0=lr0, algorithm=optax.adam, epoch=epoch)

        train_data = data_loader.load_train(
            unroll_length=unroll_length, max_num_samples=max_num_samples
        )
        net, loss_traj = opt.solve(fname, filter, net, train_data)
    else:
        net = eqx.tree_deserialise_leaves(f"{fname}.eqx", net)
        loss_traj = np.ones((epoch // 100,))

    # Test on training set
    # uu_train = test_on(
    #     f"{data_path}/train",
    #     filter,
    #     net,
    #     data_loader=data_loader,
    #     unroll_length=test_unroll_length,
    # )
    # visualize(uu_train, loss_traj, fname=fname + "_train")

    # Test on test set
    uu_test = test_on(
        f"{data_path}/test",
        filter,
        net,
        data_loader=data_loader,
        unroll_length=test_unroll_length,
    )
    if save_results:
        uu_test.save(fname + "_test")
    # visualize(uu_test, loss_traj, fname=fname + "_test")

    results = {"test": uu_test, "loss_traj": loss_traj}

    # Additional tests if specified
    if additional_tests:
        for suffix, length in additional_tests:
            uu = test_on(
                f"{data_path}/test",
                filter,
                net,
                data_loader=data_loader,
                unroll_length=length,
            )
            if save_results:
                uu.save(f"{fname}_{suffix}")
            # visualize(uu, loss_traj, fname=f"{fname}_{suffix}")
            results[suffix] = uu

    # Print final metrics
    print("\nFinal Results:")
    print(f"  RMSE:  {rmse(uu_test.forecast, uu_test.reference):.2e}")
    print(f"  nRMSE: {rmse(uu_test.forecast, uu_test.reference, normalize=True):.2e}")
    print("=" * 50)

    return results


def plot_error_comparison(uu, fname: str, title: Optional[str] = None):
    """Plot relative L2 error comparison."""
    plt.figure()
    norm_reference = jax.vmap(jnp.linalg.norm)(uu.reference)
    err_baseline = (
        jax.vmap(jnp.linalg.norm)(uu.baseline - uu.reference) / norm_reference
    )
    err_forecast = (
        jax.vmap(jnp.linalg.norm)(uu.forecast - uu.reference) / norm_reference
    )
    plt.semilogy(uu.tt[1:], err_baseline, label="without assimilation")
    plt.semilogy(uu.tt[1:], err_forecast, "--", label="with assimilation")
    plt.xlabel("time")
    plt.ylabel(r"Relative $L^2$ error")
    if title:
        plt.title(title)
    plt.tight_layout()
    plt.legend()
    plt.savefig(f"{fname}_err.pdf", dpi=300)
    plt.close()
