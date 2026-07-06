import jax
import jax.random as jr
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import xarray as xr
from tqdm import trange

from make_data import KolmogorovFlow
from nnn.observation import UniformSubsample
from nnn.utils import rmse, print_device_info, DataLoader
from nnn.experiment import run_nudging_experiment
import nnn


print_device_info()


def nudging(
    filter_type: str = "nonlinear",
    noise_level: float = 0.75,
    sensor_every: int = 1,
    rank: int = 20,
    lr0: float = 1e-3,
    epoch: int = 100,
    include_training: bool = True,
    unroll_length: int = 10,
    inner_steps: int = 10,
    max_num_samples: int = 200,
    test_unroll_length: int = 1000,
    save_results: bool = True,
):
    """Run neural network nudging experiment for Kolmogorov Flow."""
    model = KolmogorovFlow(inner_steps=inner_steps)
    observe = UniformSubsample(num_spatial_dims=2, sensor_every=sensor_every)

    results = run_nudging_experiment(
        model=model,
        observe=observe,
        data_path="data/KolmogorovFlow",
        Nx=64,
        filter_type=filter_type,
        noise_level=noise_level,
        sensor_every=sensor_every,
        rank=rank,
        lr0=lr0,
        epoch=epoch,
        include_training=include_training,
        unroll_length=unroll_length,
        test_unroll_length=test_unroll_length,
        num_spatial_dims=2,
        max_num_samples=max_num_samples,
        config_extras={"inner_steps": inner_steps},
        save_results=save_results,
    )

    # Create 2D visualizations
    # uu = results["test"]
    # plot_2d_fields(uu, filter_type, noise_level, sensor_every, rank)

    return results


def plot_2d_fields(uu, filter_type, noise_level, sensor_every, rank):
    """Create 2D field visualizations for Kolmogorov Flow."""
    tt = uu.tt[1:]
    spatial_coord = np.arange(64) * 2 * np.pi / 64
    coords = {"time": tt[999::1000], "x": spatial_coord, "y": spatial_coord}

    def create_xarray(data, type_name, coords=coords):
        """Transform trajectory into xarray DataArray."""
        return xr.DataArray(
            data[999::1000],
            coords=coords,
            dims=["time", "x", "y"],
            name=type_name,
        )

    baseline_da = create_xarray(uu.baseline, "baseline")
    forecast_da = create_xarray(uu.forecast, "forecast")

    # Plot snapshots
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for i, t_idx in enumerate(range(4)):
        baseline_da.isel(time=t_idx).plot(ax=axes[0, i], cmap=sns.cm.icefire)
        axes[0, i].set_title(f"Baseline t={tt[999::1000][t_idx]:.1f}")

        forecast_da.isel(time=t_idx).plot(ax=axes[1, i], cmap=sns.cm.icefire)
        axes[1, i].set_title(f"Forecast t={tt[999::1000][t_idx]:.1f}")

    plt.tight_layout()
    fname = f"data/KolmogorovFlow/{filter_type}_Noise{noise_level}Obs{sensor_every}Rank{rank}"
    plt.savefig(f"{fname}_2d.pdf", dpi=300)
    plt.close()


def enkf(
    noise_level: float,
    sensor_every: int = 1,
    num_ensembles: int = 20,
    inner_steps: int = 10,
    test_unroll_length: int = 1000,
):
    model = KolmogorovFlow(inner_steps=inner_steps)
    observation_operator = UniformSubsample(
        num_spatial_dims=2, sensor_every=sensor_every
    )

    _, u0, us, ys = DataLoader(
        "data/KolmogorovFlow", observation_operator, noise_level=noise_level
    ).load_test("data/KolmogorovFlow/test", test_unroll_length)
    P = np.eye(u0.size)

    @jax.jit
    def hx(u):
        return observation_operator(u.reshape(u0.shape)).ravel()

    @jax.jit
    def fx(u, dt):
        return model.forecast(u.reshape(u0.shape)).ravel()

    enkf = nnn.EnsembleKalmanFilter(
        x=u0.ravel(),
        P=P,
        dim_z=ys[0].size,
        dt=model.dt * model.inner_steps,
        N=num_ensembles,
        hx=hx,
        fx=fx,
    )

    analyses = []
    pbar = trange(len(ys))
    for it in pbar:
        enkf.update(ys[it].ravel(), noise_level**2)
        analyses.append(enkf.x_post)
        enkf.predict()

    analyses = np.stack(analyses).squeeze().reshape(us.shape)
    print(f"""
          RMSE:  {rmse(analyses, us)}
          nRMSE: {rmse(analyses, us, normalize=True)}
          =============================""")
    np.savez("data/kolmogorov_enkf.npz", uu_a=analyses, uu=us)


def etkf(
    noise_level: float,
    sensor_every: int = 1,
    num_ensembles: int = 20,
    inner_steps: int = 10,
    inflation: float = 1.0,
    halfwidth: int | None = None,
    seed: int = 22,
    test_unroll_length: int = 1000,
    save_results: bool = True,
):
    print(f"""
          ==============================
          Configurations:
          noise_level: {noise_level}
          sensor_every: {sensor_every}
          num_ensembles: {num_ensembles}
          """)
    model = KolmogorovFlow(inner_steps=inner_steps)
    observation_operator = UniformSubsample(
        num_spatial_dims=2, sensor_every=sensor_every
    )

    _, u0, us, ys = DataLoader(
        "data/KolmogorovFlow", observation_operator, noise_level=noise_level
    ).load_test("data/KolmogorovFlow/test", test_unroll_length)
    key, subkey = jr.split(jr.key(seed))

    if halfwidth is None:
        L = 1
    else:
        mesh = np.meshgrid(
            np.linspace(0, 2 * np.pi, 64, endpoint=False),
            np.linspace(0, 2 * np.pi, 64, endpoint=False),
            indexing="ij",
        )
        L = nnn.localization_2d(mesh, [2 * np.pi, 2 * np.pi], halfwidth=halfwidth)

    def forecast(u_flat):
        return model.forecast(u_flat.reshape(u0.shape)).ravel()

    etkf = nnn.EnsembleTransformKalmanFilter(
        forecast, observation_operator.get_matrix(u0), noise_level, inflation, L
    )
    _us = u0 + jr.normal(subkey, (num_ensembles,) + u0.shape)
    _us = _us.reshape((num_ensembles, -1))

    analysis = jax.jit(etkf.analysis)
    _ = analysis(_us, ys[0].ravel(), subkey)  # warm-up jitting

    analyses = []
    pbar = trange(len(ys))
    for it in pbar:
        key, subkey = jr.split(key)
        _us = analysis(_us, ys[it].ravel(), subkey)
        analyses.append(_us.mean(0).reshape(u0.shape))
        if it % 100 == 0:
            if np.isnan(_us).sum() > 0:
                print("NaN detected in ensembles!")
                break

    analyses = np.stack(analyses).squeeze()
    print(f"""
          RMSE:  {rmse(analyses, us)}
          nRMSE: {rmse(analyses, us, normalize=True)}
          =============================""")
    if save_results:
        np.savez(f"data/kolmogorov_etkf_{num_ensembles}.npz", uu_a=analyses, uu=us)


if __name__ == "__main__":
    import fire

    fire.Fire({"enkf": enkf, "etkf": etkf, "nnn": nudging})
