import time
import numpy as np
import jax
import jax.random as jr

import nnn
from nnn.equations import Lorenz96
from nnn.observation import UniformSubsample
from nnn.utils import rmse, print_device_info, DataLoader
from nnn.experiment import run_nudging_experiment, plot_error_comparison


print_device_info()


def nudging(
    Nx: int = 40,
    forcing: float = 8.0,
    noise_level: float = 0.1854,
    filter_type: str = "nonlinear",
    sensor_every: int = 1,
    rank: int = 20,
    lr0: float = 1e-3,
    epoch: int = 300,
    include_training: bool = False,
    test_unroll_length: int = 400,
    unroll_length: int = 5,
):
    """Run neural network nudging experiment for Lorenz96."""
    assimilation_window = 15
    model = Lorenz96(Nx=Nx, inner_steps=assimilation_window, forcing=forcing)
    observe = UniformSubsample(sensor_every=sensor_every)

    results = run_nudging_experiment(
        model=model,
        observe=observe,
        data_path="data/Lorenz96",
        Nx=Nx,
        filter_type=filter_type,
        noise_level=noise_level,
        sensor_every=sensor_every,
        rank=rank,
        lr0=lr0,
        epoch=epoch,
        include_training=include_training,
        unroll_length=unroll_length,
        test_unroll_length=test_unroll_length,
        num_spatial_dims=1,
        config_extras={"Nx": Nx, "forcing": forcing},
    )

    # Plot error comparison
    fname = f"data/Lorenz96/{filter_type}_Forcing{int(forcing)}Noise{noise_level}Obs{sensor_every}Nx{Nx}"
    plot_error_comparison(results["test"], fname)

    return results


def enkf(
    Nx: int,
    forcing: float,
    noise_level: float,
    sensor_every: int = 1,
    num_ensembles: int = 20,
    test_unroll_length: int = 400,
):
    print(f"""
          ==============================
          Configurations:
          forcing: {forcing}
          noise_level: {noise_level}
          sensor_every: {sensor_every}
          Nx: {Nx}
          num_ensembles: {num_ensembles}
          """)
    model = Lorenz96(Nx=Nx, inner_steps=15, forcing=forcing)
    observation_operator = UniformSubsample(
        num_spatial_dims=1, sensor_every=sensor_every
    )

    _, u0, us, ys = DataLoader(
        "data/Lorenz96", observation_operator, noise_level=noise_level
    ).load_test("data/Lorenz96/test", test_unroll_length)
    P = np.eye(len(u0))

    @jax.jit
    def hx(u):
        return observation_operator(u)

    @jax.jit
    def fx(u, dt):
        return model.forecast(u)

    enkf = nnn.EnsembleKalmanFilter(
        x=u0,
        P=P,
        dim_z=Nx // sensor_every,
        dt=model.dt * model.inner_steps,
        N=num_ensembles,
        hx=hx,
        fx=fx,
    )

    analyses = []
    tic = time.time()
    for u, y in zip(us, ys):
        enkf.update(y, noise_level**2)
        analyses.append(enkf.x_post)
        enkf.predict()
    toc = time.time()

    analyses = np.stack(analyses).squeeze()

    print(f"""
          Elapsed time: {toc - tic:.3e}s, {len(ys) / (toc - tic):.2f}it/s.
          RMSE:  {rmse(analyses, us)}
          nRMSE: {rmse(analyses, us, normalize=True)}
          =============================""")
    np.savez("data/Lorenz96/enkf.npz", uu_a=analyses, uu=us)


def etkf(
    Nx: int,
    forcing: float,
    noise_level: float,
    sensor_every: int = 1,
    num_ensembles: int = 20,
    inflation: float = 1.0,
    halfwidth: int | None = None,
    seed: int = 29,
    test_unroll_length: int = 400,
):
    print(f"""
          ==============================
          Configurations:
          forcing: {forcing}
          noise_level: {noise_level}
          sensor_every: {sensor_every}
          Nx: {Nx}
          num_ensembles: {num_ensembles}
          """)
    model = Lorenz96(Nx=Nx, inner_steps=15, forcing=forcing)
    observation_operator = UniformSubsample(
        num_spatial_dims=1, sensor_every=sensor_every
    )

    _, u0, us, ys = DataLoader(
        "data/Lorenz96", observation_operator, noise_level=noise_level
    ).load_test("data/Lorenz96/test", test_unroll_length)
    key, subkey = jr.split(jr.key(seed))

    if halfwidth is None:
        L = 1
    else:
        L = nnn.localization(np.arange(Nx), Nx, halfwidth=halfwidth)

    etkf = nnn.EnsembleTransformKalmanFilter(
        model.forecast, observation_operator.get_matrix(u0), noise_level, inflation, L
    )

    _us = u0 + jax.random.normal(subkey, (num_ensembles, Nx))
    analysis = jax.jit(etkf.analysis)
    # warmup
    _ = analysis(_us, ys[0], subkey)

    analyses = []
    tic = time.time()
    for y in ys:
        key, subkey = jr.split(key)
        _us = analysis(_us, y, subkey)
        analyses.append(_us.mean(0))
    toc = time.time()

    analyses = np.stack(analyses).squeeze()

    print(f"""
          Elapsed time: {toc - tic:.3e}s, {len(ys) / (toc - tic):.2f}it/s.
          RMSE:  {rmse(analyses, us)}
          nRMSE: {rmse(analyses, us, normalize=True)}
          =============================""")
    np.savez("data/Lorenz96/etkf.npz", uu_a=analyses, uu=us)


if __name__ == "__main__":
    import fire

    fire.Fire({"enkf": enkf, "etkf": etkf, "nnn": nudging})
