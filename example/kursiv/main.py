import jax
import jax.random as jr
import numpy as np
from tqdm import trange

import nnn
from nnn.equations import Kursiv
from nnn.observation import UniformSubsample
from nnn.utils import rmse, print_device_info
from nnn.experiment import run_nudging_experiment


print_device_info()


def nudging(
    filter_type: str = "nonlinear",
    noise_level: float = 0.5,
    sensor_every: int = 1,
    rank: int = 20,
    lr0: float = 1e-3,
    epoch: int = 300,
    include_training: bool = True,
    unroll_length: int = 10,
    inner_steps: int = 10,
    method: str = "etdrk4",
):
    """Run neural network nudging experiment for Kuramoto-Sivashinsky."""
    model = Kursiv(method=method, inner_steps=inner_steps)
    observe = UniformSubsample(1, sensor_every=sensor_every)

    # Run with multiple test lengths
    additional_tests = [
        ("test1", 1000),
        ("test2", 5000),
    ]

    results = run_nudging_experiment(
        model=model,
        observe=observe,
        data_path="data/kursiv",
        Nx=128,
        filter_type=filter_type,
        noise_level=noise_level,
        sensor_every=sensor_every,
        rank=rank,
        lr0=lr0,
        epoch=epoch,
        include_training=include_training,
        unroll_length=unroll_length,
        test_unroll_length=1000,
        num_spatial_dims=1,
        additional_tests=additional_tests,
        config_extras={"method": method, "inner_steps": inner_steps},
    )

    return results


def enkf(
    noise_level: float,
    sensor_every: int = 1,
    num_ensembles: int = 20,
    inner_steps: int = 10,
    method: str = "etdrk4",
):
    print(f"""
          ==============================
          Configurations:
          noise_level: {noise_level}
          sensor_every: {sensor_every}
          num_ensembles: {num_ensembles}
          """)
    model = Kursiv(method=method, inner_steps=inner_steps)
    observation_operator = UniformSubsample(
        num_spatial_dims=1, sensor_every=sensor_every
    )

    us = np.load("data/kursiv/test.npz")["sol"]
    ys = jax.vmap(observation_operator)(us)
    ys += np.random.standard_normal(ys.shape) * noise_level
    u0 = us[0, :]
    u0 += np.random.standard_normal(u0.shape) * noise_level
    P = np.eye(len(u0)) * 100

    @jax.jit
    def hx(u):
        return observation_operator(u)

    @jax.jit
    def fx(u, dt):
        return model.forecast(u)

    enkf = nnn.EnsembleKalmanFilter(
        x=u0,
        P=P,
        dim_z=u0.size // sensor_every,
        dt=model.dt * model.inner_steps,
        N=num_ensembles,
        hx=hx,
        fx=fx,
    )

    analyses = []
    pbar = trange(len(ys))
    for it in pbar:
        enkf.update(ys[it], noise_level**2)
        analyses.append(enkf.x_post)
        enkf.predict()

    analyses = np.stack(analyses).squeeze()
    print(f"""
          RMSE:  {rmse(analyses, us)}
          nRMSE: {rmse(analyses, us, normalize=True)}
          =============================""")


def etkf(
    noise_level: float,
    sensor_every: int = 1,
    num_ensembles: int = 20,
    inner_steps: int = 10,
    method: str = "etdrk4",
    inflation: float = 1.0,
    halfwidth: int | None = None,
    seed: int = 22,
):
    print(f"""
          ==============================
          Configurations:
          noise_level: {noise_level}
          sensor_every: {sensor_every}
          num_ensembles: {num_ensembles}
          """)
    model = Kursiv(method=method, inner_steps=inner_steps)
    observation_operator = UniformSubsample(
        num_spatial_dims=1, sensor_every=sensor_every
    )

    us = np.load("data/kursiv/test.npz")["sol"]
    ys = jax.vmap(observation_operator)(us)
    ys += np.random.standard_normal(ys.shape) * noise_level
    u0 = us[0, :]
    u0 += np.random.standard_normal(u0.shape) * noise_level

    key, subkey = jr.split(jr.key(seed))

    if halfwidth is None:
        L = 1
    else:
        L = nnn.localization(
            np.linspace(0, 32 * np.pi, 128, endpoint=False), 128, halfwidth=halfwidth
        )

    etkf = nnn.EnsembleTransformKalmanFilter(
        model.forecast, observation_operator.get_matrix(u0), noise_level, inflation, L
    )
    _us = u0 + jax.random.normal(subkey, (num_ensembles, 128))
    analysis = jax.jit(etkf.analysis)

    analyses = []
    pbar = trange(len(ys))
    for it in pbar:
        key, subkey = jr.split(key)
        _us = analysis(_us, ys[it], subkey)
        analyses.append(_us.mean(0))
        if it % 100 == 0:
            if np.isnan(_us).sum() > 0:
                print("NaN detected in ensembles!")
                break

    analyses = np.stack(analyses).squeeze()
    print(f"""
          RMSE:  {rmse(analyses, us)}
          nRMSE: {rmse(analyses, us, normalize=True)}
          =============================""")


if __name__ == "__main__":
    import fire

    fire.Fire({"enkf": enkf, "etkf": etkf, "nnn": nudging})
