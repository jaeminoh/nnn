import jax
import jax.random as jr
import equinox as eqx
import numpy as np
import optax
from tqdm import trange

import nnn
from nnn.equations import Kursiv
from nnn.observation import UniformSubsample
from nnn.nudgings import NNNTerm, LinearTerm
from nnn.utils import DataLoader, Optimization, rmse, test_on, visualize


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
    path: str = "data/kursiv"
    fname = f"{path}/{filter_type}_Noise{noise_level}Obs{sensor_every}Rank{rank}"
    print(f"""
          ============================
          Configurations:
          filter_type: {filter_type}
          method: {method}
          inner_steps: {inner_steps}
          noise_level: {noise_level}
          sensor_every: {sensor_every}
          rank: {rank}
          lr0: {lr0}
          epoch: {epoch}
          include_training: {include_training}
          unroll_length: {unroll_length}
          """)
    model = Kursiv(method=method, inner_steps=inner_steps)
    observe = UniformSubsample(1, sensor_every=sensor_every)
    filter = nnn.Filter(model=model, observe=observe)
    if filter_type == "nonlinear":
        net = NNNTerm(
            stride=sensor_every,
            Nx=128,
            num_channels=rank,
            num_spatial_dims=1,
        )
    elif filter_type == "linear":
        net = LinearTerm(
            d_in=1,
            Nx=128,
            sensor_every=sensor_every,
        )
    else:
        raise ValueError(
            f"Unknown filter type! It should be 'nonlinear' or 'linear', but got {filter_type}."
        )

    data_loader = DataLoader(path, observe, noise_level=noise_level)

    if include_training:
        opt = Optimization(lr0=lr0, algorithm=optax.adam, epoch=epoch)
        train_data = data_loader.load_train(unroll_length=10)
        net, loss_traj = opt.solve(fname, filter, net, train_data)
    else:
        net = eqx.tree_deserialise_leaves(f"{fname}.eqx", net)
        loss_traj = np.ones((epoch // 100,))

    uu = test_on(
        f"{path}/train", filter, net, data_loader=data_loader, unroll_length=1000
    )
    visualize(uu, loss_traj, fname=fname + "_train")

    # Test on test sets with different unroll lengths
    uu = test_on(
        f"{path}/test", filter, net, data_loader=data_loader, unroll_length=1000
    )
    uu.save(fname + "_test1")
    visualize(uu, loss_traj, fname=fname + "_test1")

    uu = test_on(
        f"{path}/test", filter, net, data_loader=data_loader, unroll_length=5000
    )
    uu.save(fname + "_test2")
    visualize(uu, loss_traj, fname=fname + "_test2")

    print(f"""
          RMSE:  {rmse(uu.forecast, uu.reference)}
          nRMSE: {rmse(uu.forecast, uu.reference, normalize=True)}
          =============================""")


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
