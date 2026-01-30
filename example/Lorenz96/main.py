import equinox as eqx
import numpy as np
import optax
import jax
import jax.numpy as jnp
import jax.random as jr
import matplotlib.pyplot as plt

import nnn
from nnn.equations import Lorenz96
from nnn.nudgings import NNNTerm, LinearTerm
from nnn.observation import UniformSubsample
from nnn.utils import DataLoader, Optimization, test_on, visualize, rmse


def nudging(
    Nx: int,
    forcing: float,
    noise_level: float,
    filter_type: str = "nonlinear",
    sensor_every: int = 1,
    rank: int = 20,
    lr0: float = 1e-3,
    epoch: int = 300,
    include_training: bool = True,
    test_unroll_length: int = 400,
    unroll_length: int = 5,
):
    path = "data/Lorenz96"
    fname = f"{path}/{filter_type}_Forcing{int(forcing)}Noise{noise_level}Obs{sensor_every}Nx{Nx}"
    print(f"""
          ==============================
          Configurations:
          filter_type: {filter_type}
          forcing: {forcing}
          noise_level: {noise_level}
          sensor_every: {sensor_every}
          rank: {rank}
          Nx: {Nx}
          lr0: {lr0}
          epoch: {epoch}
          include_training: {include_training}
          unroll_length: {unroll_length}
          """)
    assimilation_window = 15
    model = Lorenz96(Nx=Nx, inner_steps=assimilation_window, forcing=forcing)
    observe = UniformSubsample(sensor_every=sensor_every)
    filter = nnn.Filter(model=model, observe=observe)
    if filter_type == "nonlinear":
        net = NNNTerm(
            stride=sensor_every,
            Nx=Nx,
            num_channels=rank,
            num_spatial_dims=1,
        )
    elif filter_type == "linear":
        net = LinearTerm(
            d_in=1,
            Nx=Nx,
            sensor_every=sensor_every,
        )
    data_loader = DataLoader(path, observe, noise_level=noise_level)

    if include_training:
        opt = Optimization(lr0=lr0, algorithm=optax.adam, epoch=epoch)
        train_data = data_loader.load_train(unroll_length=unroll_length)
        # u0, uu, _ = train_data
        # uu = np.concatenate([u0[:,None,:], uu], axis=1)
        # filter.mean = np.mean(uu, axis=(0,1))
        # filter.std = np.std(uu, axis=(0,1)) + 1e-3
        # del u0, uu
        net, loss_traj = opt.solve(fname, filter, net, train_data)
    else:
        net = eqx.tree_deserialise_leaves(f"{fname}.eqx", net)
        loss_traj = np.ones((epoch // 100,))

    uu = test_on(
        f"{path}/train",
        filter,
        net,
        data_loader=data_loader,
        unroll_length=test_unroll_length,
    )
    visualize(uu, loss_traj, fname=fname + "_train")

    uu = test_on(
        f"{path}/test",
        filter,
        net,
        data_loader=data_loader,
        unroll_length=test_unroll_length,
    )
    uu.save(fname + "_test")
    visualize(uu, loss_traj, fname=fname + "_test")

    plt.cla()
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
    plt.tight_layout()
    plt.legend()
    plt.savefig(f"{fname}_err.pdf", dpi=300)

    print(f"""
          RMSE:  {rmse(uu.forecast, uu.reference)}
          nRMSE: {rmse(uu.forecast, uu.reference, normalize=True)}
          =============================""")


def enkf(
    Nx: int,
    forcing: float,
    noise_level: float,
    sensor_every: int = 1,
    num_ensembles: int = 20,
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

    us = np.load("data/Lorenz96/test.npz")["sol"]
    ys = jax.vmap(observation_operator)(us)
    ys += np.random.standard_normal(ys.shape) * noise_level
    u0 = us[0, :]
    u0 += np.random.standard_normal(u0.shape) * noise_level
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
    for u, y in zip(us, ys):
        enkf.update(y, noise_level**2)
        analyses.append(enkf.x_post)
        enkf.predict()


def etkf(
    Nx: int,
    forcing: float,
    noise_level: float,
    sensor_every: int = 1,
    num_ensembles: int = 20,
    inflation: float = 1.0,
    halfwidth: int | None = None,
    seed: int = 29,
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

    us = np.load("data/Lorenz96/test.npz")["sol"]
    ys = jax.vmap(observation_operator)(us)
    ys += np.random.standard_normal(ys.shape) * noise_level
    u0 = us[0, :]
    u0 += np.random.standard_normal(u0.shape) * noise_level
    key, subkey = jr.split(jr.key(seed))

    if halfwidth is None:
        L = 1
    else:
        L = nnn.localization(jnp.arange(Nx), Nx, halfwidth=halfwidth)

    etkf = nnn.EnsembleTransformKalmanFilter(
        model.forecast, observation_operator.get_matrix(u0), noise_level, inflation, L
    )
    _us = u0 + jax.random.normal(subkey, (num_ensembles, Nx))
    analysis = jax.jit(etkf.analysis)

    analyses = []
    for y in ys:
        key, subkey = jr.split(key)
        _us = analysis(_us, y, subkey)
        analyses.append(_us.mean(0))

    analyses = np.stack(analyses).squeeze()

    print(f"""
          RMSE:  {rmse(analyses, us)}
          nRMSE: {rmse(analyses, us, normalize=True)}
          =============================""")


if __name__ == "__main__":
    import fire

    fire.Fire({"enkf": enkf, "etkf": etkf, "nnn": nudging})
