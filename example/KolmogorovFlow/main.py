import equinox as eqx
import jax
import matplotlib.pyplot as plt
import numpy as np
import optax
import seaborn as sns
import xarray as xr

from make_data import KolmogorovFlow
from nnn import Filter
from nnn.nudgings import NNNTerm, LinearTerm
from nnn.observation import UniformSubsample
from nnn.utils import DataLoader, Optimization, test_on, rmse
from nnn.enkf import EnsembleKalmanFilter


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
):
    path = "data/KolmogorovFlow"
    fname = f"{path}/{filter_type}_Noise{noise_level}Obs{sensor_every}Rank{rank}"
    print(f"""
=============================
          Configurations:
          filter_type: {filter_type}
          inner_steps: {inner_steps}
          noise_level: {noise_level}
          sensor_every: {sensor_every}
          rank: {rank}
          lr0: {lr0}
          epoch: {epoch}
          include_training: {include_training}
          unroll_length: {unroll_length}
          """)

    model = KolmogorovFlow(inner_steps=inner_steps)

    if filter_type == "nonlinear":
        net = NNNTerm(
            num_spatial_dims=2,
            Nx=64,
            stride=sensor_every,
            num_channels=rank,
        )

    elif filter_type == "linear":
        net = LinearTerm(
            d_in=2,
            Nx=64,
            sensor_every=sensor_every,
        )

    observe = UniformSubsample(num_spatial_dims=2, sensor_every=sensor_every)
    filter = Filter(model=model, observe=observe)
    data_loader = DataLoader(path, observe, noise_level=noise_level)

    if include_training:
        opt = Optimization(lr0=lr0, algorithm=optax.adam, epoch=epoch)
        train_data = data_loader.load_train(unroll_length=10, max_ens_size=200)
        net, _ = opt.solve(fname, filter, net, train_data)
    else:
        net = eqx.tree_deserialise_leaves(f"{fname}.eqx", net)
        # loss_traj = np.ones((epoch // 100,))

    uu = test_on(
        f"{path}/test", filter, net, data_loader=data_loader, unroll_length=5000
    )
    uu.save(fname + "_test")

    print(f"""
          RMSE:  {rmse(uu.forecast, uu.reference)}
          nRMSE: {rmse(uu.forecast, uu.reference, normalize=True)}
=============================""")

    # transform the trajectory into real-space and wrap in xarray for plotting
    tt = uu.tt[1:]
    spatial_coord = np.arange(64) * 2 * np.pi / 64  # same for x and y
    # No = 64 // sensor_every
    # obs_coord = np.arange(No) * 2 * np.pi / No
    coords = {"time": tt[999::1000], "x": spatial_coord, "y": spatial_coord}
    # obs_coords = {"time": tt[999::1000], "x": obs_coord, "y": obs_coord}

    def plotting(uu, type: str, coords=coords):
        if type == "baseline":
            d = uu.baseline
        elif type == "observation":
            d = uu.observation
        elif type == "forecast":
            d = uu.forecast
        elif type == "reference":
            d = uu.reference
        elif type == "base_vs_ref":
            d = uu.baseline - uu.reference
        elif type == "obs_vs_ref":
            d = uu.observation - jax.vmap(model.observe)(uu.reference)
        elif type == "forecast_vs_ref":
            d = uu.forecast - uu.reference
        data = xr.DataArray(d[999::1000], dims=["time", "x", "y"], coords=coords)
        data.plot.imshow(col="time", col_wrap=5, cmap=sns.cm.icefire, robust=True)
        plt.savefig(f"{fname}_{type}.pdf")

    """
    for t, c in zip(
        [
            "baseline",
            "observation",
            "forecast",
            "reference",
            "base_vs_ref",
            "obs_vs_ref",
            "forecast_vs_ref",
        ],
        [coords, obs_coords, coords, coords, coords, obs_coords, coords],
    ):
        plotting(t, coords=c)
    """


def enkf(
    noise_level: float,
    sensor_every: int = 1,
    num_ensembles: int = 20,
    inner_steps: int = 10,
):
    model = KolmogorovFlow(inner_steps=inner_steps)
    observation_operator = UniformSubsample(
        num_spatial_dims=2, sensor_every=sensor_every
    )

    us = np.load("data/KolmogorovFlow/test.npz")["sol"]
    ys = jax.vmap(observation_operator)(us)
    ys += np.random.standard_normal(ys.shape) * noise_level
    u0 = us[0]
    u0 += np.random.standard_normal(u0.shape) * noise_level
    P = np.eye(u0.size) * 100

    @jax.jit
    def hx(u):
        return observation_operator(u.reshape(u0.shape)).ravel()

    @jax.jit
    def fx(u, dt):
        return model.forecast(u.reshape(u0.shape)).ravel()

    enkf = EnsembleKalmanFilter(
        x=u0,
        P=P,
        dim_z=ys[0].size,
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

    analyses = np.stack(analyses).squeeze()
    print(f"""
          RMSE:  {rmse(analyses, us)}
          nRMSE: {rmse(analyses, us, normalize=True)}
          =============================""")


if __name__ == "__main__":
    import fire

    fire.Fire({"enkf": enkf, "nudging": nudging})
