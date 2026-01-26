import jax
import numpy as np

from nnn.equations import Lorenz96
from nnn.enkf import EnsembleKalmanFilter
from nnn.observation import UniformSubsample
from nnn.utils import rmse

l96 = Lorenz96(Nx=40, inner_steps=15, forcing=8)
observation_operator = UniformSubsample(num_spatial_dims=1, sensor_every=1)

xs = np.load("data/Lorenz96/test.npz")["sol"]
zs = jax.vmap(observation_operator)(xs)
zs = zs + np.random.standard_normal(zs.shape) * 0.364

x = xs[0, :]
x+= np.random.standard_normal(x.shape) * 0.364
P = np.eye(len(x))

@jax.jit
def hx(x):
    return observation_operator(x)

@jax.jit
def fx(x, dt):
    return l96.forecast(x)

enkf = EnsembleKalmanFilter(x=x, P=P, dim_z=40, dt=0.15, N=40, hx=hx, fx=fx)

analyses = []
for x, z in zip(xs, zs):
    enkf.update(z, 0.364**2)
    analyses.append(enkf.x_post)
    enkf.predict()

analyses = np.stack(analyses).squeeze()
print(rmse(analyses, xs))
