import jax
import jax.numpy as jnp
from jaxtyping import Float, ArrayLike, Array, Key

from ._cores import DynamicalCore


class EnsembleTransformKalmanFilter:
    def __init__(
        self,
        model: DynamicalCore,
        observation_operator: Float[Array, " No Nx"],
        noise_level: float,
        inflation: float = 1.0,
        localization: Float[Array, "Nx Nx"] | float = 1,
    ):
        self.model = model
        self.H = observation_operator
        self.noise_level = noise_level
        self.inflation = inflation
        self.localization = localization

    def analysis(
        self, us: Float[Array, "Ne Nx"], y: Float[Array, " No"], key: Key
    ) -> Float[Array, "Ne Nx"]:
        ensemble_size = us.shape[0]

        us_prior = jax.vmap(self.model)(us) + jax.random.normal(key, us.shape) * 0.3
        u_prior = jnp.mean(us_prior, axis=0)
        X = (us_prior - u_prior).T / jnp.sqrt(ensemble_size - 1)
        C = X @ X.T * self.inflation  # multiplicative inflation
        C *= self.localization  # localization
        HX = self.H @ X

        K = (
            C
            @ self.H.T
            @ jnp.linalg.inv(HX @ HX.T + self.noise_level**2 * jnp.eye(HX.shape[0]))
        )
        innovation = y - self.H @ u_prior
        u_posterior = u_prior + K @ innovation

        eig_values, eig_vectors = jnp.linalg.eigh(
            jnp.eye(ensemble_size) + HX.T @ HX / self.noise_level**2
        )
        T_sqrt = eig_vectors @ jnp.diag(1 / jnp.sqrt(eig_values)) @ eig_vectors.T

        X_post = X @ T_sqrt
        us_post = X_post.T + u_posterior
        return us_post


def gaspari_cohn(r: float):
    def f1(r: float):
        return -0.25 * r**5 + 0.5 * r**4 + 0.625 * r**3 - 5 / 3 * r**2 + 1

    def f2(r: float):
        return (
            1 / 12 * r**5
            - 0.5 * r**4
            + 0.625 * r**3
            + 5 / 3 * r**2
            - 5 * r
            + 4
            - 2 / 3 / r
        )

    y = jnp.where(r <= 1, f1(r), f2(r))
    y = jnp.where(r > 2, 0.0, y)
    return y


def periodic_distance(x1: float, x2: float, period: float) -> float:
    diff = jnp.abs(x1 - x2)
    return jnp.minimum(diff, period - diff)


def localization(
    mesh: Float[ArrayLike, " dim"],
    periods: float,
    halfwidth: float,
) -> Float[Array, "dim dim"]:
    """Compute 1D localization matrix using Gaspari-Cohn function.

    Args:
        mesh: Spatial mesh points
        periods: Domain period
        halfwidth: Localization half-width

    Returns:
        Localization matrix
    """
    x_mesh = mesh
    period = periods
    dx = periodic_distance(x_mesh[:, None], x_mesh[None, :], period)
    r = dx / halfwidth
    L = gaspari_cohn(r)
    return L


def localization_2d(
    mesh: tuple[Float[ArrayLike, "..."], Float[ArrayLike, "..."]],
    periods: tuple[float, float],
    halfwidth: float,
) -> Float[Array, "dim dim"]:
    """Compute 2D localization matrix using Gaspari-Cohn function.

    Args:
        mesh: Tuple of (x_mesh, y_mesh) spatial coordinates
        periods: Tuple of (x_period, y_period) domain periods
        halfwidth: Localization half-width

    Returns:
        Localization matrix
    """
    x_mesh, y_mesh = mesh
    x_period, y_period = periods
    dx = periodic_distance(x_mesh.reshape(-1, 1), x_mesh.reshape(1, -1), x_period)
    dy = periodic_distance(y_mesh.reshape(-1, 1), y_mesh.reshape(1, -1), y_period)
    dx = jnp.sqrt(dx**2 + dy**2)
    r = dx / halfwidth
    L = gaspari_cohn(r)
    return L
