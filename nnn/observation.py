import jax
import jax.numpy as jnp
from beartype import beartype as typechecker
from jaxtyping import ArrayLike, Float, jaxtyped

from nnn._cores import ObservationOperator


class UniformSubsample(ObservationOperator):
    """Uniform subsampling observation operator.

    Attributes:
        num_spatial_dims: Number of spatial dimensions (1 or 2)
        sensor_every: Subsampling stride
    """

    def __init__(self, num_spatial_dims: int = 1, sensor_every: int = 1) -> None:
        self.num_spatial_dims = num_spatial_dims
        self.sensor_every = sensor_every

    @jaxtyped(typechecker=typechecker)
    def __call__(self, x: Float[ArrayLike, "*Nx"]) -> Float[ArrayLike, "*No"]:
        """Apply observation operator to state.

        Args:
            x: Full state vector

        Returns:
            Subsampled observations
        """
        if self.num_spatial_dims == 1:
            return x[:: self.sensor_every]
        elif self.num_spatial_dims == 2:
            return x[:: self.sensor_every, :: self.sensor_every]

    def _call(self, x_flat: jnp.ndarray, shape: tuple[int, ...]) -> jnp.ndarray:
        """Helper for matrix computation."""
        return self(x_flat.reshape(shape)).ravel()

    def get_matrix(self, x: jnp.ndarray) -> jnp.ndarray:
        """Get observation operator matrix representation.

        Args:
            x: Example state vector

        Returns:
            Observation operator matrix
        """
        eye = jnp.eye(x.size)
        return jax.vmap(self._call, (0, None), -1)(eye, x.shape)
