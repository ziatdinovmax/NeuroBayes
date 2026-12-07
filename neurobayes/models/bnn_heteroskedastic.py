from typing import List, Optional, Dict, Type
import jax.random as jra
import jax.numpy as jnp
import flax
import numpyro
import numpyro.distributions as dist
from numpyro.contrib.module import random_flax_module

from .bnn import BNN
from ..utils.utils import put_on_device, flatten_params_dict


# Added to the predicted noise variance before taking the square root, so that a
# variance of exactly 0 (e.g. softplus underflow) gives a finite scale and finite
# NUTS gradients instead of sig=0 and NaN gradients.
VARIANCE_EPS = 1e-12


def noise_scale(variance: jnp.ndarray) -> jnp.ndarray:
    """Noise standard deviation from a predicted noise variance."""
    return jnp.sqrt(variance + VARIANCE_EPS)


class HeteroskedasticBNN(BNN):
    """
    Heteroskedastic Bayesian Neural Network for input-dependent observational noise

    The architecture must return (mean, variance), e.g. FlaxMLP2Head or FlaxConvNet2Head.
    The second output is the noise *variance*, the same quantity DeterministicNN's
    'heteroskedastic' loss trains it to be. The "sig" site holds the noise standard
    deviation, sqrt(variance).

    Args:
        architecture: a Flax model returning (mean, variance)
        pretrained_priors (Dict, optional):
            Dictionary with pre-trained weights for the provided model architecture
            (e.g. DeterministicNN(..., loss='heteroskedastic').state.params).
            These weight values will be used to initialize prior distributions in BNN.
    """
    def __init__(self,
                 architecture: Type[flax.linen.Module],
                 pretrained_priors: Optional[Dict[str, Dict[str, jnp.ndarray]]] = None
                 ) -> None:
        super().__init__(architecture, pretrained_priors=pretrained_priors)

    def model(self,
              X: jnp.ndarray,
              y: jnp.ndarray = None,
              pretrained_priors: Dict = None,
              priors_sigma: float = 1.0,
              **kwargs) -> None:
        """Heteroskedastic BNN model"""

        # Pretrained weights keyed by layer name (e.g. 'Dense0', 'VarianceHead')
        pretrained = (flatten_params_dict(self.pretrained_priors)
                      if self.pretrained_priors is not None else None)

        def prior(name, shape):
            if pretrained is not None:
                param_path = name.split('.')
                layer_name = param_path[-2]
                param_type = param_path[-1]  # kernel or bias
                return dist.Normal(pretrained[layer_name][param_type], priors_sigma)
            return dist.Normal(0., priors_sigma)

        input_shape = X.shape[1:] if X.ndim > 2 else (X.shape[-1],)

        net = random_flax_module(
            "nn", self.nn, input_shape=(1, *input_shape), prior=prior)

        # Pass inputs through a NN with the sampled parameters
        mu, variance = net(X, enable_dropout=False)
        # Register values with numpyro
        mu = numpyro.deterministic("mu", mu)
        sig = numpyro.deterministic("sig", noise_scale(variance))

        # Score against the observed data points
        numpyro.sample("y", dist.Normal(mu, sig), obs=y)

    def predict_noise(self, X_new: jnp.ndarray,
                      device: Optional[str] = None) -> jnp.ndarray:
        """
        Predict the observational noise for new data.

        Returns:
            Posterior mean of the noise standard deviation, and the posterior
            variance of that standard deviation (uncertainty in the noise prediction)
        """
        X_new = self.set_data(X_new)
        samples = self.get_samples()
        X_new, samples = put_on_device(device, X_new, samples)
        pred = self.sample_from_posterior(
            jra.PRNGKey(0), X_new, samples, return_sites=['sig'])
        return pred['sig'].mean(0), pred['sig'].var(0)
