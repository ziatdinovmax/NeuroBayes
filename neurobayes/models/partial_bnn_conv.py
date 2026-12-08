import warnings
from typing import Dict, Optional, Type, List, Tuple
import jax.numpy as jnp
from jax.nn import softmax

import numpyro
import numpyro.distributions as dist
from numpyro.contrib.module import random_flax_module

from .bnn import BNN
from .hybrid_layers import partial_bayesian_conv, partial_bayesian_dense
from ..flax_nets import FlaxConvNet, DeterministicNN
from ..flax_nets import MLPLayerModule, ConvLayerModule
from ..flax_nets import extract_configs
from ..flax_nets.parameter_selection import select_from_config, assign_probabilistic_neurons
from ..utils import flatten_params_dict


class PartialBayesianConvNet(BNN):
    """
    Partially stochastic (Bayesian) ConvNet, with the option that in
    selected layers only a subset of neurons/channels are treated as stochastic.

    Args:
        convnet: Neural network architecture (FlaxConvNet)
        deterministic_weights: Pre-trained deterministic weights
        num_bayesian_layers: Number of trainable layers at the end of the network to be
            Bayesian, counting the output layer (1 = output layer only). Normalization
            layers are not counted; the two output heads of two-headed networks count as one.
        num_probabilistic_layers: Deprecated, use num_bayesian_layers. Its meaning differs
            between architectures (for MLPs and ConvNets it is the number of hidden layers
            made Bayesian in addition to the output layer).
        probabilistic_layer_names: Names of ConvNet modules to be treated probabilistically
        probabilistic_neurons: Optional dict mapping layer names to lists tuples with
            indices that should be Bayesian. For conv layers, these are (input_channel, output_channel) indices;
            for dense layers, these are (input_neuron, output_neuron) indices. For layers not in this dict,
            the entire layer will be treated as Bayesian. Can be automatically generated using select_bayesian_components() 
            utility function which supports various selection methods including magnitude,
            gradient, variance, and clustering-based approaches.
        num_classes: Number of classes for classification task
        noise_prior: Custom prior for observational noise distribution

    Example:
        # Automatically select Bayesian weights using variance-based selection
        prob_neurons = select_bayesian_components(
            convnet,  # DeterministicNN class
            layer_names=['Conv0', 'Dense2'],
            method='variance',
            num_pairs_per_layer=2
        )
        
        # Or manually specify weight connections
        probabilistic_neurons = {
            'Conv0': [(0, 1), (2, 3)],  # Make these input-output connections Bayesian
            'Dense2': [(0, 5), (1, 10)]
        }

        # Note that you would typically need to make far more than 2 weights probabilistic
    """

    def __init__(self,
                 convnet: Type[FlaxConvNet],
                 deterministic_weights: Optional[Dict[str, jnp.ndarray]] = None,
                 num_probabilistic_layers: int = None,
                 probabilistic_layer_names: List[str] = None,
                 probabilistic_neurons: Optional[Dict[str, List[Tuple[int]]]] = None,
                 num_classes: Optional[int] = None,
                 noise_prior: Optional[dist.Distribution] = None,
                 num_bayesian_layers: Optional[int] = None
                 ) -> None:
        super().__init__(None, num_classes, noise_prior)
        
        self.deterministic_nn = convnet
        self.deterministic_weights = deterministic_weights
        self.layer_configs = extract_configs(
            convnet, probabilistic_layer_names, num_probabilistic_layers, num_bayesian_layers)
            
        # Add probabilistic units to configs
        # Layers with a neuron-level selection are made probabilistic
        assign_probabilistic_neurons(self.layer_configs, probabilistic_neurons)

    def model(self, X: jnp.ndarray, y: jnp.ndarray = None, priors_sigma: float = 1.0, **kwargs) -> None:
        """ConvNet model with partial Bayesian inference"""
        pretrained_priors = flatten_params_dict(self.deterministic_weights)
        
        def prior(name, shape):
            param_path = name.split('.')
            layer_name = param_path[0]
            param_type = param_path[-1]  # kernel or bias
            return dist.Normal(pretrained_priors[layer_name][param_type], priors_sigma)
        
        current_input = X
        
        # Track when we switch from conv to dense layers
        last_conv_idx = max(
            (i for i, c in enumerate(self.layer_configs) if c["layer_type"] == "conv"),
            default=-1
        )
        
        for idx, config in enumerate(self.layer_configs):
            layer_name = config['layer_name']
            
            # Flatten inputs after last conv layer
            if idx > last_conv_idx and idx-1 == last_conv_idx:
                current_input = current_input.reshape((current_input.shape[0], -1))
            
            if config['is_probabilistic']:
                if config['probabilistic_neurons'] is not None:
                    if config["layer_type"] == "conv":
                        # Use custom partial Bayesian implementation for channel-level control
                        current_input = partial_bayesian_conv(
                            current_input,
                            pretrained_kernel=pretrained_priors[layer_name]["kernel"],
                            pretrained_bias=pretrained_priors[layer_name]["bias"],
                            prob_channels=config['probabilistic_neurons'],
                            priors_sigma=priors_sigma,
                            layer_name=layer_name,
                            activation=config['activation'],
                            input_dim=config['input_dim'],
                        )
                    else:  # Dense layer
                        current_input = partial_bayesian_dense(
                            current_input,
                            pretrained_kernel=pretrained_priors[layer_name]["kernel"],
                            pretrained_bias=pretrained_priors[layer_name]["bias"],
                            prob_neurons=config['probabilistic_neurons'],
                            priors_sigma=priors_sigma,
                            layer_name=layer_name,
                            activation=config['activation']
                        )
                else:
                    # Use standard random_flax_module for full layer Bayesian treatment
                    if config["layer_type"] == "conv":
                        layer = ConvLayerModule(
                            features=config['features'],
                            activation=config['activation'],
                            layer_name=layer_name,
                            input_dim=config['input_dim'],
                            kernel_size=config['kernel_size']
                        )
                    else:  # Dense layer
                        layer = MLPLayerModule(
                            features=config['features'],
                            activation=config['activation'],
                            layer_name=layer_name
                        )
                    
                    net = random_flax_module(
                        layer_name, layer, 
                        input_shape=(1, *current_input.shape[1:]),
                        prior=prior
                    )
                    current_input = net(current_input, enable_dropout=False)
            else:
                # Deterministic layers implementation
                if config["layer_type"] == "conv":
                    layer = ConvLayerModule(
                        features=config['features'],
                        activation=config['activation'],
                        layer_name=layer_name,
                        input_dim=config['input_dim'],
                        kernel_size=config['kernel_size']
                    )
                else:  # Dense layer
                    layer = MLPLayerModule(
                        features=config['features'],
                        activation=config['activation'],
                        layer_name=layer_name
                    )
                    
                # Structure params correctly for the layer type
                if config["layer_type"] == "conv":
                    params = {
                        "params": {
                            f"{layer_name}": {  # Conv layer name becomes the scope
                                "kernel": pretrained_priors[layer_name]["kernel"],
                                "bias": pretrained_priors[layer_name]["bias"]
                            }
                        }
                    }
                else:  # Dense layer
                    layer = MLPLayerModule(
                        features=config['features'],
                        activation=config['activation'],
                        layer_name=layer_name
                    )
                    params = {
                        "params": {
                            f"{layer_name}": {  # Dense layer scope
                                "kernel": pretrained_priors[layer_name]["kernel"],
                                "bias": pretrained_priors[layer_name]["bias"]
                            }
                        }
                    }
                
                current_input = layer.apply(params, current_input, enable_dropout=False)

        if self.is_regression:
            mu = numpyro.deterministic("mu", current_input)
            sig = numpyro.sample("sig", self.noise_prior)
            numpyro.sample("y", dist.Normal(mu, sig), obs=y)
        else:
            probs = numpyro.deterministic("probs", softmax(current_input, axis=-1))
            numpyro.sample("y", dist.Categorical(probs=probs), obs=y)

    def fit(self, X: jnp.ndarray, y: jnp.ndarray,
            num_warmup: int = 2000, num_samples: int = 2000,
            num_chains: int = 1, chain_method: str = 'sequential',
            sgd_epochs: Optional[int] = None, sgd_lr: Optional[float] = 0.01,
            sgd_batch_size: Optional[int] = None, swa_config: Optional[Dict] = None,
            map_sigma: float = 1.0, priors_sigma: float = 1.0,
            progress_bar: bool = True, device: str = None,
            rng_key: Optional[jnp.array] = None,
            extra_fields: Optional[Tuple[str, ...]] = (),
            select_neurons_config: Optional[Dict] = None,
            **kwargs
            ) -> None:
        """
        Infer parameters of the partially Bayesian ConvNet

        Args:
            X (jnp.ndarray): Input features. N-D array of shape (n_samples, *dims, n_channels), where
                dims = (length,) for spectral data or (height, width) for image data.
            y (jnp.ndarray): Target array. For single-output problems: 1D array of shape (n_samples,).
                For multi-output problems: 2D array of shape (n_samples, target_dim).
            num_warmup (int, optional): Number of NUTS warmup steps. Defaults to 2000.
            num_samples (int, optional): Number of NUTS samples to draw. Defaults to 2000.
            num_chains (int, optional): Number of NUTS chains to run. Defaults to 1.
            chain_method (str, optional): Method for running chains: 'sequential', 'parallel', 
                or 'vectorized'. Defaults to 'sequential'.
            sgd_epochs (Optional[int], optional): Number of SGD training epochs for deterministic NN.
                Defaults to 500 (if no pretrained weights are provided).
            sgd_lr (float, optional): SGD learning rate. Defaults to 0.01.
            sgd_batch_size (Optional[int], optional): Mini-batch size for SGD training. 
                Defaults to None (all input data is processed as a single batch).
            swa_config (dict, optional):
                Stochastic weight averaging protocol. Defaults to averaging weights
                at the end of training trajectory (the last 5% of SGD epochs).
            map_sigma (float, optional): Sigma in Gaussian prior for regularized SGD training. Defaults to 1.0.
            priors_sigma (float, optional): Standard deviation for default or pretrained priors
                in the Bayesian part of the NN. Defaults to 1.0.
            progress_bar (bool, optional): Show progress bar. Defaults to True.
            device (Optional[str], optional): The device to perform computation on ('cpu', 'gpu'). 
                Defaults to None (JAX default device).
            rng_key (Optional[jnp.ndarray], optional): Random number generator key. Defaults to None.
            extra_fields (Optional[Tuple[str, ...]], optional): Extra fields to collect during the MCMC run. 
                Defaults to ().
            select_neurons_config (Optional[Dict], optional): Configuration for selecting 
                probabilistic neurons after deterministic training. Should contain:
                - method: str - 'magnitude', 'gradient', 'variance', 'clustering' or 'random'
                - layer_names: List[str] - Layers to make partially Bayesian (they are made
                    probabilistic even if not listed in probabilistic_layer_names)
                - num_pairs_per_layer: int - Number of weights (dense), channel pairs (conv) or
                    total attention weights to select per layer; or instead
                - num_params_per_layer: int - Budget counted in kernel weights for every layer type
                - rng_key (optional) - Seed for 'random'/'clustering'; defaults to the fit's rng_key
                - Additional method-specific parameters (threshold, n_clusters)
            **max_num_restarts (int, optional): Maximum number of fitting attempts for single chain. 
                Ignored if num_chains > 1. Defaults to 1.
            **min_accept_prob (float, optional): Minimum acceptance probability threshold. 
                Only used if num_chains = 1. Defaults to 0.55.
            **run_diagnostics (bool, optional): Run Gelman-Rubin diagnostics layer-by-layer at the end.
                Defaults to False.

        Example:
            model.fit(
                X, y, num_warmup=1000, num_samples=1000,
                sgd_lr=1e-3, sgd_epochs=100,
                select_neurons_config={
                    'method': 'variance',
                    'layer_names': ['Conv0', 'Dense2'],
                    'num_pairs_per_layer': 5
                }
            )
        """
        if not self.deterministic_weights:
            print("Training deterministic NN...")
            X, y = self.set_data(X, y)
            # Check if we need to collect gradients for neuron selection
            collect_gradients = (select_neurons_config is not None and 
                                 select_neurons_config.get('method') == 'gradient')
            
            det_nn = DeterministicNN(
                self.deterministic_nn,
                input_shape = X.shape[1:],
                loss='homoskedastic' if self.is_regression else 'classification',
                learning_rate=sgd_lr, swa_config=swa_config, sigma=map_sigma,
                collect_gradients=collect_gradients)
            det_nn.train(X, y, 500 if sgd_epochs is None else sgd_epochs, sgd_batch_size)
            self.deterministic_weights = det_nn.state.params

            # If neuron selection config is provided, select probabilistic neurons
            if select_neurons_config is not None:
                print(f"Selecting probabilistic neurons using {select_neurons_config.get('method')} method...")
                prob_neurons = select_from_config(det_nn, select_neurons_config, rng_key)
                assign_probabilistic_neurons(self.layer_configs, prob_neurons)

            print("Training partially Bayesian NN")
            
        elif select_neurons_config is not None:
            warnings.warn(
                "select_neurons_config is ignored because deterministic weights already exist "
                "(passed as deterministic_weights, or trained by a previous fit()). "
                "Run select_bayesian_components on the trained DeterministicNN and pass the "
                "result as probabilistic_neurons instead.", stacklevel=2)

        super().fit(
            X, y, num_warmup, num_samples, num_chains, chain_method,
            priors_sigma, progress_bar, device, rng_key, extra_fields, **kwargs)
