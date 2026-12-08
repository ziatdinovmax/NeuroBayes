import operator
import os
import sys
import warnings
from typing import Dict, List, Optional
from functools import singledispatch
from collections import OrderedDict

from .convnet import FlaxConvNet, FlaxConvNet2Head
from .mlp import FlaxMLP, FlaxMLP2Head
from .transformer import FlaxTransformer
from .configs import extract_mlp_configs, extract_convnet_configs, extract_mlp2head_configs, extract_convnet2head_configs, extract_transformer_configs

__all__ = ["extract_configs", "trainable_layers", "bayesian_layer_names",
           "get_configs", "print_layer_configs"]


@singledispatch
def _extract_configs(net, probabilistic_layers: List[str] = None,
                     num_probabilistic_layers: int = None) -> List[Dict]:
    """Architecture-specific config extractor"""
    raise NotImplementedError(f"No config extractor implemented for {type(net)}")

@_extract_configs.register
def _(net: FlaxMLP, probabilistic_layers: List[str] = None, 
      num_probabilistic_layers: int = None) -> List[Dict]:
    return extract_mlp_configs(net, probabilistic_layers, num_probabilistic_layers)

@_extract_configs.register
def _(net: FlaxMLP2Head, probabilistic_layers: List[str] = None, 
      num_probabilistic_layers: int = None) -> List[Dict]:
    return extract_mlp2head_configs(net, probabilistic_layers, num_probabilistic_layers)

@_extract_configs.register
def _(net: FlaxConvNet, probabilistic_layers: List[str] = None, 
      num_probabilistic_layers: int = None) -> List[Dict]:
    return extract_convnet_configs(net, probabilistic_layers, num_probabilistic_layers)

@_extract_configs.register
def _(net: FlaxConvNet2Head, probabilistic_layers: List[str] = None, 
      num_probabilistic_layers: int = None) -> List[Dict]:
    return extract_convnet2head_configs(net, probabilistic_layers, num_probabilistic_layers)

@_extract_configs.register
def _(net: FlaxTransformer, probabilistic_layers: List[str] = None, 
      num_probabilistic_layers: int = None) -> List[Dict]:
    return extract_transformer_configs(net, probabilistic_layers, num_probabilistic_layers)


# Output heads of two-headed networks count as one layer
_OUTPUT_HEADS = ("MeanHead", "VarianceHead")
# trailing separator, so that e.g. a sibling folder "neurobayes_scripts/" is not matched
_PACKAGE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + os.sep


def trainable_layers(net) -> List[List[str]]:
    """
    The layers that num_bayesian_layers counts, from input to output, as lists of
    layer names: every layer in print_layer_configs(net) except normalization
    layers, with the two output heads of a two-headed network grouped as one layer.
    """
    configs = _extract_configs(net, probabilistic_layers=[])
    names = [c["layer_name"] for c in configs if c["layer_type"] != "layernorm"]
    heads = [n for n in names if n in _OUTPUT_HEADS]
    layers = [[n] for n in names if n not in _OUTPUT_HEADS]
    if heads:
        layers.append(heads)
    return layers


def bayesian_layer_names(net, num_bayesian_layers: int) -> List[str]:
    """Names of the layers made Bayesian by num_bayesian_layers: the last
    num_bayesian_layers trainable layers, counting the output layer."""
    layers = trainable_layers(net)
    try:  # any integer type (int, np.int64, ...), but not bool
        k = None if isinstance(num_bayesian_layers, bool) else operator.index(num_bayesian_layers)
    except TypeError:
        k = None
    if k is None or not 1 <= k <= len(layers):
        raise ValueError(
            f"num_bayesian_layers must be an integer from 1 (output layer only) to "
            f"{len(layers)} (all trainable layers) for {type(net).__name__}; got {num_bayesian_layers!r}")
    return [name for layer in layers[-k:] for name in layer]


def _user_stacklevel() -> int:
    """stacklevel that makes warnings.warn, called from the caller of this function,
    point at the first frame outside the neurobayes package (the user's code)."""
    frame, level = sys._getframe(1), 1
    while frame is not None and os.path.abspath(frame.f_code.co_filename).startswith(_PACKAGE_DIR):
        frame, level = frame.f_back, level + 1
    return level


def _warn_deprecated(net, num_probabilistic_layers: int, configs: List[Dict]) -> None:
    chosen = {c["layer_name"] for c in configs if c["is_probabilistic"]}
    layers = trainable_layers(net)
    equivalent = None
    for k in range(1, len(layers) + 1):
        if set(bayesian_layer_names(net, k)) == chosen:
            equivalent = f"num_bayesian_layers={k}"
            break
    if equivalent is None:
        ordered = [c["layer_name"] for c in configs if c["is_probabilistic"]]
        equivalent = f"probabilistic_layer_names={ordered}"
    message = (
        f"num_probabilistic_layers is deprecated and will be removed in a future release: "
        f"its meaning differs between architectures. For {type(net).__name__}, "
        f"num_probabilistic_layers={num_probabilistic_layers} makes "
        f"{sorted(chosen) if chosen else 'no layers'} Bayesian; use {equivalent} for the same model. "
        f"num_bayesian_layers=K makes the last K trainable layers Bayesian, counting the output layer.")
    warnings.warn(message, FutureWarning, stacklevel=_user_stacklevel())


def extract_configs(net, probabilistic_layers: Optional[List[str]] = None,
                    num_probabilistic_layers: Optional[int] = None,
                    num_bayesian_layers: Optional[int] = None) -> List[Dict]:
    """
    Layer configurations of net, with each layer marked probabilistic or not.

    Exactly one of the following selects the Bayesian layers:
        probabilistic_layers: layer names (see print_layer_configs)
        num_bayesian_layers: the last K trainable layers, counting the output layer
            (normalization layers are not counted; the two output heads of
            FlaxMLP2Head/FlaxConvNet2Head count as one layer)
        num_probabilistic_layers: deprecated; its meaning differs between architectures
    """
    given = [x is not None for x in (probabilistic_layers, num_probabilistic_layers, num_bayesian_layers)]
    if sum(given) != 1:
        raise ValueError("Specify exactly one of 'probabilistic_layer_names', 'num_bayesian_layers' "
                         "or (deprecated) 'num_probabilistic_layers'")
    if num_bayesian_layers is not None:
        return _extract_configs(net, bayesian_layer_names(net, num_bayesian_layers), None)
    configs = _extract_configs(net, probabilistic_layers, num_probabilistic_layers)
    if num_probabilistic_layers is not None:
        _warn_deprecated(net, num_probabilistic_layers, configs)
    return configs


def get_configs(model, pretty_print: bool = True) -> List[Dict]:
    """
    Get basic layer configurations using the extract_configs function.
    
    Args:
        model: The neural network model (FlaxMLP, FlaxConvNet, etc.)
        pretty_print: If True, prints a formatted version of the configs
        
    Returns:
        List of dictionaries with layer configurations
    """
    configs = _extract_configs(model, probabilistic_layers=['None'])
    
    # Function to simplify config dict
    def simplify_config(config: Dict) -> OrderedDict:
        ordered = OrderedDict()
        ordered['layer_name'] = config['layer_name']
        ordered['layer_type'] = config['layer_type']
        
        # Handle features field based on layer type
        if config['layer_type'] == 'attention':
            ordered['features'] = config.get('qkv_features')
        else:
            ordered['features'] = config.get('features')
            
        if 'num_embeddings' in config:
            ordered['num_embeddings'] = config['num_embeddings']
            
        return ordered
    
    # Simplify configs
    ordered_configs = [simplify_config(config) for config in configs]
    
    if pretty_print:
        _pretty_print_configs(ordered_configs, model.__class__.__name__)
    
    return ordered_configs

def _pretty_print_configs(configs: List[OrderedDict], model_type: str) -> None:
    """
    Pretty print the layer configurations.
    """
    # Get the maximum width for each column
    widths = {}
    for config in configs:
        for key, value in config.items():
            val_str = str(value) if value is not None else "-"
            widths[key] = max(widths.get(key, len(key)), len(val_str))
    
    # Print header
    print(f"\n{'=' * 80}")
    print(f"Model Architecture: {model_type}")
    print(f"{'=' * 80}\n")
    
    # Print column headers
    header = "  ".join(
        f"{key:<{widths[key]}}" 
        for key in configs[0].keys()
    )
    print(header)
    print("-" * len(header))
    
    # Print each layer's config
    for config in configs:
        row = []
        for key, value in config.items():
            val_str = str(value) if value is not None else "-"
            row.append(f"{val_str:<{widths[key]}}")
        print("  ".join(row))
    
    # Print simple summary
    print(f"\n{'=' * 80}")
    print(f"Total layers: {len(configs)}")
    print(f"{'=' * 80}\n")

def print_layer_configs(model):
    """
    Print the layer configurations for a given model.
    
    Args:
        model: The neural network model (FlaxMLP, FlaxConvNet, etc.)
    """
    _ = get_configs(model, pretty_print=True)