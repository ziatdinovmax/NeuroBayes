"""
Selection of individual weights (dense/embedding), channel pairs (conv) or
weight triplets (attention) to be treated as Bayesian in partially Bayesian NNs.

All selections:
  - never contain the same element twice,
  - contain exactly the requested number of elements (unless a magnitude
    ``threshold`` admits fewer),
  - are reproducible for a given ``rng_key``,
  - raise an error instead of silently skipping a layer.
"""
import warnings
from enum import Enum
from typing import Dict, List, Tuple, Optional, Union, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from .transformer import FlaxTransformer
from ..utils import flatten_params_dict, flatten_transformer_params_dict


ATTENTION_COMPONENTS = ('query', 'key', 'value', 'out')

RngLike = Union[None, int, np.random.Generator, jnp.ndarray]


class SelectionMethod(Enum):
    MAGNITUDE = "magnitude"
    GRADIENT = "gradient"
    CLUSTERING = "clustering"
    VARIANCE = "variance"
    RANDOM = "random"


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------

def _as_method(method: Union[str, SelectionMethod]) -> SelectionMethod:
    return SelectionMethod(method.lower()) if isinstance(method, str) else method


def _make_rng(rng_key: RngLike = None) -> np.random.Generator:
    """Create a NumPy generator from None (fixed seed 0), an int seed, a NumPy
    generator, or a JAX PRNG key."""
    if rng_key is None:
        return np.random.default_rng(0)
    if isinstance(rng_key, np.random.Generator):
        return rng_key
    if isinstance(rng_key, (int, np.integer)):
        return np.random.default_rng(int(rng_key))
    if jnp.issubdtype(rng_key.dtype, jax.dtypes.prng_key):
        rng_key = jax.random.key_data(rng_key)
    return np.random.default_rng(np.asarray(rng_key, dtype=np.uint32).ravel().tolist())


def _kmeans_labels(features: np.ndarray, n_clusters: int, rng: np.random.Generator) -> np.ndarray:
    """Cluster rows of ``features``; scikit-learn is only needed for this method."""
    try:
        from sklearn.cluster import KMeans
    except ImportError as e:
        raise ImportError(
            "The 'clustering' selection method requires scikit-learn "
            "(pip install scikit-learn)") from e
    n_clusters = max(1, min(n_clusters, features.shape[0]))
    kmeans = KMeans(n_clusters=n_clusters, n_init=10,
                    random_state=int(rng.integers(2**31 - 1)))
    return kmeans.fit_predict(np.asarray(features))


def _check_count(k: int, shape: Sequence[int], what: str = "elements") -> None:
    total = int(np.prod(shape))
    if k < 1:
        raise ValueError(f"Number of {what} to select must be >= 1, got {k}")
    if k > total:
        raise ValueError(f"Cannot select {k} {what} from a layer with only {total}")


def _unravel(flat_indices: np.ndarray, shape: Sequence[int]) -> List[Tuple[int, ...]]:
    coords = np.unravel_index(np.asarray(flat_indices, dtype=np.int64), tuple(shape))
    return [tuple(int(c[i]) for c in coords) for i in range(len(flat_indices))]


def _top_k(scores, k: int, threshold: Optional[float] = None) -> List[Tuple[int, ...]]:
    """Indices of the k largest scores (all scores above `threshold`, capped at k)."""
    scores = np.asarray(scores)
    _check_count(k, scores.shape)
    flat = scores.ravel()
    order = np.argsort(-flat, kind="stable")[:k]
    if threshold is not None:
        order = order[flat[order] > threshold]
    return _unravel(order, scores.shape)


def _random_k(shape: Sequence[int], k: int, rng: np.random.Generator) -> List[Tuple[int, ...]]:
    _check_count(k, shape)
    flat = rng.choice(int(np.prod(shape)), size=k, replace=False)
    return _unravel(flat, shape)


def _split_evenly(total: int, capacities: Sequence[int]) -> List[int]:
    """Split `total` as evenly as possible across bins without exceeding capacities."""
    alloc = [0] * len(capacities)
    remaining = total
    while remaining > 0:
        open_bins = [i for i, c in enumerate(capacities) if alloc[i] < c]
        if not open_bins:
            break
        for i in open_bins:
            if remaining == 0:
                break
            alloc[i] += 1
            remaining -= 1
    return alloc


def _sample(candidates: np.ndarray, n: int, rng: np.random.Generator,
            weights: Optional[np.ndarray] = None) -> np.ndarray:
    """Sample n distinct candidates, optionally with probability proportional to weights."""
    n = min(n, len(candidates))
    if n == 0:
        return candidates[:0]
    p = None
    if weights is not None:
        w = np.clip(np.asarray(weights, dtype=float), 0, None)
        if w.sum() > 0:
            # keep zero-weight elements selectable as a last resort
            w = w + w.sum() * 1e-12 / len(w)
            p = w / w.sum()
    return rng.choice(candidates, size=n, replace=False, p=p)


def _cluster_stratified(shape: Sequence[int],
                        strata: Sequence[Tuple[int, np.ndarray]],
                        k: int,
                        rng: np.random.Generator,
                        axis0_weights: Optional[np.ndarray] = None
                        ) -> List[Tuple[int, ...]]:
    """
    Select exactly k distinct elements of an array of the given shape.

    Each stratum is (axis, labels), where labels assigns a cluster to every index
    along that axis. The budget is split evenly between strata and then between
    clusters, and elements are drawn uniformly (or proportionally to
    ``axis0_weights``) from the slice of the array belonging to each cluster.
    Any shortfall (small clusters) is topped up at random.
    """
    _check_count(k, shape)
    total = int(np.prod(shape))
    coords = np.unravel_index(np.arange(total), tuple(shape))
    elem_weights = None if axis0_weights is None else np.asarray(axis0_weights)[coords[0]]
    taken = np.zeros(total, dtype=bool)

    for (axis, labels), budget in zip(strata, _split_evenly(k, [k] * len(strata))):
        labels = np.asarray(labels)
        clusters = [np.flatnonzero(labels == c) for c in np.unique(labels)]
        members = [np.flatnonzero(np.isin(coords[axis], idx)) for idx in clusters]
        alloc = _split_evenly(budget, [len(m) for m in members])
        for m, n in zip(members, alloc):
            cand = m[~taken[m]]
            pick = _sample(cand, n, rng, None if elem_weights is None else elem_weights[cand])
            taken[pick] = True

    shortfall = k - int(taken.sum())
    if shortfall > 0:
        cand = np.flatnonzero(~taken)
        taken[_sample(cand, shortfall, rng, None if elem_weights is None else elem_weights[cand])] = True

    return _unravel(np.flatnonzero(taken), shape)


# ----------------------------------------------------------------------------
# Dense and embedding layers: weights of shape (in, out) / (num_embeddings, features)
# ----------------------------------------------------------------------------

def select_bayesian_weights(
    weights: jnp.ndarray,
    method: Union[str, SelectionMethod],
    layer_type: str,
    num_pairs: int = 100,
    grads: Optional[jnp.ndarray] = None,
    param_history: Optional[jnp.ndarray] = None,
    threshold: Optional[float] = None,
    n_clusters: int = 10,
    token_frequencies: Optional[jnp.ndarray] = None,
    rng_key: RngLike = None,
) -> List[Tuple[int, int]]:
    """
    Select `num_pairs` distinct (row, column) weights of a dense kernel or
    embedding matrix for Bayesian treatment.
    """
    method = _as_method(method)
    rng = _make_rng(rng_key)
    weights = np.asarray(weights)

    if method == SelectionMethod.MAGNITUDE:
        return _top_k(np.abs(weights), num_pairs, threshold)
    if method == SelectionMethod.GRADIENT:
        if grads is None:
            raise ValueError("grads must be provided for gradient-based selection")
        return _top_k(np.abs(np.asarray(grads)), num_pairs)
    if method == SelectionMethod.VARIANCE:
        if param_history is None:
            raise ValueError("param_history must be provided for variance-based selection")
        return _top_k(np.var(np.asarray(param_history), axis=0), num_pairs)
    if method == SelectionMethod.RANDOM:
        return _random_k(weights.shape, num_pairs, rng)
    if method == SelectionMethod.CLUSTERING:
        strata = [(0, _kmeans_labels(weights, n_clusters, rng))]
        if layer_type != 'embedding':
            strata.append((1, _kmeans_labels(weights.T, n_clusters, rng)))
        freqs = token_frequencies if layer_type == 'embedding' else None
        return _cluster_stratified(weights.shape, strata, num_pairs, rng, axis0_weights=freqs)
    raise ValueError(f"Unknown method: {method}")


# ----------------------------------------------------------------------------
# Convolutional layers: kernels of shape (*spatial, in_channels, out_channels)
# ----------------------------------------------------------------------------

def select_bayesian_weights_conv(
    weights: jnp.ndarray,
    method: Union[str, SelectionMethod],
    layer_type: str,
    num_pairs: int = 100,
    grads: Optional[jnp.ndarray] = None,
    param_history: Optional[jnp.ndarray] = None,
    threshold: Optional[float] = None,
    n_clusters: int = 10,
    token_frequencies: Optional[jnp.ndarray] = None,
    rng_key: RngLike = None,
) -> List[Tuple[int, int]]:
    """
    Select `num_pairs` distinct (in_channel, out_channel) pairs of a 1D/2D/3D
    convolution kernel. Every selected pair makes all prod(kernel_size)
    weights connecting those two channels Bayesian.
    """
    method = _as_method(method)
    rng = _make_rng(rng_key)
    weights = np.asarray(weights)
    spatial_axes = tuple(range(weights.ndim - 2))
    in_c, out_c = weights.shape[-2:]

    if method == SelectionMethod.MAGNITUDE:
        return _top_k(np.mean(np.abs(weights), axis=spatial_axes), num_pairs, threshold)
    if method == SelectionMethod.GRADIENT:
        if grads is None:
            raise ValueError("grads must be provided for gradient-based selection")
        return _top_k(np.mean(np.abs(np.asarray(grads)), axis=spatial_axes), num_pairs)
    if method == SelectionMethod.VARIANCE:
        if param_history is None:
            raise ValueError("param_history must be provided for variance-based selection")
        return _top_k(np.mean(np.var(np.asarray(param_history), axis=0), axis=spatial_axes), num_pairs)
    if method == SelectionMethod.RANDOM:
        return _random_k((in_c, out_c), num_pairs, rng)
    if method == SelectionMethod.CLUSTERING:
        weights_in = np.moveaxis(weights, -2, 0).reshape(in_c, -1)
        weights_out = np.moveaxis(weights, -1, 0).reshape(out_c, -1)
        strata = [(0, _kmeans_labels(weights_in, n_clusters, rng)),
                  (1, _kmeans_labels(weights_out, n_clusters, rng))]
        return _cluster_stratified((in_c, out_c), strata, num_pairs, rng)
    raise ValueError(f"Unknown method: {method}")


# ----------------------------------------------------------------------------
# Attention layers: 3D kernels per component (query/key/value/out)
# ----------------------------------------------------------------------------

def _select_attention_component(weights, method, k, rng, grads=None, history=None,
                                threshold=None, n_clusters=10):
    weights = np.asarray(weights)
    if method == SelectionMethod.MAGNITUDE:
        return _top_k(np.abs(weights), k, threshold)
    if method == SelectionMethod.GRADIENT:
        return _top_k(np.abs(np.asarray(grads)), k)
    if method == SelectionMethod.VARIANCE:
        return _top_k(np.var(np.asarray(history), axis=0), k)
    if method == SelectionMethod.RANDOM:
        return _random_k(weights.shape, k, rng)
    if method == SelectionMethod.CLUSTERING:
        labels = _kmeans_labels(weights.reshape(weights.shape[0], -1), n_clusters, rng)
        return _cluster_stratified(weights.shape, [(0, labels)], k, rng)
    raise ValueError(f"Unknown method: {method}")


def select_bayesian_attention_weights(
    weights: Dict[str, Dict[str, jnp.ndarray]],
    method: Union[str, SelectionMethod],
    num_pairs: int = 100,
    grads: Optional[Dict[str, Dict[str, jnp.ndarray]]] = None,
    param_history: Optional[Dict[str, Dict[str, jnp.ndarray]]] = None,
    threshold: Optional[float] = None,
    n_clusters: int = 10,
    rng_key: RngLike = None,
) -> Dict[str, List[Tuple[int, int, int]]]:
    """
    Select `num_pairs` weights in total from an attention layer, split as evenly
    as possible across its query/key/value/out kernels. Triplets index each
    kernel in its own axis order: (in, head, head_dim) for query/key/value and
    (head, head_dim, features) for out.
    """
    method = _as_method(method)
    rng = _make_rng(rng_key)
    components = [c for c in ATTENTION_COMPONENTS if c in weights and 'kernel' in weights[c]]
    if not components:
        raise ValueError(f"No valid attention components found in weights: {list(weights.keys())}")

    for c in components:
        if method == SelectionMethod.GRADIENT and (grads is None or 'kernel' not in grads.get(c, {})):
            raise ValueError(f"Missing gradients for attention component '{c}'")
        if method == SelectionMethod.VARIANCE and (
                param_history is None or 'kernel' not in param_history.get(c, {})):
            raise ValueError(f"Missing parameter history for attention component '{c}'")

    sizes = [int(np.prod(weights[c]['kernel'].shape)) for c in components]
    _check_count(num_pairs, (sum(sizes),))
    result = {}
    for c, k in zip(components, _split_evenly(num_pairs, sizes)):
        if k == 0:
            continue
        selection = _select_attention_component(
            weights[c]['kernel'], method, k, rng,
            grads=None if grads is None else grads[c]['kernel'],
            history=None if param_history is None else param_history[c]['kernel'],
            threshold=threshold, n_clusters=n_clusters)
        if selection:  # a threshold can leave a component empty
            result[c] = selection
    if not result:
        raise ValueError(f"No attention weights above threshold {threshold}")
    return result


# ----------------------------------------------------------------------------
# Model-level entry point
# ----------------------------------------------------------------------------

def _units_from_params(num_params: int, weights_per_unit: int, layer_name: str) -> int:
    units = num_params // weights_per_unit
    if units == 0:
        raise ValueError(
            f"num_params_per_layer={num_params} is smaller than one selectable unit "
            f"({weights_per_unit} weights) in layer {layer_name}")
    if num_params % weights_per_unit:
        warnings.warn(
            f"Layer {layer_name}: each selectable unit has {weights_per_unit} weights, so "
            f"{units * weights_per_unit} (not {num_params}) weights will be Bayesian", stacklevel=3)
    return units


def select_bayesian_components(
    model,
    layer_names: Union[str, List[str]],
    method: Union[str, SelectionMethod] = 'magnitude',
    num_pairs_per_layer: Optional[int] = None,
    threshold: Optional[float] = None,
    n_clusters: int = 10,
    param_info: Optional[Dict] = None,
    num_params_per_layer: Optional[int] = None,
    rng_key: RngLike = None,
) -> Dict[str, Union[List[tuple], Dict[str, List[tuple]]]]:
    """
    Select weights for Bayesian treatment from layers of a trained DeterministicNN.

    Args:
        model: trained DeterministicNN
        layer_names: layer name(s) to select from (dense, embedding, conv or attention)
        method: 'magnitude', 'gradient', 'variance', 'clustering' or 'random'
        num_pairs_per_layer: number of selection units per layer: weights for dense and
            embedding layers, (in, out) channel pairs for conv layers (each pair covers
            prod(kernel_size) weights), and weights in total for attention layers.
            Defaults to 100 if neither this nor num_params_per_layer is given.
        threshold: optional magnitude threshold (magnitude method only); at most
            num_pairs_per_layer elements above it are selected
        n_clusters: number of clusters for the clustering method
        param_info: optional extra info, e.g. {'token_frequencies': {layer_name: array}}
        num_params_per_layer: alternative to num_pairs_per_layer that counts kernel
            weights, so budgets are comparable across layer types. Biases of the
            output units touched by the selection are also made Bayesian.
        rng_key: seed (int), JAX PRNG key or NumPy Generator for the random and
            clustering methods. Defaults to a fixed seed, so results are reproducible.

    Returns:
        Dict mapping layer names to lists of index tuples (dense/embedding/conv), or
        to dicts of per-component triplet lists (attention).
    """
    if num_pairs_per_layer is not None and num_params_per_layer is not None:
        raise ValueError("Specify either num_pairs_per_layer or num_params_per_layer, not both")
    if num_pairs_per_layer is None and num_params_per_layer is None:
        num_pairs_per_layer = 100

    if isinstance(layer_names, str):
        layer_names = [layer_names]
    method = _as_method(method)
    if threshold is not None and method != SelectionMethod.MAGNITUDE:
        raise ValueError("threshold is only supported by the 'magnitude' method")
    rng = _make_rng(rng_key)

    flatten_fn = flatten_transformer_params_dict if isinstance(model.model, FlaxTransformer) \
        else flatten_params_dict
    params = flatten_fn(model.get_params())

    grads = None
    if method == SelectionMethod.GRADIENT:
        if not getattr(model, 'grad_history', None):
            raise ValueError("No gradient history available. Train the DeterministicNN "
                             "with collect_gradients=True.")
        grads = flatten_fn(model.average_grads)
    history = None
    if method == SelectionMethod.VARIANCE:
        if not getattr(model, 'params_history', None):
            raise ValueError(
                "No parameter history available for variance-based selection. Weight "
                "snapshots are collected during the SWA phase of deterministic training "
                "(by default only the last 5% of epochs), so very short training collects "
                "none. Train for more epochs or start SWA earlier, e.g. "
                "swa_config={'start_pct': 0.5}.")
        history = [flatten_fn(p) for p in model.params_history]

    selected = {}
    for layer_name in layer_names:
        if layer_name not in params:
            raise ValueError(f"Layer {layer_name} not found in model parameters. "
                             f"Available layers: {sorted(params)}")
        layer = params[layer_name]

        if any(c in layer for c in ATTENTION_COMPONENTS):
            k = num_pairs_per_layer if num_pairs_per_layer is not None else num_params_per_layer
            comp_history = None
            if history is not None:
                comp_history = {c: {'kernel': jnp.stack([h[layer_name][c]['kernel'] for h in history])}
                                for c in ATTENTION_COMPONENTS if c in layer}
            selected[layer_name] = select_bayesian_attention_weights(
                weights=layer, method=method, num_pairs=k,
                grads=None if grads is None else grads[layer_name],
                param_history=comp_history, threshold=threshold,
                n_clusters=n_clusters, rng_key=rng)
            continue

        is_embedding = 'embedding' in layer
        param_key = 'embedding' if is_embedding else 'kernel'
        if param_key not in layer:
            raise ValueError(f"Layer {layer_name} has no kernel or embedding "
                             f"(parameters: {list(layer)}); it cannot be partially Bayesian")
        weights = layer[param_key]
        is_conv = weights.ndim >= 3
        if not is_conv and weights.ndim != 2:
            raise ValueError(f"Unexpected weight dimensions for {layer_name}: {weights.shape}")

        if num_pairs_per_layer is not None:
            k = num_pairs_per_layer
        else:
            per_unit = int(np.prod(weights.shape[:-2])) if is_conv else 1
            k = _units_from_params(num_params_per_layer, per_unit, layer_name)

        kwargs = dict(
            weights=weights, method=method, num_pairs=k, threshold=threshold,
            n_clusters=n_clusters, rng_key=rng,
            grads=None if grads is None else grads[layer_name][param_key],
            param_history=None if history is None else
            jnp.stack([h[layer_name][param_key] for h in history]),
        )
        if is_conv:
            selected[layer_name] = select_bayesian_weights_conv(layer_type=f"conv{weights.ndim - 2}d", **kwargs)
        else:
            freqs = None
            if is_embedding and param_info and 'token_frequencies' in param_info:
                freqs = param_info['token_frequencies'].get(layer_name)
            selected[layer_name] = select_bayesian_weights(
                layer_type='embedding' if is_embedding else 'dense',
                token_frequencies=freqs, **kwargs)
        if not selected[layer_name]:
            raise ValueError(f"No weights in layer {layer_name} above threshold {threshold}")

    return selected


def select_from_config(det_nn, select_neurons_config: Dict, rng_key: RngLike = None
                       ) -> Dict[str, Union[List[tuple], Dict[str, List[tuple]]]]:
    """Run select_bayesian_components from a PartialBNN `select_neurons_config` dict.
    The fit's rng_key is used unless the config provides its own."""
    cfg = dict(select_neurons_config)
    missing = [k for k in ('method', 'layer_names') if k not in cfg]
    if missing:
        raise ValueError(f"select_neurons_config is missing required keys: {missing}")
    method, layer_names = cfg.pop('method'), cfg.pop('layer_names')
    if cfg.get('rng_key') is None:
        cfg['rng_key'] = rng_key
    return select_bayesian_components(det_nn, layer_names, method=method, **cfg)


def assign_probabilistic_neurons(layer_configs: List[Dict],
                                 probabilistic_neurons: Optional[Dict]) -> None:
    """
    Attach neuron-level selections to layer configs (in place).

    Layers with a selection are made probabilistic even if they were not listed
    in probabilistic_layer_names / num_probabilistic_layers. Layers without one
    get back the probabilistic status they had from the architecture config, so
    a layer that was only probabilistic because of an earlier selection does not
    silently become fully Bayesian. Duplicate indices are removed; empty attention
    components are dropped. Unknown layer names or empty selections raise an error.
    """
    probabilistic_neurons = dict(probabilistic_neurons or {})
    known = [c['layer_name'] for c in layer_configs]
    unknown = sorted(set(probabilistic_neurons) - set(known))
    if unknown:
        raise ValueError(f"probabilistic_neurons refers to unknown layers {unknown}. "
                         f"Available layers: {known}")

    def dedupe(indices, name, allow_empty=False):
        unique = list(dict.fromkeys(tuple(int(i) for i in idx) for idx in indices))
        if not unique and not allow_empty:
            raise ValueError(f"Empty selection of probabilistic neurons for {name}")
        if len(unique) < len(indices):
            warnings.warn(f"Removed {len(indices) - len(unique)} duplicate indices for {name}",
                          stacklevel=3)
        return unique

    for config in layer_configs:
        name = config['layer_name']
        # Probabilistic status from the architecture config, before any selection
        base = config.setdefault('base_is_probabilistic', config['is_probabilistic'])
        sel = probabilistic_neurons.get(name)
        if sel is not None:
            if isinstance(sel, dict):
                sel = {comp: dedupe(idx, f"{name}/{comp}", allow_empty=True)
                       for comp, idx in sel.items() if idx is not None}
                sel = {comp: idx for comp, idx in sel.items() if idx}
                if not sel:
                    raise ValueError(f"Empty selection of probabilistic neurons for {name}")
            else:
                sel = dedupe(sel, name)
        config['is_probabilistic'] = True if sel is not None else base
        config['probabilistic_neurons'] = sel
