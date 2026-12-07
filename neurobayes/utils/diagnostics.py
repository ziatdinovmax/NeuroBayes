import re
from typing import Dict, Optional

import numpy as np
import jax.numpy as jnp
from numpyro.diagnostics import split_gelman_rubin as sgr
from numpyro.diagnostics import effective_sample_size as ess


_PARAM_LEAVES = {'kernel', 'bias', 'embedding', 'scale'}
_ATTENTION_COMPONENTS = {'query', 'key', 'value', 'out'}
# Sites created by the partial Bayesian layers in models/hybrid_layers.py, e.g.
# Dense1_kernel_prob, Dense1_bias_prob, Conv1_kernel_prob_0_2,
# Block0_Attention_query_kernel_prob, TokenEmbed_embedding_prob
_PARTIAL_SITE = re.compile(
    r"^(?P<layer>.+?)_(?:(?:query|key|value|out)_)?(?:kernel|bias|embedding)"
    r"(?:_prob|_features)(?:_\d+)*$")


def layer_of_site(site: str) -> Optional[str]:
    """
    Name of the network layer a NumPyro sample site belongs to, or None if the
    site is not a network weight (e.g. 'sig', 'mu').

    Handles full BNN sites ('nn/MLPLayerModule_0.Dense0.kernel'), layer-level
    partial BNN sites ('Dense2/Dense2.kernel') and neuron-level partial BNN
    sites ('Dense1_kernel_prob', 'Conv1_kernel_prob_0_2', ...).
    """
    if '/' in site:
        prefix, path = site.split('/', 1)
        parts = path.split('.')
        if parts[-1] not in _PARAM_LEAVES:
            return None
        if prefix != 'nn':
            return prefix
        for part in reversed(parts[:-1]):
            if part not in _ATTENTION_COMPONENTS:
                return part
        return None
    match = _PARTIAL_SITE.match(site)
    return match.group('layer') if match else None


class MCMCDiagnostics:
    """
    Layer-by-layer MCMC diagnostics for (partially) Bayesian NNs: split R-hat
    and effective sample size (N_eff) of every stochastic weight. Weights whose
    chain never moved get R-hat = inf and N_eff = 0: they are flagged as bad and
    counted in 'num_stuck', and R-hat mean/max are computed over the other weights.

    Args:
        threshold_rhat: weights with R-hat above this are flagged
        threshold_neff: weights with N_eff below this are flagged
    """

    def __init__(self, threshold_rhat: float = 1.15, threshold_neff: float = 100):
        self.threshold_rhat = threshold_rhat
        self.threshold_neff = threshold_neff
        self.results = None

    def analyze_samples(self, mcmc_samples: Dict[str, jnp.ndarray]) -> Dict:
        """
        Analyze MCMC samples grouped by chain, i.e. arrays of shape
        (num_chains, num_samples, ...) as returned by mcmc.get_samples(group_by_chain=True).
        """
        by_layer = {}
        for site, samples in mcmc_samples.items():
            layer = layer_of_site(site)
            if layer is None:
                continue
            samples = np.asarray(samples)
            # Zero-variance (stuck) chains divide by zero; handled explicitly below
            with np.errstate(divide='ignore', invalid='ignore'):
                rhat = np.asarray(sgr(samples), dtype=float).ravel()
                neff = np.asarray(ess(samples), dtype=float).ravel()
            # A chain that never moved (zero variance) gives NaN; count it as failed
            rhat[~np.isfinite(rhat)] = np.inf
            neff[~np.isfinite(neff)] = 0.0
            by_layer.setdefault(layer, {})[site] = (rhat, neff)

        self.results = {'overall': {}, 'by_layer': {}, 'worst_params': []}
        if not by_layer:
            raise ValueError("No network weights found among the sample sites: "
                             f"{list(mcmc_samples)}")

        all_rhat, all_neff = [], []
        for layer, sites in by_layer.items():
            rhat = np.concatenate([r for r, _ in sites.values()])
            neff = np.concatenate([n for _, n in sites.values()])
            all_rhat.append(rhat)
            all_neff.append(neff)
            self.results['by_layer'][layer] = self._stats(rhat, neff, 'num_params')
            for site, (r, n) in sites.items():
                bad_rhat, bad_neff = r > self.threshold_rhat, n < self.threshold_neff
                if bad_rhat.any() or bad_neff.any():
                    self.results['worst_params'].append({
                        'param': site,
                        'layer': layer,
                        'max_rhat': float(r.max()),
                        'min_neff': float(n.min()),
                        'percent_bad': float((r > self.threshold_rhat).mean() * 100),
                        'percent_low_neff': float(bad_neff.mean() * 100),
                    })

        self.results['overall'] = self._stats(
            np.concatenate(all_rhat), np.concatenate(all_neff), 'total_params')
        return self.results

    def _stats(self, rhat: np.ndarray, neff: np.ndarray, count_key: str) -> Dict:
        # Stuck weights (R-hat = inf) are counted separately so they don't turn the
        # R-hat mean/max into inf and hide the other weights; they still count as bad.
        finite = rhat[np.isfinite(rhat)]
        return {
            'rhat_mean': float(finite.mean()) if finite.size else float('nan'),
            'rhat_max': float(finite.max()) if finite.size else float('nan'),
            'num_stuck': int((~np.isfinite(rhat)).sum()),
            'percent_bad': float((rhat > self.threshold_rhat).mean() * 100),
            'neff_mean': float(neff.mean()),
            'neff_min': float(neff.min()),
            'percent_low_neff': float((neff < self.threshold_neff).mean() * 100),
            count_key: int(len(rhat)),
        }

    def print_summary(self):
        """Print formatted diagnostic summary"""
        if self.results is None:
            raise ValueError("No results available. Run analyze_samples first.")

        overall = self.results['overall']
        print("\n=== Overall MCMC Diagnostics ===")
        print(f"Total parameters: {overall['total_params']}")
        print(f"Mean R-hat: {overall['rhat_mean']:.3f}")
        print(f"Percent bad R-hat (> {self.threshold_rhat}): {overall['percent_bad']:.1f}%")
        if overall['num_stuck']:
            print(f"Stuck weights (chain never moved): {overall['num_stuck']}")
        print(f"Mean N_eff: {overall['neff_mean']:.1f}  (min {overall['neff_min']:.1f})")
        print(f"Percent low N_eff (< {self.threshold_neff}): {overall['percent_low_neff']:.1f}%")

        print("\n=== Layer-by-Layer Analysis ===")
        for layer, stats in self.results['by_layer'].items():
            print(f"\nLayer: {layer}")
            print(f"  Parameters: {stats['num_params']}")
            print(f"  Mean R-hat: {stats['rhat_mean']:.3f}  (max {stats['rhat_max']:.3f})")
            print(f"  Percent bad R-hat: {stats['percent_bad']:.1f}%")
            if stats['num_stuck']:
                print(f"  Stuck weights: {stats['num_stuck']}")
            print(f"  Mean N_eff: {stats['neff_mean']:.1f}  (min {stats['neff_min']:.1f})")
            print(f"  Percent low N_eff: {stats['percent_low_neff']:.1f}%")

        if self.results['worst_params']:
            print("\n=== Worst Parameters ===")
            for param in sorted(self.results['worst_params'],
                                key=lambda x: (x['max_rhat'], -x['min_neff']), reverse=True):
                print(f"\n{param['param']} (layer {param['layer']}):")
                print(f"  Max R-hat: {param['max_rhat']:.3f}  ({param['percent_bad']:.1f}% bad)")
                print(f"  Min N_eff: {param['min_neff']:.1f}  ({param['percent_low_neff']:.1f}% low)")

    def run_diagnostics(self, mcmc_samples: Dict[str, jnp.ndarray]) -> Dict:
        """Analyze and print MCMC diagnostics summary in one go; returns the results"""
        results = self.analyze_samples(mcmc_samples)
        self.print_summary()
        return results
