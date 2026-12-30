"""jdca: fast GPU/CPU direct-coupling analysis in JAX and BLAS (GaussDCA, ridge DCA, Humphreys et al., indep_gaussdca, span_dca)."""
from .alignment import read_alignment, read_chains
from .gauss import DCA, IndepDCA, apc, apc_coocc, gaussdca, indep_gaussdca
from .ridge import humphreys_dca, ridge_dca
from .span import (BurialProxy, InterfacePosteriors, SpanDCA, apc_block, apc_rect, apc_sqrt,
                   block_zscore, burial_proxy, interface_posteriors, span_dca, surface_reweight)
from .weights import identity_counts, mean_identity, overlap_counts, overlap_weights, sequence_weights

__version__ = '0.2.3'


def ranking(scores, min_separation=5, chains=None):
    """Position pairs (i < j; 0-based) sorted by decreasing score: (i, j, score) arrays.

    When `chains` is None, keeps pairs with j - i >= `min_separation`. When `chains = (L_1, ..., L_K)` is given,
    `min_separation` applies only to intra-chain pairs; all inter-chain pairs are kept regardless of j - i.
    """
    import numpy as np
    L = scores.shape[0]
    if chains is None:
        i, j = np.triu_indices(L, min_separation)
    else:
        from .span import _validate_chains
        chains = _validate_chains(chains, L)
        cid = np.repeat(np.arange(len(chains), dtype=np.int32), chains)
        i, j = np.triu_indices(L, 1)
        keep_sep = (cid[i] != cid[j]) | ((j - i) >= int(min_separation))
        i, j = i[keep_sep], j[keep_sep]
    s = scores[i, j]
    keep = np.isfinite(s)                                   # a windowed map leaves pairs beyond the window unscored (NaN)
    i, j, s = i[keep], j[keep], s[keep]
    o = np.argsort(-s, kind='stable')
    return i[o], j[o], s[o]


__all__ = ['BurialProxy', 'DCA', 'IndepDCA', 'InterfacePosteriors', 'SpanDCA', 'apc', 'apc_block', 'apc_coocc',
           'apc_rect', 'apc_sqrt', 'block_zscore', 'burial_proxy', 'gaussdca', 'humphreys_dca', 'identity_counts',
           'indep_gaussdca', 'interface_posteriors', 'mean_identity', 'overlap_counts', 'overlap_weights', 'ranking',
           'read_alignment', 'read_chains', 'ridge_dca', 'sequence_weights', 'span_dca', 'surface_reweight']
