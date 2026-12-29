"""jdca: fast GPU/CPU direct-coupling analysis in JAX and BLAS (GaussDCA, ridge DCA, Humphreys et al., indep_gaussdca, span_dca)."""
from .alignment import read_alignment
from .gauss import DCA, IndepDCA, apc, apc_coocc, gaussdca, indep_gaussdca
from .ridge import humphreys_dca, ridge_dca
from .span import apc_sqrt, span_dca
from .weights import identity_counts, mean_identity, overlap_counts, overlap_weights, sequence_weights

__version__ = '0.2.0'


def ranking(scores, min_separation=5):
    """Position pairs (i < j, j - i >= min_separation; 0-based) sorted by decreasing score: (i, j, score) arrays."""
    import numpy as np
    i, j = np.triu_indices(scores.shape[0], min_separation)
    s = scores[i, j]
    keep = np.isfinite(s)                                   # a windowed map leaves pairs beyond the window unscored (NaN)
    i, j, s = i[keep], j[keep], s[keep]
    o = np.argsort(-s, kind='stable')
    return i[o], j[o], s[o]


__all__ = ['DCA', 'IndepDCA', 'apc', 'apc_coocc', 'apc_sqrt', 'gaussdca', 'humphreys_dca', 'identity_counts',
           'indep_gaussdca', 'mean_identity', 'overlap_counts', 'overlap_weights', 'ranking', 'read_alignment',
           'ridge_dca', 'sequence_weights', 'span_dca']
