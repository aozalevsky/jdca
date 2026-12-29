"""GaussDCA (Baldassi et al., PLoS ONE 2014): the Frobenius-norm contact score of the inverse pseudocounted covariance.

The estimator is GaussDCA.jl's. With q states per column (the last one is the reference state, left out of the one-hot) the
pseudocounted covariance C = Pij - Pi Pi^T (pseudocount pc, weights w normalised to sum 1) is exactly the covariance of the mixture
(1 - pc) x alignment + pc x independent uniform columns:

    C = A + R^T R,  A = blockdiag(pc (I/q - 11^T/q^2)),
    R = [ sqrt((1 - pc) w_m) (x_m - f) ;  sqrt(pc (1 - pc)) (f - 1/q) ]      (x_m the one-hot of sequence m, f the weighted frequencies)

so C is never formed by subtracting nearly equal numbers. With r = M + 1 rows and D = (q - 1) L:
  r < D / sqrt(2): Woodbury, C^-1 = A^-1 - Y^T Y with Y = chol(I + R A^-1 R^T)^-1 R A^-1 (an r x r factorisation, no D x D inverse);
  otherwise:       C^-1 = Z^T Z with Z = chol(C)^-1.
The off-diagonal (q - 1) x (q - 1) blocks of C^-1 (up to sign) are zero-sum gauged and their Frobenius norms taken, then APC.
"""
from collections import namedtuple

import numpy as np

from . import _jax as J
from .alignment import GAP, Q, as_codes, is_path
from .weights import identity_counts, overlap_weights, sequence_weights

DCA = namedtuple('DCA', 'scores meff theta')
IndepDCA = namedtuple('IndepDCA', 'scores meff theta col_meff')


def apc(S, offdiagonal=True):
    """Average-product correction. offdiagonal=True: means over the off-diagonal entries (GaussDCA.jl's `correct_APC`),
    S - S_i. S_.j / (S.. (1 - 1/L)); False: means over all entries, the zero diagonal included, S - S_i. S_.j / S.. (the adaptive
    mode, and the formula of Humphreys et al.)."""
    L = S.shape[0]
    if not S.any():
        raise ValueError('every score is zero (the alignment carries no coupling signal): APC is undefined')
    if offdiagonal:
        s = S.sum(axis=0)
        out = S - np.outer(s, s) / (S.sum() * (1.0 - 1.0 / L))
    else:
        m = S.mean(axis=1)
        out = S - np.outer(m, m) / (S.mean() + 1e-10)
    np.fill_diagonal(out, 0.0)
    return out


def _route(M, L, s):
    return 'woodbury' if M + 1 < L * s / np.sqrt(2.0) else 'direct'


# ------------------------------------------------------------------------------------------------------------------------------ CPU
def _factor(Z, w, pc, q):
    M, L = Z.shape
    s = q - 1
    D = L * s
    x = Z.astype(np.int64)
    fr = np.zeros((L, Q))
    np.add.at(fr, (np.broadcast_to(np.arange(L), (M, L)), x), np.broadcast_to(w[:, None], (M, L)))
    f = fr[:, :s].reshape(D).astype(np.float32)
    sw = np.sqrt((1.0 - pc) * w).astype(np.float32)
    R = np.empty((M + 1, D), np.float32)
    np.multiply(-sw[:, None], f[None, :], out=R[:M])
    m, l = np.nonzero(x < s)
    R[m, l * s + x[m, l]] += sw[m]
    R[M] = np.float32(np.sqrt(pc * (1.0 - pc))) * (f - np.float32(1.0 / q))
    return R


def _inverse_cpu(Z, w, pc, eps, q):
    """The upper triangle of T (D x D float32) whose off-diagonal blocks equal those of C^-1 up to sign (BLAS / LAPACK, in place)."""
    from scipy.linalg import blas, lapack
    M, L = Z.shape
    s = q - 1
    R = _factor(Z, w, pc, q)
    a, b = pc / q + eps, pc / q ** 2
    if _route(M, L, s) == 'direct':
        T = blas.ssyrk(1.0, R.T, trans=0, lower=0)
        del R
        blk = (a * np.eye(s) - b).astype(np.float32)
        for i in range(L):
            T[i * s:(i + 1) * s, i * s:(i + 1) * s] += blk
        cf, info = lapack.spotrf(T, lower=0, overwrite_a=1)
        if info:
            raise np.linalg.LinAlgError(f'spotrf info={info}')
        T, info = lapack.spotri(cf, lower=0, overwrite_c=1)
        if info:
            raise np.linalg.LinAlgError(f'spotri info={info}')
        return T
    c = b / (a * (a - s * b))                            # (a I - b 11^T)^-1 = I/a + c 11^T
    Rb = R.reshape(M + 1, L, s)
    RA = (Rb / np.float32(a) + np.float32(c) * Rb.sum(-1, keepdims=True)).reshape(M + 1, L * s)
    G = blas.sgemm(1.0, RA, R, trans_b=1)
    del R, Rb
    G[np.diag_indices_from(G)] += 1.0
    Lc, info = lapack.spotrf(G, lower=1, overwrite_a=1)
    if info:
        raise np.linalg.LinAlgError(f'spotrf info={info}')
    Y = blas.strsm(1.0, Lc, RA, lower=1, overwrite_b=1)
    del RA
    return blas.ssyrk(1.0, Y.T, trans=0, lower=0)


def _block_norms_cpu(T, L, s):
    """Frobenius norms of the zero-sum-gauged off-diagonal blocks of T's upper triangle, in float64 row bands of ~64 MB."""
    S = np.zeros((L, L))
    ch = max(1, (1 << 26) // (s * T.shape[1] * 4))
    for i0 in range(0, L, ch):
        i1 = min(L, i0 + ch)
        B = T[i0 * s:i1 * s, i0 * s:].reshape(i1 - i0, s, L - i0, s).astype(np.float64)
        m1, m3, m13 = B.mean(1, keepdims=True), B.mean(3, keepdims=True), B.mean((1, 3), keepdims=True)
        B -= m1
        B -= m3
        B += m13
        np.square(B, out=B)
        S[i0:i1, i0:] = np.sqrt(B.sum((1, 3)))
    S = np.triu(S, 1)
    return S + S.T


# ------------------------------------------------------------------------------------------------------------------------------ GPU
_TILE = 128
_DROWS = 2048                  # the direct route's rows are padded to a multiple of this (zero weight): few programs per length bucket


def _programs(Lb, q):
    """The bucketed programs for Lb columns (`J.lbucket`) and q states: rows padded with zero weight and code Q, padded columns all-zero
    one-hots, the mean-difference row masked to the real columns. The contractions over sequences (the Gram matrix of the deep route and
    the tile products) are summed over 256-row chunks: one long float32 GPU contraction is ~50x less accurate than LAPACK's blocked
    sums, 256-row chunks match it at the same speed."""
    j = J.jax()
    jnp, lax = j.numpy, j.lax
    HI = lax.Precision.HIGHEST
    s = q - 1
    Db = Lb * s
    tile = min(_TILE, Lb)
    Lp = -(-Lb // tile) * tile

    def consts(pc, eps):
        a = pc / q + eps
        b = pc / q ** 2
        return a, b, b / (a * (a - s * b)), jnp.sqrt(pc * (1.0 - pc))

    def rows(codes, w, pc):
        X = j.nn.one_hot(codes, Q, dtype=jnp.float32)[:, :, :s].reshape(codes.shape[0], Db)
        f = jnp.matmul(w, X, precision=HI)
        return jnp.sqrt((1.0 - pc) * w)[:, None] * (X - f[None, :]), f

    def woodbury(codes, w, colm, pc, eps, mi):
        # row `mi` = M (zero weight) receives the mean-difference row
        a, b, c, su = consts(pc, eps)
        R, f = rows(codes, w, pc)
        R = lax.dynamic_update_slice(R, (su * (f - 1.0 / q) * colm)[None, :], (mi, jnp.int32(0)))
        r = R.shape[0]
        Rb = R.reshape(r, Lb, s)
        RA = (Rb / a + c * Rb.sum(-1, keepdims=True)).reshape(r, Db)
        G = jnp.matmul(RA, R.T, precision=HI) + jnp.eye(r, dtype=jnp.float32)
        Y = j.scipy.linalg.solve_triangular(jnp.linalg.cholesky(G), RA, lower=True)
        return jnp.pad(Y, ((0, 0), (0, (Lp - Lb) * s)))

    def direct(codes, w, colm, pc, eps):
        # the sequences stream through in 256-row chunks (one-hot built per chunk): memory for D x D matrices, whatever M
        a, b, _, su = consts(pc, eps)
        chunks = (codes.reshape(-1, 256, Lb), w.reshape(-1, 256))
        onehot = lambda c: j.nn.one_hot(c, Q, dtype=jnp.float32)[:, :, :s].reshape(256, Db)
        f = lax.scan(lambda F, cw: (F + jnp.matmul(cw[1], onehot(cw[0]), precision=HI), None), jnp.zeros(Db, jnp.float32), chunks)[0]

        def gram(S, cw):
            Y = jnp.sqrt((1.0 - pc) * cw[1])[:, None] * (onehot(cw[0]) - f[None, :])
            return S + jnp.matmul(Y.T, Y, precision=HI), None
        C = lax.scan(gram, jnp.zeros((Db, Db), jnp.float32), chunks)[0]
        m = su * (f - 1.0 / q) * colm
        C = C + jnp.outer(m, m)
        idx = jnp.arange(Lb)
        C = C.reshape(Lb, s, Lb, s).at[idx, :, idx, :].add((a * jnp.eye(s, dtype=jnp.float32) - b)[None]).reshape(Db, Db)
        Z = j.scipy.linalg.solve_triangular(jnp.linalg.cholesky(C), jnp.eye(Db, dtype=jnp.float32), lower=True)
        return jnp.pad(Z, ((0, (-Db) % 256), (0, (Lp - Lb) * s)))

    def tiles(Z, i0, j0, k0, k1):
        # (Z^T Z) for a tile x tile block of positions, summed over the 256-row chunks k0 .. k1 - 1. The chunks outside hold exact
        # zeros for these columns and are skipped: on the direct route Z = chol(C)^-1 is lower-triangular (no rows above j0*s) and
        # block-diagonal between real and padded positions (no rows past L*s); on the Woodbury route the padded rows are zero.
        def body(k, acc):
            Zi = lax.dynamic_slice(Z, (k * 256, i0 * s), (256, tile * s))
            Zj = lax.dynamic_slice(Z, (k * 256, j0 * s), (256, tile * s))
            return acc + jnp.matmul(Zi.T, Zj, precision=HI)
        T = lax.fori_loop(k0, k1, body, jnp.zeros((tile * s, tile * s), jnp.float32)).reshape(tile, s, tile, s)
        T = T - T.mean(1, keepdims=True) - T.mean(3, keepdims=True) + T.mean((1, 3), keepdims=True)
        return jnp.sqrt((T ** 2).sum((1, 3)))
    return woodbury, direct, tiles, tile, Lp


def _norms_jax(Z, w, pc, eps, q, dev):
    """Symmetric (L, L) block norms (diagonal 0, no APC) on a JAX device with bucketed, ahead-of-time compiled programs."""
    j = J.jax()
    M, L = Z.shape
    s = q - 1
    Lb = J.lbucket(L)
    Db = Lb * s
    woodbury, direct, tiles, tile, Lp = _programs(Lb, q)
    f32, i32 = np.float32, np.int32
    colm = np.zeros(Db, f32)
    colm[:L * s] = 1.0
    route = _route(M, L, s)
    rows = J.rbucket(M + 1) if route == 'woodbury' else -(-M // _DROWS) * _DROWS
    codes = np.full((rows, Lb), Q, i32)
    codes[:M, :L] = Z
    wv = np.zeros(rows, f32)
    wv[:M] = w
    put = lambda x: j.device_put(x, dev)
    if route == 'woodbury':
        e_z = J.aot(('gw', Lb, rows, q), woodbury, [((rows, Lb), i32), ((rows,), f32), ((Db,), f32), ((), f32), ((), f32), ((), i32)],
                    dev)
        Zm = e_z(put(codes), put(wv), put(colm), put(f32(pc)), put(f32(eps)), put(i32(M)))
        zr, k1 = rows, -(-(M + 1) // 256)                                         # rows past M + 1 are zero
    else:
        e_z = J.aot(('gd', Lb, rows, q), direct, [((rows, Lb), i32), ((rows,), f32), ((Db,), f32), ((), f32), ((), f32)], dev)
        Zm = e_z(put(codes), put(wv), put(colm), put(f32(pc)), put(f32(eps)))
        zr, k1 = Db + (-Db) % 256, -(-(L * s) // 256)                             # rows of padded positions are zero
    e_t = J.aot(('gt', Lb, zr, tile, q), tiles, [((zr, Lp * s), f32)] + [((), i32)] * 4, dev)
    S = np.zeros((Lp, Lp))
    for i0 in range(0, L, tile):
        for j0 in range(i0, L, tile):
            k0 = 0 if route == 'woodbury' else (j0 * s) // 256
            S[i0:i0 + tile, j0:j0 + tile] = np.asarray(e_t(Zm, put(i32(i0)), put(i32(j0)), put(i32(k0)), put(i32(k1))))
    del Zm
    S = S[:L, :L]
    S = np.triu(S, 1)
    return S + S.T


def _norms(Z, w, pc, eps, q, dev):
    """Symmetric (L, L) block norms on `dev`; a map that does not fit in GPU memory is computed on the CPU."""
    S = None
    if dev.platform != 'cpu':
        try:
            S = _norms_jax(Z, w, pc, eps, q, dev)
        except Exception as e:
            if 'RESOURCE_EXHAUSTED' not in str(e) and 'out of memory' not in str(e).lower():
                raise
            import sys
            print(f'jdca: the map (M={Z.shape[0]}, L={Z.shape[1]}) does not fit in GPU memory; computing it on the CPU',
                  file=sys.stderr, flush=True)
    if S is None:
        S = _block_norms_cpu(_inverse_cpu(Z, w, pc, eps, q), Z.shape[1], q - 1)
    if not np.isfinite(S).all():
        raise np.linalg.LinAlgError('non-finite scores')
    return S


# ------------------------------------------------------------------------------------------------------------------------------ API
MODES = {
    # GaussDCA.jl's estimator and defaults; q = the largest state code in the alignment (GaussDCA.jl's `q = maximum(Z)`)
    'auto': dict(pseudocount=0.8, theta='auto', max_gap_fraction=0.9, eps=0.0, apc_offdiagonal=True, states='max'),
    # adaptive: adaptive pseudocount, neighbours at identity >= 0.8 L, a 1e-4 diagonal, every sequence kept, APC over all entries, q = 21
    'adaptive': dict(pseudocount='adaptive', theta='identity0.8', max_gap_fraction=1.0, eps=1e-4, apc_offdiagonal=False, states=Q),
    # indep: continuous gap-masked independence-prior GaussDCA with overlap-aware weights and co-occupancy-weighted APC
    'indep': dict(pseudocount='adaptive', theta='identity0.8', max_gap_fraction=1.0, eps=1e-4, apc_offdiagonal=False, states=Q),
    # span: span-masked 21-state Perron-Frobenius mixture-prior ridge DCA (prior='auto' -> sqrt(20)/sqrt(W_i), CLT sqrt(C_span) APC)
    'span': dict(pseudocount='adaptive', theta='identity0.8', max_gap_fraction=1.0, eps=1e-4, apc_offdiagonal=False, states=Q),
}


def adaptive_pseudocount(M, L):
    """The adaptive mode's pseudocount: 0.5 when the alignment has more sequences than covariance columns (M > 20 L), else
    max(0.5, 0.95 - 0.45 M / (20 L))."""
    r = M / float(L * (Q - 1))
    return 0.5 if r > 1.0 else max(0.5, 0.95 - 0.45 * r)


def _check(cfg, window):
    pc, th, g = cfg['pseudocount'], cfg['theta'], cfg['max_gap_fraction']
    if pc != 'adaptive' and not 0.0 < float(pc) <= 1.0:
        raise ValueError(f'pseudocount={pc!r}: expected 0 < pseudocount <= 1 (0 leaves the covariance singular)')
    if th not in ('auto', 'identity0.8') and not 0.0 <= float(th) <= 1.0:
        raise ValueError(f"theta={th!r}: expected 'auto' or a fraction in [0, 1]")
    if not 0.0 <= float(g) <= 1.0:
        raise ValueError(f'max_gap_fraction={g!r}: expected a fraction in [0, 1]')
    if window is not None and (isinstance(window, bool) or not isinstance(window, (int, np.integer)) or window < 1):
        raise ValueError(f'window={window!r}: expected a positive integer')


def _informative(Z, q):
    """The number of columns holding a state other than the reference state (the gap, or code q - 1 when there is no gap). A column
    without one has exactly zero couplings; with fewer than two such columns every score is zero."""
    return int((Z < q - 1).any(axis=0).sum())


def gaussdca(alignment, mode='auto', pseudocount=None, theta=None, max_gap_fraction=None, window=None, device='auto', use_apc=True):
    """GaussDCA Frobenius contact scores.

    alignment: a FASTA / A3M path (read with the mode's `max_gap_fraction`) or an (M, L) matrix of codes 0..20 (used as given: no gap
      filter, and passing `max_gap_fraction` with a matrix is an error).
    mode: 'auto' (default) = GaussDCA.jl's estimator and defaults (pseudocount 0.8, theta 'auto', max_gap_fraction 0.9, q = the largest
      state code present); 'adaptive' = adaptive pseudocount (`adaptive_pseudocount`), sequences with identity >= 0.8 L as neighbours,
      a 1e-4 diagonal, no gap filter, APC over all entries, q = 21.
    pseudocount, theta, max_gap_fraction: override the mode's value ('auto' mode: theta = 'auto' or a fraction).
    window: None (default) = the whole-chain inverse; an integer w = the windowed map for chains too long for it (`_windowed`):
      tiles of 2w + 1 columns, each inverted on its own, scoring only pairs with |i - j| <= w (the rest NaN). A chain no longer than
      2w + 1 gets the whole-chain map.
    device: 'auto' (the jdca server if one is running, else a local GPU, else the CPU), 'server', 'gpu', 'cpu'.
    Returns DCA(scores (L, L) float64 with APC and a zero diagonal, meff, theta).
    """
    if mode not in MODES:
        raise ValueError(f'mode={mode!r}: expected one of {sorted(MODES)}')
    cfg = dict(MODES[mode])
    for k, v in (('pseudocount', pseudocount), ('theta', theta), ('max_gap_fraction', max_gap_fraction)):
        if v is not None:
            cfg[k] = v
    _check(cfg, window)
    if max_gap_fraction is not None and not is_path(alignment):
        raise ValueError('max_gap_fraction applies when reading a file; a matrix is used as given (filter it with '
                         'jdca.read_alignment(path, max_gap_fraction))')
    if mode == 'indep':
        th_opt = cfg['theta']
        if th_opt == 'auto':
            raise ValueError("mode='indep' does not support theta='auto'; pass a dissimilarity fraction in [0, 1]")
        threshold = 0.8 if th_opt == 'identity0.8' else 1.0 - float(th_opt)
        kw = dict(pseudocount=cfg['pseudocount'], threshold=threshold, eps=cfg['eps'],
                  max_gap_fraction=max_gap_fraction, device=device, use_apc=use_apc)
        if window is not None:
            kw['win_thresh'] = 2 * int(window) + 1
            kw['win_half'] = int(window)
        r = indep_gaussdca(alignment, **kw)
        return DCA(r.scores, r.meff, r.theta)
    if mode == 'span':
        if pseudocount is not None:
            raise ValueError("mode='span' uses native ridge prior='auto' (sqrt20); call jdca.span_dca(..., prior=...) to override it")
        th_opt = cfg['theta']
        if th_opt == 'auto':
            raise ValueError("mode='span' does not support theta='auto'; pass a dissimilarity fraction in [0, 1]")
        threshold = 0.8 if th_opt == 'identity0.8' else 1.0 - float(th_opt)
        from .span import span_dca
        kw = dict(threshold=threshold, max_gap_fraction=max_gap_fraction, device=device, use_apc=use_apc)
        if window is not None:
            kw['win_thresh'] = 2 * int(window) + 1
            kw['win_half'] = int(window)
        r = span_dca(alignment, **kw)
        return DCA(r.scores, r.meff, r.theta)
    Z = as_codes(alignment, cfg['max_gap_fraction'])
    q = int(Z.max()) + 1 if cfg['states'] == 'max' else int(cfg['states'])
    if q < 2:
        raise ValueError('the alignment has a single state: no couplings to estimate')
    if _informative(Z, q) < 2:
        raise ValueError('fewer than two columns hold an amino acid (or any state but the reference state): no couplings to estimate')
    if device in ('auto', 'server'):
        from . import server
        out = server.request('gaussdca', Z, dict(mode=mode, pseudocount=pseudocount, theta=theta, window=window, use_apc=use_apc),
                             required=device == 'server')
        if out is not None:
            return DCA(*out)
        device = 'auto'
    dev = J.device(device)
    M, L = Z.shape
    if cfg['theta'] == 'identity0.8':
        w = 1.0 / identity_counts(Z, int(np.ceil(0.8 * L - 1e-9)), dev)
        meff, th = float(w.sum()), 0.2
    else:
        w, meff, th = sequence_weights(Z, cfg['theta'], dev)
    w = w / meff
    if window is not None and L > 2 * int(window) + 1:
        return DCA(_windowed(Z, w, cfg, q, int(window), dev, use_apc), meff, th)
    pc = adaptive_pseudocount(M, L) if cfg['pseudocount'] == 'adaptive' else float(cfg['pseudocount'])
    S = _norms(Z, w, pc, cfg['eps'], q, dev)
    return DCA(apc(S, cfg['apc_offdiagonal']) if use_apc else S, meff, th)


def _windowed(Z, w, cfg, q, w0, dev, use_apc=True):
    """The windowed map for chains too long for the whole-chain inverse: GPU memory for the inverse independent of L.

    Tiles of nw = 2 w0 + 1 columns start every w0 columns. The weights come from the whole alignment and a tile's covariance is built
    from its own columns: with a fixed pseudocount ('auto' mode) it is exactly the sub-block of the whole-chain covariance, so only the
    inverse is local (the adaptive mode recomputes its pseudocount for the tile's width). Each tile's scores get APC on their own (the
    tiles' inverses are on different scales, so a correction mixing tiles would not match the scores it corrects). A pair (i, j) with
    |i - j| <= w0 lies in at least one tile; it is read from the tile whose centre is nearest to the pair's midpoint. Pairs further
    apart are NaN."""
    M, L = Z.shape
    nw = 2 * w0 + 1
    starts = np.arange(0, L - nw + 1, w0, dtype=np.int64)
    if starts[-1] != L - nw:
        starts = np.append(starts, L - nw)
    pc = adaptive_pseudocount(M, nw) if cfg['pseudocount'] == 'adaptive' else float(cfg['pseudocount'])
    tiles = []
    for s in starts:
        Zt = np.ascontiguousarray(Z[:, s:s + nw])
        if _informative(Zt, q) < 2:                     # no coupling in this tile: zeros (APC undefined)
            tiles.append(np.zeros((nw, nw)))
            continue
        T = _norms(Zt, w, pc, cfg['eps'], q, dev)
        tiles.append(apc(T, cfg['apc_offdiagonal']) if use_apc else T)
    tiles = np.stack(tiles)
    ar = np.arange(L)
    S = np.full((L, L), np.nan)
    np.fill_diagonal(S, 0.0)
    for d in range(1, w0 + 1):
        i = ar[:L - d]
        j = i + d
        want = (i + j) // 2 - w0
        k = np.clip(np.searchsorted(starts, want), 0, len(starts) - 1)
        for kk in (k - 1, k + 1):
            kk = np.clip(kk, 0, len(starts) - 1)
            better = (np.abs(starts[kk] - want) < np.abs(starts[k] - want)) & (starts[kk] <= i) & (starts[kk] + nw > j)
            k = np.where(better, kk, k)
        k = np.where((starts[k] <= i) & (starts[k] + nw > j), k, np.clip(np.searchsorted(starts, j - nw + 1), 0, len(starts) - 1))
        S[i, j] = S[j, i] = tiles[k, i - starts[k], j - starts[k]]
    return S


# ---------------------------------------------------------------------------- Continuous gap-masked independence-prior GaussDCA
def apc_coocc(S, C_occ):
    """Co-occupancy-weighted average-product correction for gap-masked independence-prior GaussDCA."""
    num_i = (S * C_occ).sum(axis=1)
    den_i = np.maximum(C_occ.sum(axis=1), 1e-6)
    m_i = num_i / den_i
    loc_mean = (C_occ @ m_i) / den_i
    denom_ij = np.sqrt(np.maximum(np.outer(loc_mean, loc_mean), 1e-10))
    out = C_occ * (S - np.outer(m_i, m_i) / np.maximum(denom_ij, 1e-10))
    np.fill_diagonal(out, 0.0)
    return out


def _occ_gram_kernel():
    j = J.jax()
    jnp = j.numpy
    return lambda O: j.lax.dot_general(O, O, (((0,), (0,)), ((), ())), preferred_element_type=jnp.int32)


def _occ_gram(Z, dev, max_rows_est=4000):
    """Co-occupancy Gram W = O^T O (L x L float64), exact on all rows when M <= max_rows_est or L <= 1000."""
    Z = np.asarray(Z, np.int8)
    M, L = Z.shape
    scale = 1.0
    if L > 1000 and M > max_rows_est:
        rng = np.random.default_rng(0)
        idx = np.concatenate([[0], np.sort(rng.choice(np.arange(1, M), max_rows_est - 1, replace=False))])
        Z = Z[idx]
        scale = float(M) / float(len(idx))
        M = len(idx)
    chunk = 2048
    if dev.platform != 'cpu':
        j = J.jax()
        Lb = J.lbucket(L)
        e_g = J.aot(('occ_gram', chunk, Lb), _occ_gram_kernel(), [((chunk, Lb), np.int8)], dev)
        put = lambda x: j.device_put(x, dev)
        W_acc = None
        for s0 in range(0, M, chunk):
            s1 = min(M, s0 + chunk)
            Ob = np.zeros((chunk, Lb), dtype=np.int8)
            Ob[:s1 - s0, :L] = (Z[s0:s1] < GAP)
            g = e_g(put(Ob))
            W_acc = g if W_acc is None else W_acc + g
        W = np.asarray(W_acc, dtype=np.float64)[:L, :L] if W_acc is not None else np.zeros((L, L), dtype=np.float64)
    else:
        W = np.zeros((L, L), dtype=np.float64)
        for s0 in range(0, M, chunk):
            Oc = (Z[s0:min(M, s0 + chunk)] < GAP).astype(np.float32)
            W += (Oc.T @ Oc).astype(np.float64)
    if scale != 1.0:
        W *= scale
    return W


def _connected_components(adj):
    """BFS connected components on boolean adjacency matrix (L, L), each sorted ascending."""
    L = adj.shape[0]
    vis = np.zeros(L, dtype=bool)
    comps = []
    for i in range(L):
        if vis[i]:
            continue
        stack = [i]
        vis[i] = True
        comp = []
        while stack:
            u = stack.pop()
            comp.append(u)
            nbs = np.flatnonzero(adj[u] & ~vis)
            if len(nbs):
                vis[nbs] = True
                stack.extend(nbs.tolist())
        comps.append(np.sort(np.asarray(comp, dtype=np.int64)))
    return comps


def _tiled_woodbury_norms_cpu(Y, L, s, C_occ_mask=None, tile=128):
    """Frobenius norms of zero-sum-gauged off-diagonal blocks of Y^T Y in tile x tile chunks on CPU."""
    M = Y.shape[0]
    Y3 = Y.reshape(M, L, s)
    S = np.zeros((L, L), dtype=np.float64)
    for i0 in range(0, L, tile):
        i1 = min(L, i0 + tile)
        ni = i1 - i0
        Yi = np.ascontiguousarray(Y3[:, i0:i1, :].reshape(M, ni * s))
        for j0 in range(i0, L, tile):
            j1 = min(L, j0 + tile)
            if C_occ_mask is not None and not C_occ_mask[i0:i1, j0:j1].any():
                continue
            nj = j1 - j0
            Yj = Yi if j0 == i0 else np.ascontiguousarray(Y3[:, j0:j1, :].reshape(M, nj * s))
            B = (Yi.T @ Yj).reshape(ni, s, nj, s).astype(np.float64)
            m1, m3, m13 = B.mean(1, keepdims=True), B.mean(3, keepdims=True), B.mean((1, 3), keepdims=True)
            B -= m1
            B -= m3
            B += m13
            np.square(B, out=B)
            blk = np.sqrt(B.sum((1, 3)))
            S[i0:i1, j0:j1] = blk
            if j0 != i0:
                S[j0:j1, i0:i1] = blk.T
    np.fill_diagonal(S, 0.0)
    return S


def _indep_programs(Lb):
    """Bucketed GPU programs for gap-masked independence-prior GaussDCA on Lb columns (q = 21, s = 20)."""
    j = J.jax()
    jnp, lax = j.numpy, j.lax
    HI = lax.Precision.HIGHEST
    q = Q
    s = Q - 1
    Db = Lb * s
    tile = min(_TILE, Lb)
    Lp = -(-Lb // tile) * tile

    def stats(codes, w_raw, colm_L, pc, kappa):
        chunks = (codes.reshape(-1, 256, Lb), w_raw.reshape(-1, 256))

        def step(carry, cw):
            W_ij_acc, fr_acc = carry
            cb, wb = cw
            Ob = (cb < s).astype(jnp.float32)
            W_ij_acc = W_ij_acc + jnp.matmul((Ob * wb[:, None]).T, Ob, precision=HI)
            Xb = j.nn.one_hot(cb, s, dtype=jnp.float32).reshape(256, Db)
            fr_acc = fr_acc + jnp.matmul(wb, Xb, precision=HI)
            return (W_ij_acc, fr_acc), None

        (W_ij, fr), _ = lax.scan(step, (jnp.zeros((Lb, Lb), jnp.float32), jnp.zeros(Db, jnp.float32)), chunks)
        W_i = jnp.diag(W_ij)
        W_safe = jnp.maximum(W_i, jnp.float32(1e-12))
        f = fr.reshape(Lb, s) / W_safe[:, None]
        alpha = (W_i / (W_i + kappa)) * colm_L
        scale_col = jnp.sqrt((1.0 - pc) * alpha / W_safe) * colm_L
        return W_i, W_ij, f, alpha, scale_col

    def woodbury(codes, w_raw, colm_L, pc, eps, kappa):
        r = codes.shape[0]
        W_i, W_ij, f, alpha, scale_col = stats(codes, w_raw, colm_L, pc, kappa)
        sw_row = jnp.sqrt(w_raw)
        O = (codes < s).astype(jnp.float32)
        X = j.nn.one_hot(codes, s, dtype=jnp.float32)
        R = (sw_row[:, None] * scale_col[None, :] * O)[:, :, None] * (X - f[None, :, :])
        # Exact rank-1 Sherman-Morrison for A_i^-1 = (A_0 + gamma_i u_i u_i^T)^-1, A_0 = a I - b 11^T
        a = pc / q + eps
        b = pc / (q * q)
        c = b / (a * (a - s * b))
        gamma = pc * (1.0 - pc) * alpha
        u = f - jnp.float32(1.0 / q)
        v = u / a + c * u.sum(axis=-1, keepdims=True)
        beta = gamma / (1.0 + gamma * (u * v).sum(axis=-1))
        rv = (R * v[None, :, :]).sum(axis=-1)
        RA = R / a + c * R.sum(axis=-1, keepdims=True) - (beta[None, :] * rv)[:, :, None] * v[None, :, :]
        RA2 = RA.reshape(r, Db)
        G = jnp.matmul(RA2, R.reshape(r, Db).T, precision=HI) + jnp.eye(r, dtype=jnp.float32)
        Y = j.scipy.linalg.solve_triangular(jnp.linalg.cholesky(G), RA2, lower=True)
        return jnp.pad(Y, ((0, 0), (0, (Lp - Lb) * s))), W_i, W_ij

    def direct(codes, w_raw, colm_L, pc, eps, kappa):
        W_i, W_ij, f, alpha, scale_col = stats(codes, w_raw, colm_L, pc, kappa)
        chunks = (codes.reshape(-1, 256, Lb), w_raw.reshape(-1, 256))

        def gram(C_acc, cw):
            cb, wb = cw
            Ob = (cb < s).astype(jnp.float32)
            Xb = j.nn.one_hot(cb, s, dtype=jnp.float32)
            Rb = ((jnp.sqrt(wb)[:, None] * scale_col[None, :] * Ob)[:, :, None] * (Xb - f[None, :, :])).reshape(256, Db)
            return C_acc + jnp.matmul(Rb.T, Rb, precision=HI), None

        C = lax.scan(gram, jnp.zeros((Db, Db), jnp.float32), chunks)[0]
        a = pc / q + eps
        b = pc / (q * q)
        c_f = pc * (1.0 - pc)
        df = f - jnp.float32(1.0 / q)
        A_blk = (a * jnp.eye(s, dtype=jnp.float32) - b)[None, :, :] + (c_f * alpha)[:, None, None] * (df[:, :, None] * df[:, None, :])
        idx = jnp.arange(Lb)
        C = C.reshape(Lb, s, Lb, s).at[idx, :, idx, :].add(A_blk).reshape(Db, Db)
        Z = j.scipy.linalg.solve_triangular(jnp.linalg.cholesky(C), jnp.eye(Db, dtype=jnp.float32), lower=True)
        return jnp.pad(Z, ((0, (-Db) % 256), (0, (Lp - Lb) * s))), W_i, W_ij

    nt = Lp // tile

    def tiles_all(Z, tile_mask, k1, is_direct):
        def outer(ti, S):
            def inner(tj, S):
                def compute(_):
                    i0 = ti * tile
                    j0 = tj * tile
                    k0 = jnp.where(is_direct, (j0 * s) // 256, jnp.int32(0))

                    def body(k, acc):
                        Zi = lax.dynamic_slice(Z, (k * 256, i0 * s), (256, tile * s))
                        Zj = lax.dynamic_slice(Z, (k * 256, j0 * s), (256, tile * s))
                        return acc + jnp.matmul(Zi.T, Zj, precision=HI)

                    T = lax.fori_loop(k0, k1, body, jnp.zeros((tile * s, tile * s), jnp.float32)).reshape(tile, s, tile, s)
                    T = T - T.mean(1, keepdims=True) - T.mean(3, keepdims=True) + T.mean((1, 3), keepdims=True)
                    return jnp.sqrt((T ** 2).sum((1, 3)))

                blk = lax.cond(tile_mask[ti, tj], compute, lambda _: jnp.zeros((tile, tile), jnp.float32), None)
                return lax.dynamic_update_slice(S, blk, (ti * tile, tj * tile))

            return lax.fori_loop(ti, nt, inner, S)

        return lax.fori_loop(0, nt, outer, jnp.zeros((Lp, Lp), jnp.float32))

    return woodbury, direct, tiles_all, tile, Lp


def _indep_core_cpu(Z, w_raw, pc, eps, kappa, use_apc, force_route=None):
    """CPU BLAS/LAPACK implementation of gap-masked independence-prior GaussDCA with analytic Sherman-Morrison."""
    from scipy.linalg import blas, lapack
    M, L = Z.shape
    q, s = Q, Q - 1
    D = L * s
    meff_tot = float(w_raw.sum())
    O = (Z < GAP).astype(np.float64)
    W_i = (w_raw[:, None] * O).sum(axis=0)
    W_med = float(np.median(W_i[W_i >= 1.0])) if (W_i >= 1.0).any() else max(meff_tot, 1.0)

    fr = np.zeros((L, s), dtype=np.float64)
    m_nz, l_nz = np.nonzero(Z < GAP)
    np.add.at(fr, (l_nz, Z[m_nz, l_nz].astype(np.intp)), w_raw[m_nz])
    W_safe = np.maximum(W_i, 1e-12)
    f = (fr / W_safe[:, None]).astype(np.float32)

    alpha = (W_i / (W_i + kappa)).astype(np.float32)
    scale_col = np.sqrt((1.0 - pc) * alpha / W_safe).astype(np.float32)
    sw_row = np.sqrt(w_raw).astype(np.float32)

    W_ij = (O * w_raw[:, None]).T @ O
    C_occ = W_ij / np.sqrt(np.maximum(np.outer(W_i, W_i), 1e-12))
    np.fill_diagonal(C_occ, 0.0)

    route = force_route or ('woodbury' if M < D / np.sqrt(2.0) else 'direct')
    if route == 'woodbury':
        R = np.zeros((M, L, s), dtype=np.float32)
        coef = sw_row[m_nz] * scale_col[l_nz]
        R[m_nz, l_nz, :] = -coef[:, None] * f[l_nz, :]
        R[m_nz, l_nz, Z[m_nz, l_nz].astype(np.intp)] += coef
        a = pc / q + eps
        b = pc / (q * q)
        c = b / (a * (a - s * b))
        gamma = pc * (1.0 - pc) * alpha.astype(np.float64)
        u = f.astype(np.float64) - 1.0 / q
        v = u / a + c * u.sum(axis=-1, keepdims=True)
        beta = (gamma / (1.0 + gamma * (u * v).sum(axis=-1))).astype(np.float32)
        v32 = v.astype(np.float32)
        a32, c32 = np.float32(a), np.float32(c)
        rv = (R * v32[None, :, :]).sum(axis=-1)
        RA = (R / a32 + c32 * R.sum(axis=-1, keepdims=True) - (beta[None, :] * rv)[:, :, None] * v32[None, :, :]).reshape(M, D)
        R2 = R.reshape(M, D)
        del R
        G = blas.sgemm(1.0, RA, R2, trans_b=1)
        del R2
        G[np.diag_indices_from(G)] += 1.0
        Lc, info = lapack.spotrf(G, lower=1, overwrite_a=1)
        if info:
            raise np.linalg.LinAlgError(f'woodbury spotrf info={info}')
        Y = blas.strsm(1.0, Lc, RA, lower=1, overwrite_b=1)
        del RA
        S = _tiled_woodbury_norms_cpu(Y, L, s, C_occ_mask=(C_occ > 1e-7) if use_apc else None)
    else:
        a = np.float32(pc / q + eps)
        b = np.float32(pc / (q * q))
        blk_base = a * np.eye(s, dtype=np.float32) - b
        c_f = np.float32(pc * (1.0 - pc))
        df = f - np.float32(1.0 / q)
        A_blk = blk_base[None, :, :] + (c_f * alpha)[:, None, None] * (df[:, :, None] * df[:, None, :])
        T = np.zeros((D, D), dtype=np.float32)
        rchunk = 2048
        for s0 in range(0, M, rchunk):
            s1 = min(M, s0 + rchunk)
            Zb = Z[s0:s1]
            mb = s1 - s0
            Rb = np.zeros((mb, L, s), dtype=np.float32)
            mn, ln = np.nonzero(Zb < GAP)
            cb = sw_row[s0 + mn] * scale_col[ln]
            Rb[mn, ln, :] = -cb[:, None] * f[ln, :]
            Rb[mn, ln, Zb[mn, ln].astype(np.intp)] += cb
            T = blas.ssyrk(1.0, Rb.reshape(mb, D).T, beta=1.0, c=T, trans=0, lower=0, overwrite_c=1)
            del Rb
        for i in range(L):
            T[i * s:(i + 1) * s, i * s:(i + 1) * s] += A_blk[i]
        cf_c, info = lapack.spotrf(T, lower=0, overwrite_a=1)
        if info:
            raise np.linalg.LinAlgError(f'direct spotrf info={info}')
        T, info = lapack.spotri(cf_c, lower=0, overwrite_c=1)
        if info:
            raise np.linalg.LinAlgError(f'direct spotri info={info}')
        S = _block_norms_cpu(T, L, s)

    return (apc_coocc(S, C_occ) if use_apc else S), W_med, W_i


def _indep_core_jax(Z, w_raw, pc, eps, kappa, dev, use_apc, force_route=None):
    """GPU JAX implementation of gap-masked independence-prior GaussDCA with bucketed AOT programs."""
    j = J.jax()
    M, L = Z.shape
    s = Q - 1
    D = L * s
    Lb = J.lbucket(L)
    Db = Lb * s
    woodbury, direct, tiles_all, tile, Lp = _indep_programs(Lb)
    nt = Lp // tile

    f32, i32 = np.float32, np.int32
    colm_L = np.zeros(Lb, f32)
    colm_L[:L] = 1.0
    route = force_route or ('woodbury' if M < D / np.sqrt(2.0) else 'direct')
    rows = J.rbucket(M) if route == 'woodbury' else -(-M // _DROWS) * _DROWS
    codes = np.full((rows, Lb), Q, i32)
    codes[:M, :L] = Z
    wv = np.zeros(rows, f32)
    wv[:M] = w_raw

    put = lambda x: j.device_put(x, dev)
    specs = [((rows, Lb), i32), ((rows,), f32), ((Lb,), f32), ((), f32), ((), f32), ((), f32)]
    if route == 'woodbury':
        e_z = J.aot(('igw', Lb, rows), woodbury, specs, dev)
        Zm, W_i_d, W_ij_d = e_z(put(codes), put(wv), put(colm_L), put(f32(pc)), put(f32(eps)), put(f32(kappa)))
        zr, k1, is_dir = rows, -(-M // 256), False
    else:
        e_z = J.aot(('igd', Lb, rows), direct, specs, dev)
        Zm, W_i_d, W_ij_d = e_z(put(codes), put(wv), put(colm_L), put(f32(pc)), put(f32(eps)), put(f32(kappa)))
        zr, k1, is_dir = Db + (-Db) % 256, -(-(L * s) // 256), True

    W_i = np.asarray(W_i_d, dtype=np.float64)[:L]
    W_ij = np.asarray(W_ij_d, dtype=np.float64)[:L, :L]
    meff_tot = float(w_raw.sum())
    W_med = float(np.median(W_i[W_i >= 1.0])) if (W_i >= 1.0).any() else max(meff_tot, 1.0)
    C_occ = W_ij / np.sqrt(np.maximum(np.outer(W_i, W_i), 1e-12))
    np.fill_diagonal(C_occ, 0.0)

    tile_mask = np.zeros((nt, nt), dtype=np.bool_)
    if use_apc:
        C_mask = C_occ > 1e-7
        for ti in range(nt):
            i0, i1 = ti * tile, min(L, (ti + 1) * tile)
            if i0 >= L:
                break
            for tj in range(ti, nt):
                j0, j1 = tj * tile, min(L, (tj + 1) * tile)
                if j0 >= L:
                    break
                tile_mask[ti, tj] = bool(C_mask[i0:i1, j0:j1].any())
    else:
        for ti in range(nt):
            if ti * tile >= L:
                break
            for tj in range(ti, nt):
                if tj * tile >= L:
                    break
                tile_mask[ti, tj] = True

    e_t = J.aot(('igt', Lb, zr, tile), tiles_all,
                [((zr, Lp * s), f32), ((nt, nt), np.bool_), ((), i32), ((), np.bool_)], dev)
    S = np.asarray(e_t(Zm, put(tile_mask), put(i32(k1)), put(np.bool_(is_dir))), dtype=np.float64)
    del Zm
    S = S[:L, :L]
    S = np.triu(S, 1)
    S = S + S.T
    return (apc_coocc(S, C_occ) if use_apc else S), W_med, W_i


def _indep_core(Z, w_raw, pseudocount, threshold, min_ov, eps, kappa, dev, use_apc, force_route=None):
    """Run core independence-prior GaussDCA on `dev` with GPU OOM fallback to CPU."""
    M, L = Z.shape
    if w_raw is None:
        w_raw, _ = overlap_weights(Z, threshold=threshold, min_ov=min_ov, dev=dev)
    else:
        w_raw = np.asarray(w_raw, dtype=np.float64)
    pc = adaptive_pseudocount(M, L) if pseudocount == 'adaptive' else float(pseudocount)
    res = None
    if dev.platform != 'cpu':
        try:
            res = _indep_core_jax(Z, w_raw, pc, eps, kappa, dev, use_apc, force_route=force_route)
        except Exception as e:
            if 'RESOURCE_EXHAUSTED' not in str(e) and 'out of memory' not in str(e).lower():
                raise
            import sys
            print(f'jdca: the indep map (M={M}, L={L}) does not fit in GPU memory; computing it on the CPU',
                  file=sys.stderr, flush=True)
    if res is None:
        res = _indep_core_cpu(Z, w_raw, pc, eps, kappa, use_apc, force_route=force_route)
    if not np.isfinite(res[0]).all():
        raise np.linalg.LinAlgError('non-finite scores')
    return res


def _indep_run(Z, pseudocount, threshold, min_ov, eps, kappa, win_thresh, win_half, comp_thresh, comp_min_L,
               dev, use_apc, w_raw=None, force_route=None):
    """Recursive dispatcher: connected-component block split -> core (L <= win_thresh) or overlapping windows."""
    M, L = Z.shape
    if M < 2 or L < 2:
        return np.zeros((L, L), dtype=np.float64), float(M), np.full(L, float(M), dtype=np.float64)

    if w_raw is None and float(comp_thresh) > 0.0 and L > int(comp_min_L) and M > 2:
        W_raw = _occ_gram(Z[1:], dev)
        d_raw = np.diag(W_raw)
        inv_s = np.where(d_raw > 0, 1.0 / np.sqrt(np.maximum(d_raw, 1.0)), 0.0)
        C_raw = (W_raw * inv_s[:, None]) * inv_s[None, :]
        comps = [c for c in _connected_components(C_raw >= float(comp_thresh)) if len(c) >= 2]
        if len(comps) >= 2 and (L > int(win_thresh) or max(len(c) for c in comps) < 0.85 * L):
            S_full = np.zeros((L, L), dtype=np.float64)
            W_full = np.zeros(L, dtype=np.float64)
            for comp in comps:
                Z_c = Z[:, comp]
                keep = np.flatnonzero((Z_c[1:] < GAP).any(axis=1)) + 1
                if len(keep) < 1:
                    W_full[comp] = 1.0
                    continue
                keep = np.concatenate([[0], keep])
                S_c, _, W_c = _indep_run(
                    np.ascontiguousarray(Z_c[keep]), pseudocount, threshold, min_ov, eps, kappa,
                    win_thresh, win_half, 0.0, comp_min_L, dev, use_apc, w_raw=None, force_route=force_route,
                )
                S_full[np.ix_(comp, comp)] = S_c
                W_full[comp] = W_c
            pos = W_full[W_full >= 1.0]
            W_med = float(np.median(pos)) if len(pos) else 1.0
            return S_full, W_med, W_full

    if L <= int(win_thresh) or L <= 2 * int(win_half) + 1:
        return _indep_core(Z, w_raw, pseudocount, threshold, min_ov, eps, kappa, dev, use_apc, force_route=force_route)

    # Overlapping window tiles for large single coupled components (L > win_thresh)
    w0 = int(win_half)
    nw = 2 * w0 + 1
    starts = list(range(0, L - nw + 1, w0))
    if not starts or starts[-1] != L - nw:
        starts.append(L - nw)
    starts_arr = np.asarray(starts, dtype=np.int64)
    tiles_S = []
    W_sum = np.zeros(L, dtype=np.float64)
    W_cnt = np.zeros(L, dtype=np.float64)
    for st in starts:
        Zt = Z[:, st:st + nw]
        keep = np.flatnonzero((Zt < GAP).any(axis=1))
        if len(keep) < 2:
            tiles_S.append(np.zeros((nw, nw), dtype=np.float64))
            continue
        if 0 not in keep:
            keep = np.concatenate([[0], keep])
        wt = None if w_raw is None else np.asarray(w_raw, dtype=np.float64)[keep]
        St, _, Wt = _indep_core(np.ascontiguousarray(Zt[keep]), wt, pseudocount, threshold, min_ov, eps, kappa,
                                dev, use_apc, force_route=force_route)
        tiles_S.append(St)
        W_sum[st:st + nw] += Wt
        W_cnt[st:st + nw] += 1.0
    W_i = np.where(W_cnt > 0, W_sum / np.maximum(W_cnt, 1.0), 1.0)
    S_out = np.zeros((L, L), dtype=np.float64)
    ar = np.arange(L, dtype=np.int64)
    for d in range(1, min(w0 + 1, L)):
        ii = ar[:L - d]
        jj = ii + d
        want = (ii + jj) // 2 - w0
        k = np.clip(np.searchsorted(starts_arr, want), 0, len(starts_arr) - 1)
        for kk in (np.clip(k - 1, 0, len(starts_arr) - 1), np.clip(k + 1, 0, len(starts_arr) - 1)):
            ok_kk = (starts_arr[kk] <= ii) & (starts_arr[kk] + nw > jj)
            ok_k = (starts_arr[k] <= ii) & (starts_arr[k] + nw > jj)
            better = ok_kk & (~ok_k | (np.abs(starts_arr[kk] - want) < np.abs(starts_arr[k] - want)))
            k = np.where(better, kk, k)
        for t_idx in np.unique(k):
            sel = (k == t_idx)
            st = int(starts_arr[t_idx])
            vals = tiles_S[t_idx][ii[sel] - st, jj[sel] - st]
            S_out[ii[sel], jj[sel]] = vals
            S_out[jj[sel], ii[sel]] = vals
    pos = W_i[W_i >= 1.0]
    W_med = float(np.median(pos)) if len(pos) else 1.0
    return S_out, W_med, W_i


def indep_gaussdca(alignment, pseudocount='adaptive', threshold=0.8, min_ov=15, eps=1e-4, kappa=5.0,
                   max_gap_fraction=None, win_thresh=1200, win_half=500, comp_thresh=0.005, comp_min_L=800,
                   device='auto', use_apc=True, w_raw=None, force_route=None):
    """Continuous gap-masked independence-prior GaussDCA with overlap-aware weights, co-occupancy-weighted APC,
    exact connected-component splitting, and overlapping windows for long proteins.

    Returns IndepDCA(scores (L, L) float64, meff float [median W_i], theta float [1 - threshold], col_meff (L,) float64 [W_i]).
    """
    if pseudocount != 'adaptive' and not 0.0 < float(pseudocount) <= 1.0:
        raise ValueError(f'pseudocount={pseudocount!r}: expected 0 < pseudocount <= 1 or "adaptive"')
    if not 0.0 <= float(threshold) <= 1.0:
        raise ValueError(f'threshold={threshold!r}: expected a fraction in [0, 1]')
    if float(min_ov) < 0.0:
        raise ValueError(f'min_ov={min_ov!r}: expected >= 0')
    if float(eps) < 0.0:
        raise ValueError(f'eps={eps!r}: expected >= 0')
    if float(kappa) < 0.0:
        raise ValueError(f'kappa={kappa!r}: expected >= 0')
    if force_route not in (None, 'woodbury', 'direct'):
        raise ValueError(f"force_route={force_route!r}: expected None, 'woodbury' or 'direct'")
    if max_gap_fraction is not None:
        if not is_path(alignment):
            raise ValueError('max_gap_fraction applies when reading a file; a matrix is used as given (filter it with '
                             'jdca.read_alignment(path, max_gap_fraction))')
        if not 0.0 <= float(max_gap_fraction) <= 1.0:
            raise ValueError(f'max_gap_fraction={max_gap_fraction!r}: expected a fraction in [0, 1]')
    if isinstance(win_half, bool) or not isinstance(win_half, (int, np.integer)) or int(win_half) < 1:
        raise ValueError(f'win_half={win_half!r}: expected a positive integer')
    if isinstance(win_thresh, bool) or not isinstance(win_thresh, (int, np.integer)) or int(win_thresh) < 2:
        raise ValueError(f'win_thresh={win_thresh!r}: expected an integer >= 2')

    mgf = 1.0 if max_gap_fraction is None else float(max_gap_fraction)
    Z = as_codes(alignment, mgf)
    if w_raw is not None:
        w_arr = np.asarray(w_raw, dtype=np.float64)
        if w_arr.ndim != 1 or len(w_arr) != Z.shape[0]:
            raise ValueError(f'w_raw must have shape ({Z.shape[0]},), got {w_arr.shape}')
        w_raw = w_arr
    if device in ('auto', 'server'):
        from . import server
        out = server.request(
            'indep_gaussdca', Z,
            dict(pseudocount=pseudocount, threshold=threshold, min_ov=min_ov, eps=eps, kappa=kappa,
                 win_thresh=win_thresh, win_half=win_half, comp_thresh=comp_thresh, comp_min_L=comp_min_L,
                 use_apc=use_apc, w_raw=w_raw, force_route=force_route),
            required=device == 'server',
        )
        if out is not None:
            return IndepDCA(*out)
        device = 'auto'
    dev = J.device(device)
    S, W_med, W_i = _indep_run(
        Z, pseudocount, float(threshold), float(min_ov), float(eps), float(kappa),
        int(win_thresh), int(win_half), float(comp_thresh), int(comp_min_L),
        dev, bool(use_apc), w_raw=w_raw, force_route=force_route,
    )
    return IndepDCA(S, W_med, 1.0 - float(threshold), W_i)
