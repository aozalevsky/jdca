"""Span-masked 21-state Perron-Frobenius mixture-prior ridge DCA (`span_dca`) and CLT-scaled APC (`apc_sqrt`).

Unifies 21-state ridge partial-correlation DCA with chimera / multi-domain invariance and shallow-MSA adaptivity,
with zero empirically fitted constants:

  1. Overlap-aware sequence weights (`overlap_weights`, gaps never match gaps) scaled by local domain coverage
     q_m = min(1, len_m / L_dom(m)) where L_dom(m) averages the per-column 75th-percentile sequence length over
     sequence m's non-gap positions (discounts short motif fragments while keeping full-domain homologs at q_m = 1).
  2. Span masking: each sequence contributes to columns between its first and last non-gap residue (inclusive),
     keeping internal deletions as the 21st state while masking external/terminal overhangs across domains.
  3. Local harmonic domain depth W_dom,i and per-component non-oscillatory Perron-Frobenius mean modes U_pf
     inject the exact mixture-prior mean coupling (f_i - 1/21)(f_j - 1/21)^T with exact weight
     pi_i = 21 * lam_i / (1 + 21 * lam_i) independently per domain (restoring shallow-MSA accuracy without
     cross-domain leakage or overhang artifacts).
  4. Native zero-constant per-column ridge lam_i = c / sqrt(max(W_i, 1)):
       - prior='auto' / 'sqrt20' (default): c = sqrt(Q - 1) = sqrt(20)  (20-AA single-site DOF standard error)
       - prior='ln21':                      c = ln(Q) = ln(21)          (21-state max Shannon entropy in nats)
       - or any positive float c.
  5. CLT-scaled least-squares APC (`apc_sqrt`) using K_ij = sqrt(C_span,ij), matching the null Frobenius-norm
     scaling E[||P_ij||_F | null] ~ sqrt(C_span,ij).
"""
import math
import sys

import numpy as np

from . import _jax as J
from .alignment import GAP, Q, as_codes, is_path
from .gauss import IndepDCA, _TILE, _connected_components, _occ_gram
from .weights import overlap_weights

_SPAN_CHUNK = 2048
_MAX_PF_MODES = 16


def resolve_span_prior(prior):
    """Resolve `prior` ('auto' / 'sqrt20' / 'ln21' / positive float) to the scalar ridge multiplier c."""
    if isinstance(prior, str):
        if prior in ('auto', 'sqrt20'):
            return math.sqrt(Q - 1)
        if prior == 'ln21':
            return math.log(Q)
        raise ValueError(f"prior={prior!r}: expected 'auto', 'sqrt20', 'ln21', or a positive float")
    if isinstance(prior, bool) or not isinstance(prior, (int, float, np.integer, np.floating)):
        raise ValueError(f"prior={prior!r}: expected 'auto', 'sqrt20', 'ln21', or a positive float")
    c = float(prior)
    if not (c > 0.0 and math.isfinite(c)):
        raise ValueError(f'prior={prior!r}: ridge multiplier must be positive and finite')
    return c


def apc_sqrt(S, C):
    """CLT-scaled least-squares average-product correction for partial-coverage / multi-domain score maps.

    Under independent columns, the null Frobenius norm of an off-diagonal coupling block over co-spanned rows
    scales as K_ij = sqrt(C_ij) (so K_ij^2 = C_ij). Agrees with classical off-diagonal APC on uniform C = 1
    (up to O(1/L) self-exclusion in the local mean) and decouples disjoint domains exactly when C_ij = 0.
    """
    S = np.asarray(S, dtype=np.float64)
    C = np.maximum(np.asarray(C, dtype=np.float64), 0.0)
    if C.shape != S.shape:
        raise ValueError(f'S shape {S.shape} != C shape {C.shape}')
    C = C.copy()
    np.fill_diagonal(C, 0.0)
    K = np.sqrt(C)
    den = np.maximum(C.sum(axis=1), 1e-6)
    m_i = (S * K).sum(axis=1) / den
    loc = (C @ m_i) / den
    denom = np.sqrt(np.maximum(np.outer(loc, loc), 1e-10))
    out = S - K * (np.outer(m_i, m_i) / denom)
    np.fill_diagonal(out, 0.0)
    return out


def _local_coverage_weights(Z, w_ov, quantile=0.75):
    """Per-sequence local domain coverage factor q_m = min(1, len_m / L_dom(m)) in [0, 1]."""
    O = (Z < GAP)
    sl = O.sum(axis=1).astype(np.float64)
    sl_i = sl.astype(np.int32)
    ulens = np.unique(sl_i)
    W_u = np.zeros((len(ulens), Z.shape[1]), dtype=np.float64)
    for idx, lv in enumerate(ulens):
        sel = (sl_i == lv)
        W_u[idx] = w_ov[sel] @ O[sel].astype(np.float64)
    cw = np.cumsum(W_u, axis=0)
    W_i = cw[-1]
    L_q = np.where(W_i > 0.0, ulens[np.argmax(cw >= (quantile * W_i)[None, :], axis=0)].astype(np.float64), 1.0)
    L_dom_m = (O.astype(np.float64) @ L_q) / np.maximum(sl, 1.0)
    return np.where(sl > 0.0, np.minimum(1.0, sl / np.maximum(L_dom_m, 1.0)), 0.0)


def _span_mask(Z):
    """Boolean (M, L) mask True on columns [first_non_gap, last_non_gap] for each row with >= 1 non-gap."""
    O = (Z < GAP)
    L = O.shape[1]
    any_ng = O.any(axis=1)
    first = np.argmax(O, axis=1)
    last = L - 1 - np.argmax(O[:, ::-1], axis=1)
    cols = np.arange(L)[None, :]
    return (cols >= first[:, None]) & (cols <= last[:, None]) & any_ng[:, None]


def _pf_per_comp_basis(C_occ, S_span, thresh=0.15, max_k=_MAX_PF_MODES):
    """Per-component non-oscillatory Perron-Frobenius domain basis U_pf (K_b, L) float32."""
    L = C_occ.shape[0]
    comps = _connected_components(C_occ > thresh)
    scored = []
    for c in comps:
        if len(c) < 2:
            continue
        sub = S_span[np.ix_(c, c)]
        ev, V = np.linalg.eigh(sub)
        rho = np.abs(V.sum(axis=0)) / np.maximum(np.abs(V).sum(axis=0), 1e-12)
        sel = np.flatnonzero((ev > 1.0) & (rho > 0.5))
        if len(sel) == 0:
            sel = np.array([len(ev) - 1])
        for idx in sel:
            e = float(ev[idx])
            if e <= 0.0:
                continue
            r = np.zeros(L, dtype=np.float32)
            vec = V[:, idx]
            if vec.sum() < 0.0:
                vec = -vec
            r[c] = (vec * np.sqrt(e)).astype(np.float32)
            scored.append((e, r))
    if not scored:
        return np.zeros((1, L), dtype=np.float32)
    scored.sort(key=lambda item: -item[0])
    return np.stack([r for _, r in scored[:max_k]], axis=0)


def _span_route(M, L, K_b, force_route=None):
    if force_route is not None:
        return force_route
    return 'woodbury' if (M + K_b) < (L * Q) / math.sqrt(2.0) else 'direct'


def _prepare_domain_terms(mask_np, w_use, W_ij, W_span_ij, fr_np, c):
    """Compute active column stats, local harmonic W_dom, U_pf, lam_L, sc_L, and v_L from Gram sums."""
    W_i = np.diag(W_ij).copy()
    active = W_i > 0.0
    W_span = np.where(active, np.diag(W_span_ij), 0.0)
    W_span_eff = np.where(np.outer(active, active), W_span_ij, 0.0)
    f_L = np.where(active[:, None], fr_np / np.maximum(W_span[:, None], 1e-12), 0.0)

    C_occ = W_ij / np.sqrt(np.maximum(np.outer(W_i, W_i), 1e-12))
    C_occ = np.where(np.outer(active, active), C_occ, 0.0)
    np.fill_diagonal(C_occ, 0.0)

    C_span = W_span_eff / np.sqrt(np.maximum(np.outer(W_span, W_span), 1e-12))
    np.fill_diagonal(C_span, 0.0)

    m_eff = (mask_np & active[None, :]).astype(np.float64)
    sl = m_eff.sum(axis=1)
    Dm = (m_eff @ W_span) / np.maximum(sl, 1.0)
    invD = np.where(sl > 0.5, w_use / np.maximum(Dm, 1e-12), 0.0) @ m_eff
    W_dom = np.where(W_span > 0.0, np.maximum(W_span, W_span / np.maximum(invD, 1e-12)), 0.0)

    S_span = W_span_eff / np.sqrt(np.maximum(np.outer(W_dom, W_dom), 1e-12))
    U_pf = _pf_per_comp_basis(C_occ, S_span, thresh=0.15, max_k=_MAX_PF_MODES)

    lam_L = np.where(active, np.maximum(c / np.sqrt(np.maximum(W_i, 1.0)), 1e-4), 1.0)
    pi_L = (Q * lam_L) / (1.0 + Q * lam_L)
    sc_L = np.where(active & (W_span > 0.0), 1.0 / np.sqrt(np.maximum(W_dom, 1e-12)), 0.0)
    v_L = np.where(active[:, None], (f_L - (1.0 / Q)) * np.sqrt(pi_L)[:, None], 0.0)

    pos = W_i[W_i >= 1.0]
    W_med = float(np.median(pos)) if len(pos) else max(float(w_use.sum()), 1.0)
    return dict(
        active=active, W_i=W_i, W_med=W_med, C_occ=C_occ, C_span=C_span,
        f_L=f_L, U_pf=U_pf, lam_L=lam_L, sc_L=sc_L, v_L=v_L,
    )


# ------------------------------------------------------------------------------------------------------------------------------ CPU
def _tiled_woodbury_norms_span(Y, dP, L, is_pc, tile=_TILE):
    """Off-diagonal 20x20 block norms of Y^T Y in tile x tile chunks (~26 MB peak scratch)."""
    r = Y.shape[0]
    Y20 = Y.reshape(r, L, Q)[:, :, :20]
    d20 = dP.reshape(L, Q)[:, :20].astype(np.float64)
    S = np.zeros((L, L), dtype=np.float64)
    for i0 in range(0, L, tile):
        i1 = min(L, i0 + tile)
        ni = i1 - i0
        Yi = np.ascontiguousarray(Y20[:, i0:i1, :].reshape(r, ni * 20))
        di = d20[i0:i1]
        for j0 in range(i0, L, tile):
            j1 = min(L, j0 + tile)
            nj = j1 - j0
            Yj = Yi if j0 == i0 else np.ascontiguousarray(Y20[:, j0:j1, :].reshape(r, nj * 20))
            B = (Yi.T @ Yj).reshape(ni, 20, nj, 20).astype(np.float64)
            if is_pc:
                dj = d20[j0:j1]
                B /= np.sqrt(np.maximum(di[:, :, None, None] * dj[None, None, :, :], 1e-12))
            else:
                B -= B.mean(1, keepdims=True)
                B -= B.mean(3, keepdims=True)
                B += B.mean((1, 3), keepdims=True)
            np.square(B, out=B)
            blk = np.sqrt(B.sum((1, 3)))
            S[i0:i1, j0:j1] = blk
            if j0 != i0:
                S[j0:j1, i0:i1] = blk.T
    np.fill_diagonal(S, 0.0)
    return S


def _direct_norms_cpu_span(T, dP, L, is_pc):
    """Off-diagonal 20x20 block norms from upper triangle of T = C^-1 in ~64 MB row bands."""
    d20 = dP.reshape(L, Q)[:, :20].astype(np.float64)
    S = np.zeros((L, L), dtype=np.float64)
    ch = max(1, (1 << 26) // (Q * T.shape[1] * 4))
    for i0 in range(0, L, ch):
        i1 = min(L, i0 + ch)
        B = T[i0 * Q:i1 * Q, i0 * Q:].reshape(i1 - i0, Q, L - i0, Q)[:, :20, :, :20].astype(np.float64)
        if is_pc:
            di = d20[i0:i1]
            dj = d20[i0:]
            B /= np.sqrt(np.maximum(di[:, :, None, None] * dj[None, None, :, :], 1e-12))
        else:
            B -= B.mean(1, keepdims=True)
            B -= B.mean(3, keepdims=True)
            B += B.mean((1, 3), keepdims=True)
        np.square(B, out=B)
        S[i0:i1, i0:] = np.sqrt(B.sum((1, 3)))
    S = np.triu(S, 1)
    return S + S.T


def _span_core_cpu(Z, w_ov, c, is_pc, coverage_quantile, use_apc, force_route=None):
    from scipy.linalg import blas, lapack

    M, L = Z.shape
    q_m = _local_coverage_weights(Z, w_ov, quantile=coverage_quantile)
    w_use = w_ov * q_m
    mask_np = _span_mask(Z)
    O = (Z < GAP).astype(np.float32)
    mask_f = mask_np.astype(np.float32)

    W_ij = np.zeros((L, L), dtype=np.float64)
    W_span_ij = np.zeros((L, L), dtype=np.float64)
    fr_np = np.zeros((L, Q), dtype=np.float64)
    col_ar = np.arange(L)
    for s0 in range(0, M, _SPAN_CHUNK):
        s1 = min(M, s0 + _SPAN_CHUNK)
        wb = w_use[s0:s1].astype(np.float32)
        Ob = O[s0:s1]
        mb = mask_f[s0:s1]
        W_ij += ((Ob * wb[:, None]).T @ Ob).astype(np.float64)
        W_span_ij += ((mb * wb[:, None]).T @ mb).astype(np.float64)
        Zb = Z[s0:s1].astype(np.int64)
        mw = (w_use[s0:s1, None] * mask_np[s0:s1]).astype(np.float64)
        np.add.at(fr_np, (np.broadcast_to(col_ar, Zb.shape), Zb), mw)

    t = _prepare_domain_terms(mask_np, w_use, W_ij, W_span_ij, fr_np, c)
    if int(t['active'].sum()) < 2:
        return np.zeros((L, L), dtype=np.float64), t['W_med'], t['W_i']

    U_pf = t['U_pf']
    K_b = U_pf.shape[0]
    D = L * Q
    f32_L = t['f_L'].astype(np.float32)
    sc32_L = t['sc_L'].astype(np.float32)
    v32_L = t['v_L'].astype(np.float32)
    lam_vec = np.repeat(t['lam_L'], Q).astype(np.float32)
    R_mean = (U_pf[:, :, None] * v32_L[None, :, :]).reshape(K_b, D).astype(np.float32)
    mask_act = (mask_np & t['active'][None, :]).astype(np.float32)

    def _build_r_chunk(s0, s1):
        n = s1 - s0
        Zb = Z[s0:s1].astype(np.int64)
        sw = (np.sqrt(w_use[s0:s1]).astype(np.float32)[:, None] * mask_act[s0:s1] * sc32_L[None, :])
        Rb = (-sw[:, :, None] * f32_L[None, :, :]).reshape(n, D)
        rr, cc = np.nonzero(mask_act[s0:s1] > 0.0)
        Rb[rr, cc * Q + Zb[rr, cc]] += sw[rr, cc]
        return Rb

    route = _span_route(M, L, K_b, force_route=force_route)
    if route == 'woodbury':
        r = M + K_b
        R = np.empty((r, D), dtype=np.float32)
        for s0 in range(0, M, _SPAN_CHUNK):
            s1 = min(M, s0 + _SPAN_CHUNK)
            R[s0:s1] = _build_r_chunk(s0, s1)
        R[M:] = R_mean
        RA = R / lam_vec[None, :]
        Gmat = blas.sgemm(1.0, RA, R, trans_b=1)
        del R
        Gmat[np.diag_indices_from(Gmat)] += 1.0
        Lc, info = lapack.spotrf(Gmat, lower=1, overwrite_a=1)
        if info:
            raise np.linalg.LinAlgError(f'span_dca woodbury spotrf info={info}')
        Y = blas.strsm(1.0, Lc, RA, lower=1, overwrite_b=1)
        del RA
        dP = (1.0 / lam_vec) - np.sum(Y * Y, axis=0)
        S = _tiled_woodbury_norms_span(Y, dP, L, is_pc)
    else:
        C = np.zeros((D, D), dtype=np.float32)
        for s0 in range(0, M, _SPAN_CHUNK):
            s1 = min(M, s0 + _SPAN_CHUNK)
            Rb = _build_r_chunk(s0, s1)
            C = blas.ssyrk(1.0, Rb.T, trans=0, lower=0, beta=1.0, c=C, overwrite_c=1)
        C = blas.ssyrk(1.0, R_mean.T, trans=0, lower=0, beta=1.0, c=C, overwrite_c=1)
        C[np.diag_indices_from(C)] += lam_vec
        cf, info = lapack.spotrf(C, lower=0, overwrite_a=1)
        if info:
            raise np.linalg.LinAlgError(f'span_dca direct spotrf info={info}')
        T, info = lapack.spotri(cf, lower=0, overwrite_c=1)
        if info:
            raise np.linalg.LinAlgError(f'span_dca direct spotri info={info}')
        dP = np.diag(T).copy()
        S = _direct_norms_cpu_span(T, dP, L, is_pc)

    if use_apc:
        S = apc_sqrt(S, t['C_span'])
    return S, t['W_med'], t['W_i']


# ------------------------------------------------------------------------------------------------------------------------------ GPU
def _span_gpu_programs(Lb, is_pc):
    j = J.jax()
    jnp, lax = j.numpy, j.lax
    Db = Lb * Q
    tile = min(_TILE, Lb)
    Lp = -(-Lb // tile) * tile
    nt = Lp // tile
    HI = lax.Precision.HIGHEST
    n_sub = _SPAN_CHUNK // 256

    def _tile_scores(Zm_p, dP_p, k1, is_dir):
        nongap = lambda X: X.reshape(256, tile, Q)[:, :, :20].reshape(256, tile * 20)

        def outer(ti, S):
            def inner(tj, S):
                i0, j0 = ti * tile, tj * tile
                k0 = lax.cond(is_dir, lambda: (j0 * Q) // 256, lambda: jnp.int32(0))

                def body(k, acc):
                    Zi = nongap(lax.dynamic_slice(Zm_p, (k * 256, i0 * Q), (256, tile * Q)))
                    Zj = nongap(lax.dynamic_slice(Zm_p, (k * 256, j0 * Q), (256, tile * Q)))
                    return acc + jnp.matmul(Zi.T, Zj, precision=HI)

                T = lax.fori_loop(k0, k1, body, jnp.zeros((tile * 20, tile * 20), jnp.float32)).reshape(tile, 20, tile, 20)
                if is_pc:
                    di = lax.dynamic_slice_in_dim(dP_p, i0 * Q, tile * Q).reshape(tile, Q)[:, :20]
                    dj = lax.dynamic_slice_in_dim(dP_p, j0 * Q, tile * Q).reshape(tile, Q)[:, :20]
                    T = T / jnp.sqrt(jnp.maximum(di[:, :, None, None] * dj[None, None, :, :], jnp.float32(1e-12)))
                else:
                    T = T - T.mean(1, keepdims=True) - T.mean(3, keepdims=True) + T.mean((1, 3), keepdims=True)
                return lax.dynamic_update_slice(S, jnp.sqrt((T ** 2).sum((1, 3))), (i0, j0))

            return lax.fori_loop(ti, nt, inner, S)

        return lax.fori_loop(0, nt, outer, jnp.zeros((Lp, Lp), jnp.float32))

    def stats_chunk(codes_b, mask_b, w_b):
        Ob = (codes_b < GAP).astype(jnp.float32)
        Wij = jnp.matmul((Ob * w_b[:, None]).T, Ob, precision=HI)
        Ws_ij = jnp.matmul((mask_b * w_b[:, None]).T, mask_b, precision=HI)

        def fstep(fr_a, sub):
            cb, mb, wb = sub
            Xb = j.nn.one_hot(cb, Q, dtype=jnp.float32) * mb[:, :, None]
            return fr_a + jnp.matmul(wb, Xb.reshape(256, Db), precision=HI), None

        fr = lax.scan(fstep, jnp.zeros(Db, jnp.float32),
                      (codes_b.reshape(n_sub, 256, Lb), mask_b.reshape(n_sub, 256, Lb), w_b.reshape(n_sub, 256)))[0]
        return Wij, Ws_ij, fr

    def gram_chunk(C_acc, codes_b, mask_b, w_b, f_b, sc_col):
        def gstep(C_a, sub):
            cb, mb, wb = sub
            Xb = j.nn.one_hot(cb, Q, dtype=jnp.float32)
            Rb = ((jnp.sqrt(wb)[:, None] * sc_col[None, :] * mb)[:, :, None] * (Xb - f_b[None, :, :])).reshape(256, Db)
            return C_a + jnp.matmul(Rb.T, Rb, precision=HI), None

        return lax.scan(gstep, C_acc,
                        (codes_b.reshape(n_sub, 256, Lb), mask_b.reshape(n_sub, 256, Lb), w_b.reshape(n_sub, 256)))[0]

    def solve_direct(C_emp, R_mean, lam_col, k1):
        lam_vec = jnp.repeat(lam_col, Q)
        C_reg = C_emp + jnp.matmul(R_mean.T, R_mean, precision=HI) + jnp.diag(lam_vec)
        Zm = j.scipy.linalg.solve_triangular(jnp.linalg.cholesky(C_reg), jnp.eye(Db, dtype=jnp.float32), lower=True)
        dP = jnp.sum(Zm * Zm, axis=0)
        Zm_p = jnp.pad(Zm, ((0, (-Db) % 256), (0, (Lp - Lb) * Q)))
        dP_p = jnp.pad(dP, (0, (Lp - Lb) * Q), constant_values=1.0)
        return _tile_scores(Zm_p, dP_p, k1, jnp.bool_(True))

    def solve_woodbury(codes_m, mask_m, w_m, f_b, sc_col, R_mean, lam_col, k1):
        rows_m = codes_m.shape[0]
        X = j.nn.one_hot(codes_m, Q, dtype=jnp.float32)
        R_emp = ((jnp.sqrt(w_m)[:, None] * sc_col[None, :] * mask_m)[:, :, None] * (X - f_b[None, :, :])).reshape(rows_m, Db)
        R_all = jnp.concatenate([R_emp, R_mean], axis=0)
        r_tot = R_all.shape[0]
        lam_vec = jnp.repeat(lam_col, Q)
        RA = R_all / lam_vec[None, :]
        Gmat = jnp.matmul(RA, R_all.T, precision=HI) + jnp.eye(r_tot, dtype=jnp.float32)
        Y = j.scipy.linalg.solve_triangular(jnp.linalg.cholesky(Gmat), RA, lower=True)
        dP = (1.0 / lam_vec) - jnp.sum(Y * Y, axis=0)
        Y_p = jnp.pad(Y, ((0, (-r_tot) % 256), (0, (Lp - Lb) * Q)))
        dP_p = jnp.pad(dP, (0, (Lp - Lb) * Q), constant_values=1.0)
        return _tile_scores(Y_p, dP_p, k1, jnp.bool_(False))

    return stats_chunk, gram_chunk, solve_direct, solve_woodbury


def _span_core_jax(Z, w_ov, c, is_pc, coverage_quantile, dev, use_apc, force_route=None):
    j = J.jax()
    M, L = Z.shape
    Lb = J.lbucket(L)
    Db = Lb * Q
    f32, i32 = np.float32, np.int32
    put = lambda a: j.device_put(a, dev)

    q_m = _local_coverage_weights(Z, w_ov, quantile=coverage_quantile)
    w_use = w_ov * q_m
    mask_np = _span_mask(Z)
    mask_f = mask_np.astype(f32)

    stats_chunk, gram_chunk, solve_direct, solve_woodbury = _span_gpu_programs(Lb, is_pc)
    e_st = J.aot(('sp_st', Lb), stats_chunk,
                 [((_SPAN_CHUNK, Lb), i32), ((_SPAN_CHUNK, Lb), f32), ((_SPAN_CHUNK,), f32)], dev)
    Wij_acc = Ws_acc = fr_acc = None
    for s0 in range(0, M, _SPAN_CHUNK):
        s1 = min(M, s0 + _SPAN_CHUNK)
        n = s1 - s0
        cb = np.full((_SPAN_CHUNK, Lb), Q, i32)
        cb[:n, :L] = Z[s0:s1]
        mb = np.zeros((_SPAN_CHUNK, Lb), f32)
        mb[:n, :L] = mask_f[s0:s1]
        wb = np.zeros(_SPAN_CHUNK, f32)
        wb[:n] = w_use[s0:s1]
        wij, wsij, fr = e_st(put(cb), put(mb), put(wb))
        Wij_acc = wij if Wij_acc is None else Wij_acc + wij
        Ws_acc = wsij if Ws_acc is None else Ws_acc + wsij
        fr_acc = fr if fr_acc is None else fr_acc + fr

    W_ij = np.asarray(Wij_acc, dtype=np.float64)[:L, :L]
    W_span_ij = np.asarray(Ws_acc, dtype=np.float64)[:L, :L]
    fr_np = np.asarray(fr_acc, dtype=np.float64).reshape(Lb, Q)[:L]

    t = _prepare_domain_terms(mask_np, w_use, W_ij, W_span_ij, fr_np, c)
    if int(t['active'].sum()) < 2:
        return np.zeros((L, L), dtype=np.float64), t['W_med'], t['W_i']

    U_pf = t['U_pf']
    K_b = U_pf.shape[0]
    f_pad = np.zeros((Lb, Q), f32)
    f_pad[:L] = t['f_L'].astype(f32)
    sc_pad = np.zeros(Lb, f32)
    sc_pad[:L] = t['sc_L'].astype(f32)
    lam_pad = np.ones(Lb, f32)
    lam_pad[:L] = t['lam_L'].astype(f32)
    R_m_pad = np.zeros((_MAX_PF_MODES, Lb, Q), f32)
    R_m_pad[:K_b, :L, :] = U_pf[:, :, None] * t['v_L'].astype(f32)[None, :, :]
    mask_act = (mask_np & t['active'][None, :]).astype(f32)

    route = _span_route(M, L, K_b, force_route=force_route)
    if route == 'direct':
        e_gr = J.aot(('sp_gr', Lb), gram_chunk,
                     [((Db, Db), f32), ((_SPAN_CHUNK, Lb), i32), ((_SPAN_CHUNK, Lb), f32),
                      ((_SPAN_CHUNK,), f32), ((Lb, Q), f32), ((Lb,), f32)], dev)
        e_sv = J.aot(('sp_sd', Lb, int(is_pc)), solve_direct,
                     [((Db, Db), f32), ((_MAX_PF_MODES, Db), f32), ((Lb,), f32), ((), i32)], dev)
        f_d, sc_d = put(f_pad), put(sc_pad)
        C_emp = put(np.zeros((Db, Db), f32))
        for s0 in range(0, M, _SPAN_CHUNK):
            s1 = min(M, s0 + _SPAN_CHUNK)
            n = s1 - s0
            cb = np.full((_SPAN_CHUNK, Lb), Q, i32)
            cb[:n, :L] = Z[s0:s1]
            mb = np.zeros((_SPAN_CHUNK, Lb), f32)
            mb[:n, :L] = mask_act[s0:s1]
            wb = np.zeros(_SPAN_CHUNK, f32)
            wb[:n] = w_use[s0:s1]
            C_emp = e_gr(C_emp, put(cb), put(mb), put(wb), f_d, sc_d)
        k1 = -(-(L * Q) // 256)
        S_d = e_sv(C_emp, put(R_m_pad.reshape(_MAX_PF_MODES, Db)), put(lam_pad), put(i32(k1)))
    else:
        rows_m = J.rbucket(M)
        e_wb = J.aot(('sp_sw', Lb, rows_m, int(is_pc)), solve_woodbury,
                     [((rows_m, Lb), i32), ((rows_m, Lb), f32), ((rows_m,), f32),
                      ((Lb, Q), f32), ((Lb,), f32), ((_MAX_PF_MODES, Db), f32), ((Lb,), f32), ((), i32)], dev)
        cm = np.full((rows_m, Lb), Q, i32)
        cm[:M, :L] = Z
        mm = np.zeros((rows_m, Lb), f32)
        mm[:M, :L] = mask_act
        wm = np.zeros(rows_m, f32)
        wm[:M] = w_use
        k1 = -(-(rows_m + _MAX_PF_MODES) // 256)
        S_d = e_wb(put(cm), put(mm), put(wm), put(f_pad), put(sc_pad),
                   put(R_m_pad.reshape(_MAX_PF_MODES, Db)), put(lam_pad), put(i32(k1)))

    S = np.asarray(S_d, dtype=np.float64)[:L, :L]
    S = np.triu(S, 1)
    S = S + S.T
    if use_apc:
        S = apc_sqrt(S, t['C_span'])
    return S, t['W_med'], t['W_i']


def _span_core(Z, w_raw, c, is_pc, threshold, min_ov, coverage_quantile, dev, use_apc, force_route=None):
    M, L = Z.shape
    if w_raw is None:
        w_ov, _ = overlap_weights(Z, threshold=threshold, min_ov=min_ov, dev=dev)
    else:
        w_ov = np.asarray(w_raw, dtype=np.float64)
    res = None
    if dev.platform != 'cpu':
        try:
            res = _span_core_jax(Z, w_ov, c, is_pc, coverage_quantile, dev, use_apc, force_route=force_route)
        except Exception as e:
            if 'RESOURCE_EXHAUSTED' not in str(e) and 'out of memory' not in str(e).lower():
                raise
            print(f'jdca: the span_dca map (M={M}, L={L}) does not fit in GPU memory; computing it on the CPU',
                  file=sys.stderr, flush=True)
    if res is None:
        res = _span_core_cpu(Z, w_ov, c, is_pc, coverage_quantile, use_apc, force_route=force_route)
    if not np.isfinite(res[0]).all():
        raise np.linalg.LinAlgError('non-finite span_dca scores')
    return res


def _span_run(Z, c, is_pc, threshold, min_ov, coverage_quantile, win_thresh, win_half, comp_thresh, comp_min_L,
              dev, use_apc, w_raw=None, force_route=None):
    """Recursive dispatcher: connected-component split -> core (L <= win_thresh) or overlapping windows."""
    M, L = Z.shape
    if M < 2 or L < 2:
        return np.zeros((L, L), dtype=np.float64), float(M), np.full(L, float(M), dtype=np.float64)

    if w_raw is None and float(comp_thresh) > 0.0 and L > int(comp_min_L) and M > 2:
        W_raw = _occ_gram(Z[1:], dev)
        d_raw = np.diag(W_raw)
        inv_s = np.where(d_raw > 0, 1.0 / np.sqrt(np.maximum(d_raw, 1.0)), 0.0)
        C_raw = (W_raw * inv_s[:, None]) * inv_s[None, :]
        comps = [comp for comp in _connected_components(C_raw >= float(comp_thresh)) if len(comp) >= 2]
        if len(comps) >= 2 and (L > int(win_thresh) or max(len(comp) for comp in comps) < 0.85 * L):
            S_full = np.zeros((L, L), dtype=np.float64)
            W_full = np.zeros(L, dtype=np.float64)
            for comp in comps:
                Z_c = Z[:, comp]
                keep = np.flatnonzero((Z_c[1:] < GAP).any(axis=1)) + 1
                if len(keep) < 1:
                    W_full[comp] = 1.0
                    continue
                keep = np.concatenate([[0], keep])
                S_c, _, W_c = _span_run(
                    np.ascontiguousarray(Z_c[keep]), c, is_pc, threshold, min_ov, coverage_quantile,
                    win_thresh, win_half, 0.0, comp_min_L, dev, use_apc, w_raw=None, force_route=force_route,
                )
                S_full[np.ix_(comp, comp)] = S_c
                W_full[comp] = W_c
            pos = W_full[W_full >= 1.0]
            W_med = float(np.median(pos)) if len(pos) else 1.0
            return S_full, W_med, W_full

    if L <= int(win_thresh) or L <= 2 * int(win_half) + 1:
        return _span_core(Z, w_raw, c, is_pc, threshold, min_ov, coverage_quantile, dev, use_apc, force_route=force_route)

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
        St, _, Wt = _span_core(np.ascontiguousarray(Zt[keep]), wt, c, is_pc, threshold, min_ov, coverage_quantile,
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


def span_dca(alignment, prior='auto', score='pc', threshold=0.8, min_ov=15, coverage_quantile=0.75,
             max_gap_fraction=None, win_thresh=1200, win_half=500, comp_thresh=0.005, comp_min_L=800,
             device='auto', use_apc=True, w_raw=None, force_route=None):
    """Span-masked 21-state Perron-Frobenius mixture-prior ridge DCA with CLT-scaled APC (`apc_sqrt`).

    alignment: FASTA/A3M path or (M, L) int8 code matrix (0..19 = AA, 20 = gap).
    prior: 'auto' / 'sqrt20' (default: sqrt(20)/sqrt(W_i), 20-AA DOF), 'ln21' (ln(21)/sqrt(W_i), 21-state entropy),
      or a positive float c for c / sqrt(W_i).
    score: 'pc' (partial correlations of 20x20 non-gap block, default) or 'fn' (zero-sum-gauged Frobenius norm).
    threshold, min_ov: overlap_weights parameters (gaps never match gaps).
    coverage_quantile: per-column sequence-length quantile (default 0.75) for local domain-coverage weighting q_m.
    win_thresh, win_half, comp_thresh, comp_min_L: long-protein connected-component split and overlapping window settings.
    device: 'auto', 'server', 'gpu', or 'cpu'.
    Returns IndepDCA(scores (L, L) float64, meff float [median W_i], theta float [1 - threshold], col_meff (L,) float64 [W_i]).
    """
    c = resolve_span_prior(prior)
    if score not in ('pc', 'fn'):
        raise ValueError(f"score={score!r}: expected 'pc' or 'fn'")
    if not 0.0 <= float(threshold) <= 1.0:
        raise ValueError(f'threshold={threshold!r}: expected a fraction in [0, 1]')
    if float(min_ov) < 0.0:
        raise ValueError(f'min_ov={min_ov!r}: expected >= 0')
    if not 0.0 < float(coverage_quantile) <= 1.0:
        raise ValueError(f'coverage_quantile={coverage_quantile!r}: expected in (0, 1]')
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
            'span_dca', Z,
            dict(prior=prior, score=score, threshold=threshold, min_ov=min_ov, coverage_quantile=coverage_quantile,
                 win_thresh=win_thresh, win_half=win_half, comp_thresh=comp_thresh, comp_min_L=comp_min_L,
                 use_apc=use_apc, w_raw=w_raw, force_route=force_route),
            required=device == 'server',
        )
        if out is not None:
            return IndepDCA(*out)
        device = 'auto'
    dev = J.device(device)
    S, W_med, W_i = _span_run(
        Z, c, score == 'pc', float(threshold), float(min_ov), float(coverage_quantile),
        int(win_thresh), int(win_half), float(comp_thresh), int(comp_min_L),
        dev, bool(use_apc), w_raw=w_raw, force_route=force_route,
    )
    return IndepDCA(S, W_med, round(1.0 - float(threshold), 12), W_i)
