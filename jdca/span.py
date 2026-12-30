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
import warnings
from typing import NamedTuple

import numpy as np

from . import _jax as J
from .alignment import GAP, Q, as_codes, is_path, read_chains
from .gauss import IndepDCA, _TILE, _connected_components, _occ_gram
from .weights import overlap_counts, overlap_weights

_SPAN_CHUNK = 2048
_MAX_PF_MODES = 16


class SpanDCA(IndepDCA):
    """span_dca result: 4-tuple (scores, meff, theta, col_meff) compatible with IndepDCA, plus optional (K, K) `pair_meff`."""

    def __new__(cls, scores, meff, theta, col_meff, pair_meff=None):
        self = super().__new__(cls, scores, meff, theta, col_meff)
        self.pair_meff = pair_meff
        return self

    def __reduce__(self):
        return (self.__class__, tuple(self) + (self.pair_meff,))


class BurialProxy(NamedTuple):
    """Pure-DCA intra-chain burial/surface proxy (`h_intra`, `burial` in [0,1], `z_intra`, per-chain `fold_snr`)."""
    h_intra: np.ndarray
    burial: np.ndarray
    z_intra: np.ndarray
    fold_snr: np.ndarray


class InterfacePosteriors(NamedTuple):
    """Bayesian per-chain-pair and 1D Noisy-OR per-residue interface posteriors from a multi-chain DCA map."""
    pair_prob: np.ndarray
    residue_prob: np.ndarray
    ppi_score: np.ndarray
    tail_excess: np.ndarray


def _validate_chains(chains, L):
    if isinstance(chains, (str, bytes)) or not hasattr(chains, '__iter__'):
        raise ValueError(f'chains={chains!r}: expected None or a sequence of positive integers summing to L={L}')
    out = []
    for x in chains:
        if isinstance(x, bool) or not isinstance(x, (int, np.integer)) or int(x) < 1:
            raise ValueError(f'chains={chains!r}: every chain length must be a positive integer')
        out.append(int(x))
    if not out or sum(out) != L:
        raise ValueError(f'chains={tuple(out)} must be positive integers summing to L={L}')
    return tuple(out)


def _chain_slices(chains):
    out, off = [], 0
    for Lc in chains:
        out.append(slice(off, off + Lc))
        off += Lc
    return out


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


def _fast_nanmedian(X, axis):
    """Exact C-vectorized nanmedian along axis 0 or 1 (assumes every slice along `axis` has >= 1 non-NaN)."""
    A = X.T if axis == 0 else X
    S = np.sort(A, axis=1)
    n = (~np.isnan(S)).sum(axis=1)
    r = np.arange(S.shape[0])
    return 0.5 * (S[r, (n - 1) // 2] + S[r, n // 2])


def apc_rect(S_ab, C_ab, n_iter=3):
    """Zero-parameter Tukey (1977) L1 median-polish rectangular APC on log(S_ij / sqrt(C_ij)).

    Fits additive row/column log-background effects robustly on active entries (preferring C > 0.01 per row/column,
    falling back to C > 1e-6), guarded against 100%-conserved zero rows/columns, and masks C_ab <= 1e-6 to 0.0.
    """
    S = np.asarray(S_ab, dtype=np.float64)
    C = np.maximum(np.asarray(C_ab, dtype=np.float64), 0.0)
    if S.ndim != 2 or C.shape != S.shape:
        raise ValueError(f'S_ab shape {S.shape} != C_ab shape {C.shape} (expected matching 2D matrices)')
    if isinstance(n_iter, bool) or not isinstance(n_iter, (int, np.integer)) or int(n_iter) < 1:
        raise ValueError(f'n_iter={n_iter!r}: expected a positive integer')
    if C.sum() < 1e-8:
        return np.zeros_like(S)
    K = np.sqrt(C)
    ok = (C > 1e-6) & (S > 1e-12) & np.isfinite(S)
    if int(ok.sum()) < 4:
        return np.where(ok, S, 0.0)
    fit = (C > 0.01) & ok
    row_fit_empty = ok.any(axis=1) & (~fit.any(axis=1))
    col_fit_empty = ok.any(axis=0) & (~fit.any(axis=0))
    if row_fit_empty.any():
        fit[row_fit_empty] = ok[row_fit_empty]
    if col_fit_empty.any():
        fit[:, col_fit_empty] = ok[:, col_fit_empty]
    row_ok = fit.any(axis=1)
    col_ok = fit.any(axis=0)
    with np.errstate(divide='ignore', invalid='ignore'):
        L = np.where(fit, np.log(np.maximum(S / np.maximum(K, 1e-6), 1e-12)), np.nan)
    a = np.zeros(S.shape[0], dtype=np.float64)
    b = np.zeros(S.shape[1], dtype=np.float64)
    R = L.copy()
    has_nan = bool(np.isnan(R).any())
    for _ in range(int(n_iter)):
        if row_ok.any():
            dr = np.zeros(S.shape[0], dtype=np.float64)
            dr[row_ok] = _fast_nanmedian(R[row_ok], axis=1) if has_nan else np.median(R[row_ok], axis=1)
            a += dr
            R = R - dr[:, None]
        if col_ok.any():
            dc = np.zeros(S.shape[1], dtype=np.float64)
            dc[col_ok] = _fast_nanmedian(R[:, col_ok], axis=0) if has_nan else np.median(R[:, col_ok], axis=0)
            b += dc
            R = R - dc[None, :]
    valid_rc = row_ok[:, None] & col_ok[None, :]
    bg = np.where(valid_rc, K * np.exp(np.clip(a[:, None] + b[None, :], -30.0, 30.0)), 0.0)
    return np.where(valid_rc & (C > 1e-6), S - bg, 0.0)


def apc_block(S, C, chains, n_iter=3):
    """Block-aware CLT-scaled APC: `apc_sqrt` on intra-chain diagonal blocks + Tukey `apc_rect` on inter-chain blocks."""
    S = np.asarray(S, dtype=np.float64)
    C = np.maximum(np.asarray(C, dtype=np.float64), 0.0)
    if S.ndim != 2 or S.shape[0] != S.shape[1] or C.shape != S.shape:
        raise ValueError(f'S shape {S.shape} and C shape {C.shape} must be matching square 2D matrices')
    chains = _validate_chains(chains, S.shape[0])
    out = np.zeros_like(S)
    sls = _chain_slices(chains)
    for a, sa in enumerate(sls):
        out[sa, sa] = apc_sqrt(S[sa, sa], C[sa, sa])
        for b in range(a + 1, len(sls)):
            sb = sls[b]
            blk = apc_rect(S[sa, sb], C[sa, sb], n_iter=n_iter)
            out[sa, sb] = blk
            out[sb, sa] = blk.T
    np.fill_diagonal(out, 0.0)
    return out


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _robust_loc_scale(v):
    """Median and Gaussian-consistent MAD (with IQR fallback when MAD collapses)."""
    v = np.asarray(v, dtype=np.float64)
    if v.size == 0:
        return 0.0, 0.0
    med = float(np.median(v))
    mad = 1.4826 * float(np.median(np.abs(v - med)))
    if mad < 1e-9 and v.size >= 4:
        q75, q25 = np.percentile(v, [75.0, 25.0])
        mad = float(q75 - q25) / 1.349
    return med, mad


def _bipartite_top3(Z2):
    """Greedy bipartite top-3 (distinct rows and distinct columns) on a 2D score matrix with -inf for inactive entries.

    Returns (mean_top3, mean_rank2_3). Dropping rank #1 gives breakdown-point = 1 against single-column hub artifacts.
    """
    Zc = Z2.copy()
    matched = []
    ncols = Zc.shape[1]
    for _ in range(3):
        fi = int(np.argmax(Zc))
        ri, cj = divmod(fi, ncols)
        val = float(Zc[ri, cj])
        if not math.isfinite(val):
            break
        matched.append(val)
        Zc[ri, :] = -np.inf
        Zc[:, cj] = -np.inf
    if len(matched) < 3:
        return -np.inf, -np.inf
    return float(sum(matched) / 3.0), float(0.5 * (matched[1] + matched[2]))


def _directed_row_peaks(S, sls):
    """Compute per-directed-chain-pair active row maxima, robust loc/scale, and chain-level MAD floor."""
    K = len(sls)
    pks, meds, mads = {}, {}, {}
    for a in range(K):
        sa = sls[a]
        for b in range(K):
            if a == b:
                continue
            Sab = S[sa, sls[b]]
            ac = np.isfinite(Sab) & (Sab != 0.0)
            ok = ac.any(axis=1)
            pk = np.where(ok, np.where(ac, Sab, -np.inf).max(axis=1), np.nan)
            pks[(a, b)] = pk
            v = pk[ok]
            meds[(a, b)], mads[(a, b)] = _robust_loc_scale(v) if v.size >= 4 else (0.0, 0.0)
    max_mad = [max([mads[(a, c)] for c in range(K) if c != a] + [0.0]) for a in range(K)]
    return pks, meds, mads, max_mad


def _row_peak_tail(pk, med, mad, max_mad_chain, L_chain):
    """Standardize row peaks with a 0.10*max_mad floor and return (z_dir, T_raw, T_trim) over top clamp(5%*L, 3, 10)."""
    ok = np.isfinite(pk)
    den = max(mad, 0.10 * max_mad_chain, 1e-6)
    z = np.where(ok, (pk - med) / den, 0.0)
    n_ok = int(ok.sum())
    if n_ok < 4:
        return z, 0.0, 0.0
    zs = np.sort(z[ok])
    k = min(max(int(round(0.05 * L_chain)), 3), 10, n_ok)
    t_raw = float(zs[-k:].mean())
    k_tr = min(k, n_ok - 1)
    t_trim = float(zs[-(k_tr + 1):-1].mean()) if k_tr >= 2 else t_raw
    return z, t_raw, t_trim


def _depth_gate(pm, meff_min):
    if pm is None:
        return 1.0
    if float(meff_min) <= 2.0:
        return 1.0 if pm >= float(meff_min) else 0.0
    return float(np.clip((pm - 2.0) / max(float(meff_min) - 2.0, 1e-6), 0.0, 1.0))


def _local_neg_diff_disp(Sk, mask, ms):
    """Compact (7x7) first-difference dispersion of negative-clipped S (zero bias from contacts or constant APC linkers)."""
    from scipy.ndimage import uniform_filter

    Lk = Sk.shape[0]
    X = np.where(mask, np.minimum(Sk, 0.0), 0.0)
    dx = np.zeros_like(X)
    mx = mask[:, 1:] & mask[:, :-1]
    dx[:, 1:] = np.where(mx, np.abs(X[:, 1:] - X[:, :-1]), 0.0)
    dy = np.zeros_like(X)
    my = mask[1:, :] & mask[:-1, :]
    dy[1:, :] = np.where(my, np.abs(X[1:, :] - X[:-1, :]), 0.0)
    m_d = np.zeros_like(mask)
    m_d[:, 1:] |= mx
    m_d[1:, :] |= my
    d = 0.5 * (dx + dy)
    num = uniform_filter(np.where(m_d, d, 0.0), size=7, mode='nearest')
    den = np.maximum(uniform_filter(m_d.astype(np.float64), size=7, mode='nearest'), 1e-6)
    sd = num / den
    idx = np.arange(Lk)
    dist = np.abs(idx[:, None] - idx[None, :])
    near = (dist >= ms) & (dist <= min(Lk - 1, ms + 20))
    dn = np.zeros(Lk, dtype=np.float64)
    for i in range(Lk):
        vi = sd[i, near[i]]
        if vi.size:
            dn[i] = float(np.median(vi))
    return sd, dn


def burial_proxy(scores, chains=None, col_meff=None, min_sep=6, topk=4):
    """Pure-DCA intra-chain burial/surface proxy computed solely from long-range intra-chain couplings.

    For each chain `k` (or the whole matrix when `chains=None`), computes over `|j - i| >= min_sep`
    (strictly excluding local secondary-structure bands `|j - i| < min_sep`):
    - `h_intra[i]`: mean of the top `topk` finite intra-chain couplings `scores[i, j]` with `|j - i| >= min_sep`
      (buried hydrophobic core residues accumulate many strong long-range intra-chain contacts; exposed surface
      and loop residues have low `h_intra`).
    - `z_intra[i]`: robust within-domain MAD Z-score of `h_intra` (calibrated on columns with `col_meff >= 2.0`
      when `col_meff` is supplied).
    - `fold_snr[k]`: length-invariant 75th-percentile long-range row tail contrast
      `p75_i((h_intra[i] - med_j S_ij) / scale_i) - sqrt(2 ln(max(L_eff, 8) / 2.5))`, where `scale_i` floors
      row MAD by its negative extreme spread (`(med - bot_k) / null_off`) so cross-domain near-zero blocks never
      collapse MAD (`~ -0.4` on pure noise, `<= +0.66` on unfolded IDPs / single-helix tails / shallow clonal MSAs,
      `+1.7..+10.2` on well-sampled folded domains).
    - `burial[i]`: smooth burial probability in `[0, 1]`, `fold_conf[i] * conf[i] * sigmoid(z_intra[i] - 0.5)`,
      where `fold_conf = clip((fold_snr - 0.70) / 1.0, 0, 1)` keeps unfolded IDPs, single-helix tails, and
      unconverged shallow/clonal chains neutral (`0`) even at high `col_meff`, and
      `conf[i] = clip((col_meff[i] - 2.0) / 8.0, 0, 1)` keeps shallow columns neutral when `col_meff` is given.

    Automatically detects disconnected multi-domain / chimeric single-chain blocks (and out-of-window zero regions)
    purely from the negative-half first-difference dispersion of `scores`, standardizing `z_intra` and `fold_conf`
    per co-spanned domain without requiring external co-occupancy matrices while leaving single-domain chains untouched.

    Returns `BurialProxy(h_intra, burial, z_intra, fold_snr)` (`(L,)`, `(L,)`, `(L,)`, `(K,)` float64).
    """
    S = np.asarray(scores, dtype=np.float64)
    if S.ndim != 2 or S.shape[0] != S.shape[1]:
        raise ValueError(f'scores must be a square 2D matrix, got shape {S.shape}')
    Ltot = S.shape[0]
    chains = (Ltot,) if chains is None else _validate_chains(chains, Ltot)
    if isinstance(min_sep, bool) or not isinstance(min_sep, (int, np.integer)) or int(min_sep) < 1:
        raise ValueError(f'min_sep={min_sep!r}: expected a positive integer')
    if isinstance(topk, bool) or not isinstance(topk, (int, np.integer)) or int(topk) < 1:
        raise ValueError(f'topk={topk!r}: expected a positive integer')
    if col_meff is not None:
        W = np.asarray(col_meff, dtype=np.float64)
        if W.shape != (Ltot,):
            raise ValueError(f'col_meff must have shape ({Ltot},), got {W.shape}')
    else:
        W = None

    h_intra = np.zeros(Ltot, dtype=np.float64)
    z_intra = np.zeros(Ltot, dtype=np.float64)
    burial = np.zeros(Ltot, dtype=np.float64)
    fold_snr = np.zeros(len(chains), dtype=np.float64)
    ms = int(min_sep)
    tk = int(topk)

    for ci, sl in enumerate(_chain_slices(chains)):
        Lk = sl.stop - sl.start
        if Lk <= ms:
            continue
        Sk = S[sl, sl]
        idx = np.arange(Lk)
        mask = (np.abs(idx[:, None] - idx[None, :]) >= ms) & np.isfinite(Sk)
        if W is not None:
            Wk = W[sl]
            ok_w = np.isfinite(Wk) & (Wk >= 2.0)
            conf = np.clip((np.nan_to_num(Wk, nan=0.0) - 2.0) / 8.0, 0.0, 1.0)
        else:
            ok_w = np.ones(Lk, dtype=bool)
            conf = np.ones(Lk, dtype=np.float64)

        # Detect disconnected multi-domain / chimeric blocks purely from negative-half dispersion
        is_chimera = False
        peer = None
        if Lk >= max(32, 2 * ms + 8):
            sd, dn = _local_neg_diff_disp(Sk, mask, ms)
            med_dn = float(np.median(dn[ok_w])) if ok_w.any() else float(np.median(dn))
            if med_dn > 1e-12:
                aff_geo = sd / np.sqrt(np.maximum(np.outer(dn, dn), 1e-24))
                act_c = ok_w & (dn > 0.10 * med_dn)
                if int(act_c.sum()) < 16:
                    act_c = np.ones(Lk, dtype=bool)
                if float((aff_geo[np.ix_(act_c, act_c)] < 0.25).mean()) >= 0.08:
                    is_chimera = True
                    peer = (
                        (sd >= 0.30 * np.maximum(dn[:, None], dn[None, :]))
                        & (dn[None, :] >= 0.25 * dn[:, None])
                        & (dn[None, :] > 1e-12)
                    )
                    np.fill_diagonal(peer, True)
                    too_small = peer.sum(axis=1) < min(Lk, max(16, ms + 4))
                    if too_small.any():
                        peer[too_small, :] = True

        hk = np.zeros(Lk, dtype=np.float64)
        rce = np.full(Lk, np.nan, dtype=np.float64)
        if not is_chimera:
            A = np.where(mask, Sk, -np.inf)
            k = min(tk, Lk - ms)
            top = np.sort(A, axis=1)[:, -k:]
            fin = np.isfinite(top)
            cnt = fin.sum(axis=1)
            hk = np.where(cnt > 0, np.where(fin, top, 0.0).sum(axis=1) / np.maximum(cnt, 1), 0.0)
            null_off = math.sqrt(2.0 * math.log(max(Lk, 8) / 2.5))
            for i in range(Lk):
                v = Sk[i, mask[i]]
                if v.size < 8:
                    continue
                rmed, rmad = _robust_loc_scale(v)
                bk = min(k, v.size)
                bot_k = float(np.partition(v, bk - 1)[:bk].mean())
                sc = max(rmad, max(rmed - bot_k, 0.0) / null_off)
                if sc > 1e-12:
                    rce[i] = (float(hk[i]) - rmed) / max(sc, 1e-6) - null_off
            ok_rce = np.isfinite(rce) & (ok_w if int((np.isfinite(rce) & ok_w).sum()) >= 8 else True)
            fsnr = float(np.percentile(rce[ok_rce], 75.0)) if ok_rce.any() else -1.0
            fold_snr[ci] = fsnr
            ref = hk[ok_w] if int(ok_w.sum()) >= 8 else hk
            med, mad = _robust_loc_scale(ref)
            zk = (hk - med) / max(mad, 1e-6) if mad > 1e-12 else np.zeros(Lk, dtype=np.float64)
            fold_conf_loc = float(np.clip((fsnr - 0.70) / 1.0, 0.0, 1.0))
        else:
            for i in range(Lk):
                mi = mask[i] & peer[i]
                if int(mi.sum()) < 8:
                    mi = mask[i]
                v = Sk[i, mi]
                if v.size == 0:
                    continue
                vs = np.sort(v)
                k = min(tk, vs.size)
                pt = float(vs[-k:].mean())
                hk[i] = pt
                if vs.size >= 8:
                    rmed, rmad = _robust_loc_scale(vs)
                    l_eff = int(peer[i].sum()) if int((mask[i] & peer[i]).sum()) >= 8 else Lk
                    null_off = math.sqrt(2.0 * math.log(max(l_eff, 8) / 2.5))
                    sc = max(rmad, max(rmed - float(vs[:k].mean()), 0.0) / null_off)
                    if sc > 1e-12:
                        rce[i] = (pt - rmed) / max(sc, 1e-6) - null_off
            ok_rce = np.isfinite(rce) & (ok_w if int((np.isfinite(rce) & ok_w).sum()) >= 8 else True)
            fsnr = float(np.percentile(rce[ok_rce], 75.0)) if ok_rce.any() else -1.0
            fold_snr[ci] = fsnr
            zk = np.zeros(Lk, dtype=np.float64)
            fs_loc = np.full(Lk, fsnr, dtype=np.float64)
            for i in range(Lk):
                pi = peer[i]
                pi_w = pi & ok_w
                ref_mask = pi_w if int(pi_w.sum()) >= 8 else pi
                med, mad = _robust_loc_scale(hk[ref_mask])
                zk[i] = (hk[i] - med) / max(mad, 1e-6) if mad > 1e-12 else 0.0
                r_mask = pi & np.isfinite(rce) & (ok_w if int((pi & np.isfinite(rce) & ok_w).sum()) >= 8 else True)
                if r_mask.any():
                    fs_loc[i] = float(np.percentile(rce[r_mask], 75.0))
            fold_conf_loc = np.clip((fs_loc - 0.70) / 1.0, 0.0, 1.0)

        h_intra[sl] = hk
        z_intra[sl] = zk
        burial[sl] = fold_conf_loc * conf * _sigmoid(zk - 0.5)

    return BurialProxy(h_intra, burial, z_intra, fold_snr)


def surface_reweight(scores, chains, col_meff=None, strength=0.25, min_sep=6, topk=4):
    """Downweight buried-core endpoints on inter-chain DCA blocks using the pure-DCA `burial_proxy`.

    Applies `w_i = 1 - strength * burial[i]` multiplicatively (`w_i * w_j`) to off-diagonal inter-chain blocks
    `(a, b)` (`a != b`) only, leaving intra-chain diagonal blocks `(k, k)` bit-exact untouched. Suppresses
    buried-core phylogenetic/indirect false positives on inter-chain contact rankings (`jdca.ranking`) with zero
    3D structure input.

    Always run PPI detection / gating (`block_zscore`, `interface_posteriors`) on the unmodified APC `scores`
    *before* calling `surface_reweight`, as multiplying null blocks by `w_a w_b^T` introduces rank-1 corner bias.
    """
    S = np.asarray(scores, dtype=np.float64)
    if S.ndim != 2 or S.shape[0] != S.shape[1]:
        raise ValueError(f'scores must be a square 2D matrix, got shape {S.shape}')
    if not (0.0 <= float(strength) <= 1.0):
        raise ValueError(f'strength={strength!r}: expected a value in [0, 1]')
    chains = _validate_chains(chains, S.shape[0])
    out = S.copy()
    if len(chains) < 2 or float(strength) == 0.0:
        return out
    bp = burial_proxy(S, chains=chains, col_meff=col_meff, min_sep=min_sep, topk=topk)
    w = 1.0 - float(strength) * bp.burial
    sls = _chain_slices(chains)
    for a, sa in enumerate(sls):
        for b in range(a + 1, len(sls)):
            sb = sls[b]
            blk = S[sa, sb] * (w[sa, None] * w[None, sb])
            out[sa, sb] = blk
            out[sb, sa] = blk.T
    return out


def interface_posteriors(scores, chains, pair_meff=None, col_meff=None, min_sep=6, meff_min=5.7,
                         surface_prior=0.25):
    """Pure-DCA Bayesian per-chain-pair interaction posterior and 1D Noisy-OR interface hotspot posterior.

    Adapts the per-chain-pair row-peak MAD standardization and Noisy-OR union posterior to multi-chain DCA maps,
    with breakdown-point-1 protection against single-column hub spikes and paralogous diagonal self-hits:
    - Directed row peaks `S_{i, b} = max_{j in b} S[i, j]` standardized per `(a, b)` using `median / max(1.4826*MAD,
      0.10 * max_c MAD_{a,c})`. Paralogous diagonal self-hits inflate the 1D row-peak MAD across the whole chain
      and collapse `tail_excess`, rejecting them without reading `.a3m` headers.
    - Trimmed top-`k` (`k = clamp(round(0.05 * L_a), 3, 10)`, dropping rank #1) taken as `T_trim_min = min(T_ab, T_ba)`
      combined with bipartite-matched 2D ranks #2-#3 excess `z_bip23` and `K`-aware sparsity prior
      `p0 = min(0.5, 2 / max(1, K - 1))` plus paired depth gate (`pair_meff`) yields calibrated `pair_prob[a, b]`.
    - Continuous unclipped `ppi_score[a, b] = 0.5 * z_bip3 + T_sym` ranks interacting vs non-interacting chain pairs.
    - Per-residue 1D Noisy-OR union `h_cross[i] = 1 - prod_{b != a} (1 - pair_prob[a, b] * sigmoid((z_{i,b} - 3)/0.75))`
      optionally modulated by `(1 - surface_prior * burial_proxy(...).burial)` yields `residue_prob[i]` in `[0, 1]`.

    Returns `InterfacePosteriors(pair_prob, residue_prob, ppi_score, tail_excess)`.
    """
    S = np.asarray(scores, dtype=np.float64)
    if S.ndim != 2 or S.shape[0] != S.shape[1]:
        raise ValueError(f'scores must be a square 2D matrix, got shape {S.shape}')
    Ltot = S.shape[0]
    chains = _validate_chains(chains, Ltot)
    K = len(chains)
    if not (0.0 <= float(surface_prior) <= 1.0):
        raise ValueError(f'surface_prior={surface_prior!r}: expected a value in [0, 1]')
    if pair_meff is not None:
        pm_arr = np.asarray(pair_meff, dtype=np.float64)
        if pm_arr.shape != (K, K):
            raise ValueError(f'pair_meff must have shape ({K}, {K}), got {pm_arr.shape}')
    else:
        pm_arr = None
    if col_meff is not None:
        W = np.asarray(col_meff, dtype=np.float64)
        if W.shape != (Ltot,):
            raise ValueError(f'col_meff must have shape ({Ltot},), got {W.shape}')
    else:
        W = None

    pair_prob = np.zeros((K, K), dtype=np.float64)
    ppi_score = np.zeros((K, K), dtype=np.float64)
    tail_excess = np.zeros((K, K), dtype=np.float64)
    residue_prob = np.zeros(Ltot, dtype=np.float64)
    if K < 2:
        return InterfacePosteriors(pair_prob, residue_prob, ppi_score, tail_excess)

    sls = _chain_slices(chains)
    pks, meds, mads, max_mad = _directed_row_peaks(S, sls)
    p0 = min(0.5, 2.0 / max(1, K - 1))
    logit_p0 = math.log(p0 / (1.0 - p0))
    z_dir = {}

    for a in range(K):
        sa = sls[a]
        for b in range(a + 1, K):
            sb = sls[b]
            Sab = S[sa, sb]
            act = np.isfinite(Sab) & (Sab != 0.0)
            n_act = int(act.sum())
            pm = float(pm_arr[a, b]) if pm_arr is not None else None
            if n_act < 16 or (pm is not None and pm < 2.0):
                z_dir[(a, b)] = np.zeros(chains[a], dtype=np.float64)
                z_dir[(b, a)] = np.zeros(chains[b], dtype=np.float64)
                continue
            vals = Sab[act]
            mu, sd = float(vals.mean()), max(float(vals.std()), 1e-6)
            Z2 = np.where(act, (Sab - mu) / sd, -np.inf)
            tau0 = math.sqrt(2.0 * math.log(max(n_act, 2))) + 2.0
            zb3, zb23 = _bipartite_top3(Z2)
            bip3_ex = (zb3 - tau0) if math.isfinite(zb3) else -10.0
            bip23_ex = (zb23 - tau0) if math.isfinite(zb23) else -10.0

            za, tra, tta = _row_peak_tail(pks[(a, b)], meds[(a, b)], mads[(a, b)], max_mad[a], chains[a])
            zb, trb, ttb = _row_peak_tail(pks[(b, a)], meds[(b, a)], mads[(b, a)], max_mad[b], chains[b])
            z_dir[(a, b)] = za
            z_dir[(b, a)] = zb
            t_sym = 0.5 * (tra + trb)
            t_tr_min = min(tta, ttb)
            g_dep = _depth_gate(pm, meff_min)
            w_ab = g_dep * float(_sigmoid(logit_p0 + 1.5 * (t_tr_min - 3.6)) * _sigmoid(1.5 * (bip23_ex + 1.0)))
            pair_prob[a, b] = pair_prob[b, a] = w_ab
            ppi_score[a, b] = ppi_score[b, a] = 0.5 * bip3_ex + t_sym
            tail_excess[a, b] = tail_excess[b, a] = t_tr_min

    bp = burial_proxy(S, chains=chains, col_meff=W, min_sep=min_sep) if float(surface_prior) > 0.0 else None
    for a, sa in enumerate(sls):
        prod = np.ones(chains[a], dtype=np.float64)
        for b in range(K):
            if b == a or pair_prob[a, b] <= 0.0:
                continue
            qb = _sigmoid((z_dir[(a, b)] - 3.0) / 0.75)
            prod *= (1.0 - pair_prob[a, b] * qb)
        hc = 1.0 - prod
        if bp is not None:
            hc = hc * (1.0 - float(surface_prior) * bp.burial[sa])
        residue_prob[sa] = hc

    return InterfacePosteriors(pair_prob, residue_prob, ppi_score, tail_excess)


def block_zscore(S, chains=None, pair_meff=None, min_sep=6, meff_min=5.7, null_gate=True, null_margin=2.0,
                 robust_gate=True, clip=None, return_gate=False):
    """Block-calibrated Z-score map for single- or multi-chain DCA score matrices.

    - Diagonal (intra-chain) blocks (k, k): mean/std over finite entries with |i - j| >= `min_sep` (exact monomer Z-score).
    - Off-diagonal (inter-chain) blocks (a, b): mean/std over active finite non-zero entries, gated by paired depth
      `pair_meff[a, b]` (0 below 2.0, linear ramp [2.0, `meff_min`], 1 above) and, when `null_gate=True`:
        - `robust_gate=True` (default): breakdown-point-1 bipartite-matched ranks #2-#3 excess
          `clip((z_bip23 - (sqrt(2 ln N_act) + 1.0)) / null_margin, 0, 1)` multiplied by trimmed row-peak MAD
          localization `clip((T_trim_min - 2.8) / 1.5, 0, 1)` (automatically rejects single-column hub spikes,
          heavy-tailed noise blocks, and paralogous diagonal self-hits without reading `.a3m` headers).
        - `robust_gate=False`: legacy 2D top-3 gate `clip((z_top3 - (sqrt(2 ln N_act) + 2.0)) / null_margin, 0, 1)`.
    - Optional `clip=(lo, hi)` clips active gated inter-chain Z-scores (leaving intra-chain blocks untouched).
    Returns Z (L, L) float64, or (Z, gate) with symmetric (K, K) gate matrix when `return_gate=True`.
    """
    S = np.asarray(S, dtype=np.float64)
    if S.ndim != 2 or S.shape[0] != S.shape[1]:
        raise ValueError(f'S must be a square 2D matrix, got shape {S.shape}')
    Ltot = S.shape[0]
    chains = (Ltot,) if chains is None else _validate_chains(chains, Ltot)
    K = len(chains)
    if isinstance(min_sep, bool) or not isinstance(min_sep, (int, np.integer)) or int(min_sep) < 1:
        raise ValueError(f'min_sep={min_sep!r}: expected a positive integer')
    if pair_meff is not None:
        pm_arr = np.asarray(pair_meff, dtype=np.float64)
        if pm_arr.shape != (K, K):
            raise ValueError(f'pair_meff must have shape ({K}, {K}), got {pm_arr.shape}')
    else:
        pm_arr = None
    if clip is not None:
        if len(clip) != 2 or float(clip[0]) > float(clip[1]):
            raise ValueError(f'clip={clip!r}: expected (lo, hi) with lo <= hi')
        lo, hi = float(clip[0]), float(clip[1])

    sls = _chain_slices(chains)
    Z = np.zeros((Ltot, Ltot), dtype=np.float64)
    gate = np.zeros((K, K), dtype=np.float64)

    for k, sl in enumerate(sls):
        Lk = chains[k]
        idx = np.arange(Lk)
        sep = np.abs(idx[:, None] - idx[None, :])
        Sk = S[sl, sl]
        off = Sk[(sep >= int(min_sep)) & np.isfinite(Sk)]
        mu = float(off.mean()) if off.size else 0.0
        sd = float(off.std()) if off.size else 1.0
        Zk = np.where(np.isfinite(Sk), (Sk - mu) / max(sd, 1e-6), 0.0)
        np.fill_diagonal(Zk, 0.0)
        Z[sl, sl] = Zk
        gate[k, k] = 1.0

    use_robust = bool(null_gate) and bool(robust_gate) and K >= 2
    if use_robust:
        pks, meds, mads, max_mad = _directed_row_peaks(S, sls)

    for a in range(K):
        sa = sls[a]
        for b in range(a + 1, K):
            sb = sls[b]
            Sab = S[sa, sb]
            act = np.isfinite(Sab) & (Sab != 0.0)
            n_act = int(act.sum())
            pm = float(pm_arr[a, b]) if pm_arr is not None else None
            if n_act < 16 or (pm is not None and pm < 2.0):
                continue
            vals = Sab[act]
            mu = float(vals.mean())
            sd = float(vals.std())
            Z_raw = np.where(act, (Sab - mu) / max(sd, 1e-6), 0.0)
            g_dep = _depth_gate(pm, meff_min)
            if not null_gate:
                g_sig = 1.0
            elif use_robust:
                Z2 = np.where(act, Z_raw, -np.inf)
                _, zb23 = _bipartite_top3(Z2)
                tau_bip = math.sqrt(2.0 * math.log(max(n_act, 2))) + 1.0
                g_bip = float(np.clip((zb23 - tau_bip) / max(float(null_margin), 1e-6), 0.0, 1.0)) if math.isfinite(zb23) else 0.0
                _, _, tta = _row_peak_tail(pks[(a, b)], meds[(a, b)], mads[(a, b)], max_mad[a], chains[a])
                _, _, ttb = _row_peak_tail(pks[(b, a)], meds[(b, a)], mads[(b, a)], max_mad[b], chains[b])
                g_loc = float(np.clip((min(tta, ttb) - 2.8) / 1.5, 0.0, 1.0))
                g_sig = g_bip * g_loc
            else:
                top3 = np.partition(Z_raw[act], -3)[-3:]
                z_top3 = float(top3.mean())
                tau0 = math.sqrt(2.0 * math.log(max(n_act, 2))) + 2.0
                g_sig = float(np.clip((z_top3 - tau0) / max(float(null_margin), 1e-6), 0.0, 1.0))
            g = g_dep * g_sig
            gate[a, b] = gate[b, a] = g
            if g > 0.0:
                Z_ab = g * Z_raw
                if clip is not None:
                    Z_ab = np.where(act, np.clip(Z_ab, lo, hi), 0.0)
                Z[sa, sb] = Z_ab
                Z[sb, sa] = Z_ab.T

    np.fill_diagonal(Z, 0.0)
    return (Z, gate) if return_gate else Z


def _local_coverage_weights(Z, w_ov, quantile=0.75):
    """Per-sequence local domain coverage factor q_m = min(1, len_m / L_dom(m)) in [0, 1]."""
    O = (Z < GAP)
    M, L = O.shape
    sl = O.sum(axis=1).astype(np.float64)
    sl_i = sl.astype(np.int32)
    order = np.argsort(sl_i, kind='stable')
    sl_s = sl_i[order]
    ulens, starts = np.unique(sl_s, return_index=True)
    if M * L <= 4_000_000:
        W_u = np.add.reduceat(O[order] * w_ov[order, None], starts, axis=0)
    else:
        W_u = np.zeros((len(ulens), L), dtype=np.float64)
        ends = np.append(starts[1:], M)
        for idx, (s0, s1) in enumerate(zip(starts, ends)):
            rows = order[s0:s1]
            W_u[idx] = w_ov[rows] @ O[rows].astype(np.float64)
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


def _eigh_gpu(sub, dev):
    """Bucketed GPU float32 symmetric eigendecomposition for positive modes (zero-padded eigenvalues are 0 <= 1)."""
    j = J.jax()
    n = sub.shape[0]
    Lb = J.lbucket(n)
    e_fn = J.aot(('sp_eigh', Lb), lambda A: j.numpy.linalg.eigh(A), [((Lb, Lb), np.float32)], dev)
    A = np.zeros((Lb, Lb), dtype=np.float32)
    A[:n, :n] = sub.astype(np.float32)
    ev, V = e_fn(j.device_put(A, dev))
    return np.asarray(ev, dtype=np.float64), np.asarray(V, dtype=np.float64)[:n, :]


def _pf_per_comp_basis(C_occ, S_span, thresh=0.15, max_k=_MAX_PF_MODES, dev=None):
    """Per-component non-oscillatory Perron-Frobenius domain basis U_pf (K_b, L) float32."""
    L = C_occ.shape[0]
    comps = _connected_components(C_occ > thresh)
    use_gpu = dev is not None and dev.platform != 'cpu'
    scored = []
    for c in comps:
        if len(c) < 2:
            continue
        sub = S_span[np.ix_(c, c)]
        if use_gpu and len(c) >= 192:
            ev, V = _eigh_gpu(sub, dev)
        else:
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
def _make_tile_scores(Lb, is_pc):
    j = J.jax()
    jnp, lax = j.numpy, j.lax
    tile = min(_TILE, Lb)
    Lp = -(-Lb // tile) * tile
    nt = Lp // tile
    HI = lax.Precision.HIGHEST

    def _tile_scores(Zm_p, dP_p, tile_mask, k1, is_dir):
        nongap = lambda X: X.reshape(256, tile, Q)[:, :, :20].reshape(256, tile * 20)

        def outer(ti, S):
            def inner(tj, S):
                def compute(_):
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
                    return jnp.sqrt((T ** 2).sum((1, 3)))

                blk = lax.cond(tile_mask[ti, tj], compute, lambda _: jnp.zeros((tile, tile), jnp.float32), None)
                return lax.dynamic_update_slice(S, blk, (ti * tile, tj * tile))

            return lax.fori_loop(ti, nt, inner, S)

        return lax.fori_loop(0, nt, outer, jnp.zeros((Lp, Lp), jnp.float32))

    return _tile_scores, tile, Lp, nt


def _real_tile_mask(L, tile, nt):
    m = np.zeros((nt, nt), dtype=np.bool_)
    for ti in range(nt):
        if ti * tile >= L:
            break
        for tj in range(ti, nt):
            if tj * tile >= L:
                break
            m[ti, tj] = True
    return m


def _inter_tile_mask(L, sls, tile, nt, active_pairs=None):
    """Upper-triangle tile mask True iff tile (ti, tj) overlaps at least one active off-diagonal inter-chain block."""
    cid = np.full(nt * tile, -1, dtype=np.int32)
    for k, sl in enumerate(sls):
        cid[sl] = k
    m = np.zeros((nt, nt), dtype=np.bool_)
    sets = [set(int(x) for x in cid[t * tile:(t + 1) * tile] if x >= 0) for t in range(nt)]
    for ti in range(nt):
        si = sets[ti]
        if not si:
            continue
        for tj in range(ti, nt):
            sj = sets[tj]
            if not sj:
                continue
            for a in si:
                for b in sj:
                    if a != b and (active_pairs is None or active_pairs[a, b]):
                        m[ti, tj] = True
                        break
                if m[ti, tj]:
                    break
    return m


def _gram_chunk_size(rows):
    if rows % 2048 == 0:
        return 2048
    if rows % 1024 == 0:
        return 1024
    return 256


def _span_gpu_programs(Lb, rows, is_pc):
    """Fused GPU programs for single-chain span_dca: single int8 upload, register span mask, large-chunk Gram, tiled norms + GPU APC."""
    j = J.jax()
    jnp, lax = j.numpy, j.lax
    Db = Lb * Q
    HI = lax.Precision.HIGHEST
    _tile_scores, tile, Lp, nt = _make_tile_scores(Lb, is_pc)
    cols = jnp.arange(Lb)[None, :]
    g_ch = _gram_chunk_size(rows)

    def _span_mask_chunk(cb):
        Ob = (cb < GAP)
        any_ng = Ob.any(axis=1)
        first = jnp.argmax(Ob, axis=1)
        last = Lb - 1 - jnp.argmax(Ob[:, ::-1], axis=1)
        mb = ((cols >= first[:, None]) & (cols <= last[:, None]) & any_ng[:, None]).astype(jnp.float32)
        return Ob, mb

    def _finalize_scores(S_raw, C_span, use_apc):
        S_u = jnp.triu(S_raw[:Lb, :Lb], 1)
        S_sym = S_u + S_u.T

        def do_apc(S_in):
            K = jnp.sqrt(jnp.maximum(C_span, jnp.float32(0.0)))
            den = jnp.maximum(C_span.sum(axis=1), jnp.float32(1e-6))
            m_i = (S_in * K).sum(axis=1) / den
            loc = jnp.matmul(C_span, m_i, precision=HI) / den
            denom = jnp.sqrt(jnp.maximum(jnp.outer(loc, loc), jnp.float32(1e-10)))
            out = S_in - K * (jnp.outer(m_i, m_i) / denom)
            return out.at[jnp.arange(Lb), jnp.arange(Lb)].set(jnp.float32(0.0))

        return lax.cond(use_apc, do_apc, lambda x: x, S_sym)

    def prep_all(codes, w_ov, quantile):
        chunks = (codes.reshape(-1, 256, Lb), w_ov.reshape(-1, 256))

        def wustep(Wu, cw):
            cb, wb = cw
            Of = (cb < GAP).astype(jnp.float32)
            sl_b = Of.sum(axis=1).astype(jnp.int32)
            oh_l = j.nn.one_hot(sl_b, Lb + 1, dtype=jnp.float32)
            return Wu + jnp.matmul((oh_l * wb[:, None]).T, Of, precision=HI), None

        W_u = lax.scan(wustep, jnp.zeros((Lb + 1, Lb), jnp.float32), chunks)[0]
        cw_u = jnp.cumsum(W_u, axis=0)
        W_i_ov = cw_u[-1]
        L_q = jnp.where(
            W_i_ov > 0.0,
            jnp.argmax(cw_u >= (quantile * W_i_ov)[None, :], axis=0).astype(jnp.float32),
            jnp.float32(1.0),
        )

        def ststep(carry, cw):
            Wij, Ws_ij, fr = carry
            cb, wb = cw
            Ob, mb = _span_mask_chunk(cb)
            Of = Ob.astype(jnp.float32)
            sl = Of.sum(axis=1)
            L_dom_m = jnp.matmul(Of, L_q, precision=HI) / jnp.maximum(sl, jnp.float32(1.0))
            q_m = jnp.where(sl > 0.0, jnp.minimum(jnp.float32(1.0), sl / jnp.maximum(L_dom_m, jnp.float32(1.0))), jnp.float32(0.0))
            wu = wb * q_m
            Wij = Wij + jnp.matmul((Of * wu[:, None]).T, Of, precision=HI)
            Ws_ij = Ws_ij + jnp.matmul((mb * wu[:, None]).T, mb, precision=HI)
            Xb = j.nn.one_hot(cb, Q, dtype=jnp.float32) * mb[:, :, None]
            fr = fr + jnp.matmul(wu, Xb.reshape(256, Db), precision=HI)
            return (Wij, Ws_ij, fr), wu

        z0 = (jnp.zeros((Lb, Lb), jnp.float32), jnp.zeros((Lb, Lb), jnp.float32), jnp.zeros(Db, jnp.float32))
        (Wij, Ws_ij, fr), wu_chunks = lax.scan(ststep, z0, chunks)
        w_use = wu_chunks.reshape(rows)

        W_i = jnp.diag(Wij)
        active = W_i > 0.0
        W_span = jnp.where(active, jnp.diag(Ws_ij), jnp.float32(0.0))
        act_f = active.astype(jnp.float32)

        def dstep(invD, cw):
            cb, wu = cw
            _, mb = _span_mask_chunk(cb)
            mk = mb * act_f[None, :]
            sl_m = mk.sum(axis=1)
            Dm = jnp.matmul(mk, W_span, precision=HI) / jnp.maximum(sl_m, jnp.float32(1.0))
            return invD + jnp.matmul(jnp.where(sl_m > 0.5, wu / jnp.maximum(Dm, jnp.float32(1e-12)), jnp.float32(0.0)), mk, precision=HI), None

        invD = lax.scan(dstep, jnp.zeros(Lb, jnp.float32), (codes.reshape(-1, 256, Lb), wu_chunks))[0]
        W_dom = jnp.where(W_span > 0.0, jnp.maximum(W_span, W_span / jnp.maximum(invD, jnp.float32(1e-12))), jnp.float32(0.0))
        return w_use, Wij, Ws_ij, fr.reshape(Lb, Q), W_dom

    def solve_direct(codes, w_use, act_f, f_b, sc_col, R_mean, lam_col, C_span, tile_mask, k1, use_apc):
        chunks = (codes.reshape(-1, g_ch, Lb), w_use.reshape(-1, g_ch))
        sc_a = sc_col * act_f

        def gstep(C_a, cw):
            cb, wu = cw
            _, mb = _span_mask_chunk(cb)
            Xb = j.nn.one_hot(cb, Q, dtype=jnp.float32)
            sw = jnp.sqrt(wu)[:, None] * sc_a[None, :] * mb
            Rb = (sw[:, :, None] * (Xb - f_b[None, :, :])).reshape(g_ch, Db)
            return C_a + jnp.matmul(Rb.T, Rb, precision=HI), None

        C_emp = lax.scan(gstep, jnp.zeros((Db, Db), jnp.float32), chunks)[0]
        lam_vec = jnp.repeat(lam_col, Q)
        C_reg = C_emp + jnp.matmul(R_mean.T, R_mean, precision=HI) + jnp.diag(lam_vec)
        Zm = j.scipy.linalg.solve_triangular(jnp.linalg.cholesky(C_reg), jnp.eye(Db, dtype=jnp.float32), lower=True)
        dP = jnp.sum(Zm * Zm, axis=0)
        Zm_p = jnp.pad(Zm, ((0, (-Db) % 256), (0, (Lp - Lb) * Q)))
        dP_p = jnp.pad(dP, (0, (Lp - Lb) * Q), constant_values=1.0)
        S_raw = _tile_scores(Zm_p, dP_p, tile_mask, k1, jnp.bool_(True))
        return _finalize_scores(S_raw, C_span, use_apc)

    def solve_woodbury(codes, w_use, act_f, f_b, sc_col, R_mean, lam_col, C_span, tile_mask, k1, use_apc):
        _, mb = _span_mask_chunk(codes)
        sw_m = jnp.sqrt(w_use)[:, None] * (sc_col * act_f)[None, :] * mb
        X = j.nn.one_hot(codes, Q, dtype=jnp.float32)
        R_emp = (sw_m[:, :, None] * (X - f_b[None, :, :])).reshape(rows, Db)
        R_all = jnp.concatenate([R_emp, R_mean], axis=0)
        r_tot = R_all.shape[0]
        lam_vec = jnp.repeat(lam_col, Q)
        RA = R_all / lam_vec[None, :]
        Gmat = jnp.matmul(RA, R_all.T, precision=HI) + jnp.eye(r_tot, dtype=jnp.float32)
        Y = j.scipy.linalg.solve_triangular(jnp.linalg.cholesky(Gmat), RA, lower=True)
        dP = (1.0 / lam_vec) - jnp.sum(Y * Y, axis=0)
        Y_p = jnp.pad(Y, ((0, (-r_tot) % 256), (0, (Lp - Lb) * Q)))
        dP_p = jnp.pad(dP, (0, (Lp - Lb) * Q), constant_values=1.0)
        S_raw = _tile_scores(Y_p, dP_p, tile_mask, k1, jnp.bool_(False))
        return _finalize_scores(S_raw, C_span, use_apc)

    return prep_all, solve_direct, solve_woodbury, tile, nt


def _span_core_jax(Z, w_ov, c, is_pc, coverage_quantile, dev, use_apc, force_route=None):
    j = J.jax()
    M, L = Z.shape
    Lb = J.lbucket(L)
    Db = Lb * Q
    rows = J.rbucket(M)
    f32, i32 = np.float32, np.int32
    put = lambda a: j.device_put(a, dev)

    # Single int8 H2D upload shared across prep and solve (zero Python chunk loops!)
    codes = np.full((rows, Lb), Q, np.int8)
    codes[:M, :L] = Z
    wv = np.zeros(rows, f32)
    wv[:M] = w_ov.astype(f32)
    codes_d, wv_d = put(codes), put(wv)

    prep_all, solve_direct, solve_woodbury, tile, nt = _span_gpu_programs(Lb, rows, is_pc)
    e_pr = J.aot(('sp_prep_v4', Lb, rows), prep_all,
                 [((rows, Lb), np.int8), ((rows,), f32), ((), f32)], dev)
    w_use_d, Wij_d, Ws_d, fr_d, W_dom_d = e_pr(codes_d, wv_d, put(f32(coverage_quantile)))

    W_ij = np.asarray(Wij_d, dtype=np.float64)[:L, :L]
    W_span_ij = np.asarray(Ws_d, dtype=np.float64)[:L, :L]
    fr_np = np.asarray(fr_d, dtype=np.float64)[:L, :]
    W_dom = np.asarray(W_dom_d, dtype=np.float64)[:L]

    W_i = np.diag(W_ij).copy()
    active = W_i > 0.0
    pos = W_i[W_i >= 1.0]
    W_med = float(np.median(pos)) if len(pos) else max(float(np.asarray(w_use_d, dtype=np.float64).sum()), 1.0)
    if int(active.sum()) < 2:
        return np.zeros((L, L), dtype=np.float64), W_med, W_i

    W_span = np.where(active, np.diag(W_span_ij), 0.0)
    W_span_eff = np.where(np.outer(active, active), W_span_ij, 0.0)
    f_L = np.where(active[:, None], fr_np / np.maximum(W_span[:, None], 1e-12), 0.0)
    C_occ = np.where(np.outer(active, active), W_ij / np.sqrt(np.maximum(np.outer(W_i, W_i), 1e-12)), 0.0)
    np.fill_diagonal(C_occ, 0.0)
    C_span = W_span_eff / np.sqrt(np.maximum(np.outer(W_span, W_span), 1e-12))
    np.fill_diagonal(C_span, 0.0)
    S_span = W_span_eff / np.sqrt(np.maximum(np.outer(W_dom, W_dom), 1e-12))
    U_pf = _pf_per_comp_basis(C_occ, S_span, thresh=0.15, max_k=_MAX_PF_MODES, dev=dev)

    lam_L = np.where(active, np.maximum(c / np.sqrt(np.maximum(W_i, 1.0)), 1e-4), 1.0)
    pi_L = (Q * lam_L) / (1.0 + Q * lam_L)
    sc_L = np.where(active & (W_span > 0.0), 1.0 / np.sqrt(np.maximum(W_dom, 1e-12)), 0.0)
    v_L = np.where(active[:, None], (f_L - (1.0 / Q)) * np.sqrt(pi_L)[:, None], 0.0)

    K_b = U_pf.shape[0]
    act_pad = np.zeros(Lb, f32); act_pad[:L] = active.astype(f32)
    f_pad = np.zeros((Lb, Q), f32); f_pad[:L] = f_L.astype(f32)
    sc_pad = np.zeros(Lb, f32); sc_pad[:L] = sc_L.astype(f32)
    lam_pad = np.ones(Lb, f32); lam_pad[:L] = lam_L.astype(f32)
    R_m_pad = np.zeros((_MAX_PF_MODES, Lb, Q), f32)
    R_m_pad[:K_b, :L, :] = U_pf[:, :, None] * v_L.astype(f32)[None, :, :]
    C_sp_pad = np.zeros((Lb, Lb), f32); C_sp_pad[:L, :L] = C_span.astype(f32)
    tmask = _real_tile_mask(L, tile, nt)

    specs = [
        ((rows, Lb), np.int8), ((rows,), f32), ((Lb,), f32), ((Lb, Q), f32), ((Lb,), f32),
        ((_MAX_PF_MODES, Db), f32), ((Lb,), f32), ((Lb, Lb), f32), ((nt, nt), np.bool_),
        ((), i32), ((), np.bool_),
    ]
    route = _span_route(M, L, K_b, force_route=force_route)
    if route == 'direct':
        e_sv = J.aot(('sp_dir_v4', Lb, rows, int(is_pc)), solve_direct, specs, dev)
        k1 = -(-(L * Q) // 256)
    else:
        e_sv = J.aot(('sp_wb_v4', Lb, rows, int(is_pc)), solve_woodbury, specs, dev)
        k1 = -(-(rows + K_b) // 256)

    S_d = e_sv(codes_d, w_use_d, put(act_pad), put(f_pad), put(sc_pad),
               put(R_m_pad.reshape(_MAX_PF_MODES, Db)), put(lam_pad), put(C_sp_pad),
               put(tmask), put(i32(k1)), put(np.bool_(use_apc)))
    S = np.asarray(S_d, dtype=np.float64)[:L, :L]
    np.fill_diagonal(S, 0.0)
    return S, W_med, W_i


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


# ---------------------------------------------------------------------------------------------------------------- Multichain Tier 2
def _span_mask_chains(Z, sls):
    mask = np.zeros(Z.shape, dtype=bool)
    for sl in sls:
        mask[:, sl] = _span_mask(Z[:, sl])
    return mask


def _local_cov_weights_chains(Z, w_ov, sls, quantile=0.75):
    M, K = Z.shape[0], len(sls)
    q_mk = np.zeros((M, K), dtype=np.float64)
    for k, sl in enumerate(sls):
        Zk = Z[:, sl]
        present = (Zk < GAP).any(axis=1)
        if present.any():
            q_mk[present, k] = _local_coverage_weights(Zk[present], w_ov[present], quantile=quantile)
    return q_mk


def _superset_overlap_weights(Z, sls, threshold=0.8, min_ov=15, dev=None, w_raw=None):
    """Superset-aware overlap_weights per chain-occupancy boolean pattern (supports arbitrary K)."""
    M, K = Z.shape[0], len(sls)
    pres = np.column_stack([(Z[:, sl] < GAP).any(axis=1) for sl in sls])
    uniq_pats, pat_inv = np.unique(pres, axis=0, return_inverse=True)
    if w_raw is not None:
        return np.asarray(w_raw, dtype=np.float64), uniq_pats, pat_inv
    w = np.zeros(M, dtype=np.float64)
    for pi, pat in enumerate(uniq_pats):
        if not pat.any():
            continue
        rows_p = np.flatnonzero(pat_inv == pi)
        rows_sup = np.flatnonzero(pres[:, pat].all(axis=1))
        cols = np.concatenate([np.arange(sls[k].start, sls[k].stop) for k in range(K) if pat[k]])
        cnt_sup = overlap_counts(np.ascontiguousarray(Z[rows_sup][:, cols]), threshold=threshold, min_ov=min_ov, dev=dev)
        pos_in_sup = np.searchsorted(rows_sup, rows_p)
        w[rows_p] = 1.0 / cnt_sup[pos_in_sup].astype(np.float64)
    return w, uniq_pats, pat_inv


def _mc_chunk_w(Z_b, mask_b, w_ov_b, q_mk_b, sls):
    n, L = Z_b.shape
    w_col = np.zeros((n, L), dtype=np.float64)
    w_occ = np.zeros((n, L), dtype=np.float64)
    O_b = (Z_b < GAP)
    for k, sl in enumerate(sls):
        wk = (w_ov_b * q_mk_b[:, k])[:, None]
        w_col[:, sl] = wk * mask_b[:, sl]
        w_occ[:, sl] = wk * O_b[:, sl]
    return w_col, np.sqrt(w_occ), np.sqrt(w_col)


def _mc_gpu_programs(Lb, rows, K_b, P_b, is_pc):
    """Single-upload GPU programs for Tier-2 multichain span_dca: vectorized K_b (zero chain loops), split prep/solve for fast compile, large-chunk Gram."""
    j = J.jax()
    jnp, lax = j.numpy, j.lax
    Db = Lb * Q
    HI = lax.Precision.HIGHEST
    _tile_scores, tile, Lp, nt = _make_tile_scores(Lb, is_pc)
    cols = jnp.arange(Lb)[None, None, :]
    g_ch = _gram_chunk_size(rows)

    def _chunk_mask_and_q(cb, ch_mat, ch_mat_f, L_q):
        Ob = (cb < GAP)                                         # (B, Lb)
        Ok = Ob[:, None, :] & ch_mat[None, :, :]                # (B, K_b, Lb)
        any_k = Ok.any(axis=2)                                  # (B, K_b)
        first_k = jnp.argmax(Ok, axis=2)                        # (B, K_b)
        last_k = Lb - 1 - jnp.argmax(Ok[:, :, ::-1], axis=2)    # (B, K_b)
        mk_k = (cols >= first_k[:, :, None]) & (cols <= last_k[:, :, None]) & any_k[:, :, None]
        mask_b = mk_k.any(axis=1)                               # (B, Lb)
        Ok_f = Ok.astype(jnp.float32)
        sl_k = Ok_f.sum(axis=2)                                 # (B, K_b)
        L_dom_k = jnp.matmul(Ok_f.reshape(-1, Lb), L_q, precision=HI).reshape(-1, K_b) / jnp.maximum(sl_k, jnp.float32(1.0))
        q_k = jnp.where(sl_k > 0.0, jnp.minimum(jnp.float32(1.0), sl_k / jnp.maximum(L_dom_k, jnp.float32(1.0))), jnp.float32(0.0))
        q_col = jnp.matmul(q_k, ch_mat_f, precision=HI)         # (B, Lb)
        return Ob, mask_b, mk_k, q_k, q_col

    def mc_prep(codes, w_ov, pat_id, chain_id, c_prior, quantile):
        chunks_cw = (codes.reshape(-1, 256, Lb), w_ov.reshape(-1, 256))
        chunks_cwp = (codes.reshape(-1, 256, Lb), w_ov.reshape(-1, 256), pat_id.reshape(-1, 256))
        ch_mat = (chain_id[None, :] == jnp.arange(K_b, dtype=jnp.int32)[:, None])
        ch_mat_f = ch_mat.astype(jnp.float32)

        def wustep(Wu, cw):
            cb, wb = cw
            Ok_f = ((cb < GAP)[:, None, :] & ch_mat[None, :, :]).astype(jnp.float32)
            sl_k = Ok_f.sum(axis=2).astype(jnp.int32)
            oh_w = (j.nn.one_hot(sl_k, Lb + 1, dtype=jnp.float32) * wb[:, None, None]).reshape(256 * K_b, Lb + 1)
            return Wu + jnp.matmul(oh_w.T, Ok_f.reshape(256 * K_b, Lb), precision=HI), None

        W_u = lax.scan(wustep, jnp.zeros((Lb + 1, Lb), jnp.float32), chunks_cw)[0]
        cw_u = jnp.cumsum(W_u, axis=0)
        W_i_ov = cw_u[-1]
        L_q = jnp.where(
            W_i_ov > 0.0,
            jnp.argmax(cw_u >= (quantile * W_i_ov)[None, :], axis=0).astype(jnp.float32),
            jnp.float32(1.0),
        )

        def ststep(carry, cwp):
            Wij, Ws_ij, frp = carry
            cb, wb, pb = cwp
            Ob, mask_b, _, _, q_col = _chunk_mask_and_q(cb, ch_mat, ch_mat_f, L_q)
            w_occ = (wb[:, None] * q_col) * Ob.astype(jnp.float32)
            w_col = (wb[:, None] * q_col) * mask_b.astype(jnp.float32)
            sw_o = jnp.sqrt(w_occ)
            sw_c = jnp.sqrt(w_col)
            Wij = Wij + jnp.matmul(sw_o.T, sw_o, precision=HI)
            Ws_ij = Ws_ij + jnp.matmul(sw_c.T, sw_c, precision=HI)
            Xb = j.nn.one_hot(cb, Q, dtype=jnp.float32)
            wx = w_col[:, :, None] * Xb
            if P_b == 1:
                frp = frp + wx.sum(axis=0, keepdims=True).reshape(1, Db)
            else:
                p_oh = j.nn.one_hot(pb, P_b, dtype=jnp.float32)
                frp = frp + jnp.matmul(p_oh.T, wx.reshape(256, Db), precision=HI)
            return (Wij, Ws_ij, frp), None

        z0 = (jnp.zeros((Lb, Lb), jnp.float32), jnp.zeros((Lb, Lb), jnp.float32), jnp.zeros((P_b, Db), jnp.float32))
        (Wij, Ws_ij, frp), _ = lax.scan(ststep, z0, chunks_cwp)

        # Derive Wsp from frp.sum(-1) and guard frp3 == denom so XLA's rcp hoisting cannot turn x/x into 0.99999994 on conserved columns
        frp3 = frp.reshape(P_b, Lb, Q)
        Wsp = frp3.sum(axis=-1)
        denom = jnp.maximum(Wsp[:, :, None], jnp.float32(1e-12))
        f_pats = jnp.where(
            Wsp[:, :, None] > jnp.float32(1e-12),
            jnp.where(frp3 == denom, jnp.float32(1.0), frp3 / denom),
            jnp.float32(0.0),
        )
        W_i = jnp.diag(Wij)
        active = W_i > 0.0
        W_span = jnp.where(active, jnp.diag(Ws_ij), jnp.float32(0.0))

        def dstep(invD, cw):
            cb, wb = cw
            _, _, mk_k, q_k, _ = _chunk_mask_and_q(cb, ch_mat, ch_mat_f, L_q)
            mk_a = (mk_k & active[None, None, :]).astype(jnp.float32).reshape(256 * K_b, Lb)
            sl_m = mk_a.sum(axis=1)
            Dm = jnp.matmul(mk_a, W_span, precision=HI) / jnp.maximum(sl_m, jnp.float32(1.0))
            wk = (wb[:, None] * q_k).reshape(256 * K_b)
            coef = jnp.where(sl_m > 0.5, wk / jnp.maximum(Dm, jnp.float32(1e-12)), jnp.float32(0.0))
            return invD + jnp.matmul(coef, mk_a, precision=HI), None

        invD = lax.scan(dstep, jnp.zeros(Lb, jnp.float32), chunks_cw)[0]
        W_dom = jnp.where(W_span > 0.0, jnp.maximum(W_span, W_span / jnp.maximum(invD, jnp.float32(1e-12))), jnp.float32(0.0))
        lam_L = jnp.where(active, jnp.maximum(c_prior / jnp.sqrt(jnp.maximum(W_i, jnp.float32(1.0))), jnp.float32(1e-4)), jnp.float32(1.0))
        sc_act = jnp.where(active & (W_span > 0.0), jnp.float32(1.0) / jnp.sqrt(jnp.maximum(W_dom, jnp.float32(1e-12))), jnp.float32(0.0))
        return L_q, Wij, Ws_ij, f_pats, lam_L, sc_act

    def mc_direct(codes, w_ov, pat_id, chain_id, L_q, f_pats, lam_L, sc_act, tile_mask, k1):
        ch_mat = (chain_id[None, :] == jnp.arange(K_b, dtype=jnp.int32)[:, None])
        ch_mat_f = ch_mat.astype(jnp.float32)
        chunks = (codes.reshape(-1, g_ch, Lb), w_ov.reshape(-1, g_ch), pat_id.reshape(-1, g_ch))

        def gstep(C_a, cwp):
            cb, wb, pb = cwp
            _, mask_b, _, _, q_col = _chunk_mask_and_q(cb, ch_mat, ch_mat_f, L_q)
            sw_b = jnp.sqrt((wb[:, None] * q_col) * mask_b.astype(jnp.float32)) * sc_act[None, :]
            Xb = j.nn.one_hot(cb, Q, dtype=jnp.float32)
            f_row = f_pats[0][None, :, :] if P_b == 1 else f_pats[pb]
            Rb = (sw_b[:, :, None] * (Xb - f_row)).reshape(g_ch, Db)
            return C_a + jnp.matmul(Rb.T, Rb, precision=HI), None

        C_emp = lax.scan(gstep, jnp.zeros((Db, Db), jnp.float32), chunks)[0]
        lam_vec = jnp.repeat(lam_L, Q)
        C_reg = C_emp + jnp.diag(lam_vec)
        Zm = j.scipy.linalg.solve_triangular(jnp.linalg.cholesky(C_reg), jnp.eye(Db, dtype=jnp.float32), lower=True)
        dP = jnp.sum(Zm * Zm, axis=0)
        Zm_p = jnp.pad(Zm, ((0, (-Db) % 256), (0, (Lp - Lb) * Q)))
        dP_p = jnp.pad(dP, (0, (Lp - Lb) * Q), constant_values=1.0)
        return _tile_scores(Zm_p, dP_p, tile_mask, k1, jnp.bool_(True))[:Lb, :Lb]

    def mc_woodbury(codes, w_ov, pat_id, chain_id, L_q, f_pats, lam_L, sc_act, tile_mask, k1):
        ch_mat = (chain_id[None, :] == jnp.arange(K_b, dtype=jnp.int32)[:, None])
        ch_mat_f = ch_mat.astype(jnp.float32)
        _, mask_b, _, _, q_col = _chunk_mask_and_q(codes, ch_mat, ch_mat_f, L_q)
        sw_m = jnp.sqrt((w_ov[:, None] * q_col) * mask_b.astype(jnp.float32)) * sc_act[None, :]
        X = j.nn.one_hot(codes, Q, dtype=jnp.float32)
        f_row = f_pats[0][None, :, :] if P_b == 1 else f_pats[pat_id]
        R = (sw_m[:, :, None] * (X - f_row)).reshape(rows, Db)
        lam_vec = jnp.repeat(lam_L, Q)
        RA = R / lam_vec[None, :]
        Gmat = jnp.matmul(RA, R.T, precision=HI) + jnp.eye(rows, dtype=jnp.float32)
        Y = j.scipy.linalg.solve_triangular(jnp.linalg.cholesky(Gmat), RA, lower=True)
        dP = (1.0 / lam_vec) - jnp.sum(Y * Y, axis=0)
        Y_p = jnp.pad(Y, ((0, (-rows) % 256), (0, (Lp - Lb) * Q)))
        dP_p = jnp.pad(dP, (0, (Lp - Lb) * Q), constant_values=1.0)
        return _tile_scores(Y_p, dP_p, tile_mask, k1, jnp.bool_(False))[:Lb, :Lb]

    return mc_prep, mc_direct, mc_woodbury, tile, nt


def _paired_prepare_cpu(Z_p, chains, sls, w_ov, uniq_pats, pat_inv, c, coverage_quantile):
    """CPU prep: per-chain span masks, coverage weights, W_ij, C_span, lam_L, sc_act, and per-pattern means f_pats."""
    M, L = Z_p.shape
    mask_np = _span_mask_chains(Z_p, sls)
    q_mk = _local_cov_weights_chains(Z_p, w_ov, sls, quantile=coverage_quantile)

    W_ij = np.zeros((L, L), dtype=np.float64)
    W_span_ij = np.zeros((L, L), dtype=np.float64)
    for s0 in range(0, M, _SPAN_CHUNK):
        s1 = min(M, s0 + _SPAN_CHUNK)
        _, sw_o, sw_c = _mc_chunk_w(Z_p[s0:s1], mask_np[s0:s1], w_ov[s0:s1], q_mk[s0:s1], sls)
        sw_o32 = sw_o.astype(np.float32)
        sw_c32 = sw_c.astype(np.float32)
        W_ij += (sw_o32.T @ sw_o32).astype(np.float64)
        W_span_ij += (sw_c32.T @ sw_c32).astype(np.float64)

    W_i = np.diag(W_ij).copy()
    active = W_i > 0.0
    W_span = np.where(active, np.diag(W_span_ij), 0.0)
    W_span_eff = np.where(np.outer(active, active), W_span_ij, 0.0)
    C_span = W_span_eff / np.sqrt(np.maximum(np.outer(W_span, W_span), 1e-12))
    np.fill_diagonal(C_span, 0.0)

    W_dom = np.zeros(L, dtype=np.float64)
    for k, sl in enumerate(sls):
        Wsk = W_span[sl]
        act_k = active[sl]
        invD = np.zeros(chains[k], dtype=np.float64)
        for s0 in range(0, M, _SPAN_CHUNK):
            s1 = min(M, s0 + _SPAN_CHUNK)
            mk = (mask_np[s0:s1, sl] & act_k[None, :]).astype(np.float64)
            wk = w_ov[s0:s1] * q_mk[s0:s1, k]
            sl_m = mk.sum(axis=1)
            Dm = (mk @ Wsk) / np.maximum(sl_m, 1.0)
            invD += np.where(sl_m > 0.5, wk / np.maximum(Dm, 1e-12), 0.0) @ mk
        W_dom[sl] = np.where(Wsk > 0.0, np.maximum(Wsk, Wsk / np.maximum(invD, 1e-12)), 0.0)

    lam_L = np.where(active, np.maximum(c / np.sqrt(np.maximum(W_i, 1.0)), 1e-4), 1.0)
    sc_L = np.where(active & (W_span > 0.0), 1.0 / np.sqrt(np.maximum(W_dom, 1e-12)), 0.0)
    sc_act = np.where(active, sc_L, 0.0)

    n_pats = len(uniq_pats)
    f_pats = np.zeros((n_pats, L, Q), dtype=np.float64)
    col_off = (np.arange(L, dtype=np.int64) * Q)[None, :]
    for pi, pat in enumerate(uniq_pats):
        if not pat.any():
            continue
        rp = np.flatnonzero(pat_inv == pi)
        frp = np.zeros(L * Q, dtype=np.float64)
        for s0 in range(0, len(rp), _SPAN_CHUNK):
            idx = rp[s0:min(len(rp), s0 + _SPAN_CHUNK)]
            Zb = Z_p[idx].astype(np.int64)
            wc, _, _ = _mc_chunk_w(Z_p[idx], mask_np[idx], w_ov[idx], q_mk[idx], sls)
            frp += np.bincount((col_off + Zb).ravel(), weights=wc.ravel(), minlength=L * Q)
        frp2 = frp.reshape(L, Q)
        Wsp = frp2.sum(axis=-1)
        f_pats[pi] = np.where(Wsp[:, None] > 1e-12, frp2 / np.maximum(Wsp[:, None], 1e-12), 0.0)

    return dict(
        mask_np=mask_np, q_mk=q_mk, W_ij=W_ij, W_i=W_i, active=active,
        C_span=C_span, lam_L=lam_L, sc_act=sc_act, f_pats=f_pats,
    )


def _paired_postprocess(S_raw, C_span, chains, sls, use_apc, active_pairs=None):
    """Apply Tukey `apc_rect` on off-diagonal inter-chain blocks (or mask C_span > 1e-6 when use_apc=False)."""
    S_out = np.zeros_like(S_raw, dtype=np.float64)
    K = len(chains)
    for a in range(K):
        sa = sls[a]
        for b in range(a + 1, K):
            if active_pairs is not None and not active_pairs[a, b]:
                continue
            sb = sls[b]
            blk = apc_rect(S_raw[sa, sb], C_span[sa, sb]) if use_apc else np.where(C_span[sa, sb] > 1e-6, S_raw[sa, sb], 0.0)
            S_out[sa, sb] = blk
            S_out[sb, sa] = blk.T
    return S_out


def _paired_core_cpu(Z_p, chains, sls, w_ov, uniq_pats, pat_inv, c, is_pc, coverage_quantile, use_apc,
                     force_route=None, active_pairs=None, prep=None):
    from scipy.linalg import blas, lapack

    M, L = Z_p.shape
    D = L * Q
    p = prep if prep is not None else _paired_prepare_cpu(
        Z_p, chains, sls, w_ov, uniq_pats, pat_inv, c, coverage_quantile,
    )
    if int(p['active'].sum()) < 2:
        return np.zeros((L, L), dtype=np.float64), p['W_ij']

    mask_np, q_mk = p['mask_np'], p['q_mk']
    sc_act = p['sc_act']
    f32_pats = p['f_pats'].astype(np.float32)
    lam_vec = np.repeat(p['lam_L'], Q).astype(np.float32)
    route = _span_route(M, L, 0, force_route=force_route)

    if route == 'woodbury':
        R = np.empty((M, D), dtype=np.float32)
        single_pat = (len(uniq_pats) == 1)
        for s0 in range(0, M, _SPAN_CHUNK):
            s1 = min(M, s0 + _SPAN_CHUNK)
            Zb = Z_p[s0:s1].astype(np.int64)
            _, _, sw_col = _mc_chunk_w(Z_p[s0:s1], mask_np[s0:s1], w_ov[s0:s1], q_mk[s0:s1], sls)
            sw = (sw_col * sc_act[None, :]).astype(np.float32)
            fp_b = f32_pats[0][None, :, :] if single_pat else f32_pats[pat_inv[s0:s1]]
            Rb = (-sw[:, :, None] * fp_b).reshape(s1 - s0, D)
            rr, cc = np.nonzero(sw > 0.0)
            Rb[rr, cc * Q + Zb[rr, cc]] += sw[rr, cc]
            R[s0:s1] = Rb
        RA = R / lam_vec[None, :]
        Gmat = blas.sgemm(1.0, RA, R, trans_b=1)
        del R
        Gmat[np.diag_indices_from(Gmat)] += 1.0
        Lc, info = lapack.spotrf(Gmat, lower=1, overwrite_a=1)
        if info:
            raise np.linalg.LinAlgError(f'span_dca multichain woodbury spotrf info={info}')
        Y = blas.strsm(1.0, Lc, RA, lower=1, overwrite_b=1)
        del RA
        dP = (1.0 / lam_vec) - np.sum(Y * Y, axis=0)
        S_raw = _tiled_woodbury_norms_span(Y, dP, L, is_pc)
    else:
        C = np.zeros((D, D), dtype=np.float32)
        for pi, pat in enumerate(uniq_pats):
            if not pat.any():
                continue
            rp = np.flatnonzero(pat_inv == pi)
            fp = f32_pats[pi]
            for s0 in range(0, len(rp), _SPAN_CHUNK):
                idx = rp[s0:min(len(rp), s0 + _SPAN_CHUNK)]
                Zb = Z_p[idx].astype(np.int64)
                _, _, sw_col = _mc_chunk_w(Z_p[idx], mask_np[idx], w_ov[idx], q_mk[idx], sls)
                sw = (sw_col * sc_act[None, :]).astype(np.float32)
                Rb = (-sw[:, :, None] * fp[None, :, :]).reshape(len(idx), D)
                rr, cc = np.nonzero(sw > 0.0)
                Rb[rr, cc * Q + Zb[rr, cc]] += sw[rr, cc]
                C = blas.ssyrk(1.0, Rb.T, trans=0, lower=0, beta=1.0, c=C, overwrite_c=1)
        C[np.diag_indices_from(C)] += lam_vec
        cf, info = lapack.spotrf(C, lower=0, overwrite_a=1)
        if info:
            raise np.linalg.LinAlgError(f'span_dca multichain direct spotrf info={info}')
        T, info = lapack.spotri(cf, lower=0, overwrite_c=1)
        if info:
            raise np.linalg.LinAlgError(f'span_dca multichain direct spotri info={info}')
        dP = np.diag(T).copy()
        S_raw = _direct_norms_cpu_span(T, dP, L, is_pc)

    return _paired_postprocess(S_raw, p['C_span'], chains, sls, use_apc, active_pairs=active_pairs), p['W_ij']


def _paired_core_jax(Z_p, chains, sls, w_ov, uniq_pats, pat_inv, c, is_pc, coverage_quantile, dev, use_apc,
                     force_route=None, active_pairs=None):
    j = J.jax()
    M, L = Z_p.shape
    K = len(chains)
    Lb = J.lbucket(L)
    rows = J.rbucket(M)
    K_b = max(2, 1 << (K - 1).bit_length())
    n_pats = len(uniq_pats)
    P_b = 1 if n_pats <= 1 else (1 << (n_pats - 1).bit_length())
    f32, i32 = np.float32, np.int32
    put = lambda a: j.device_put(a, dev)

    mc_prep, mc_direct, mc_woodbury, tile, nt = _mc_gpu_programs(Lb, rows, K_b, P_b, is_pc)
    codes = np.full((rows, Lb), Q, np.int8)
    codes[:M, :L] = Z_p
    wv = np.zeros(rows, f32)
    wv[:M] = w_ov.astype(f32)
    pid = np.zeros(rows, i32)
    pid[:M] = pat_inv.astype(i32)
    cid = np.full(Lb, K_b, i32)
    for k, sl in enumerate(sls):
        cid[sl] = k
    tmask = _inter_tile_mask(L, sls, tile, nt, active_pairs=active_pairs)

    codes_d, wv_d, pid_d, cid_d = put(codes), put(wv), put(pid), put(cid)
    prep_specs = [((rows, Lb), np.int8), ((rows,), f32), ((rows,), i32), ((Lb,), i32), ((), f32), ((), f32)]
    e_pr = J.aot(('mc_prep_v4', Lb, rows, K_b, P_b), mc_prep, prep_specs, dev)
    L_q_d, Wij_d, Ws_d, f_pats_d, lam_L_d, sc_act_d = e_pr(
        codes_d, wv_d, pid_d, cid_d, put(f32(c)), put(f32(coverage_quantile)),
    )

    solve_specs = [
        ((rows, Lb), np.int8), ((rows,), f32), ((rows,), i32), ((Lb,), i32),
        ((Lb,), f32), ((P_b, Lb, Q), f32), ((Lb,), f32), ((Lb,), f32),
        ((nt, nt), np.bool_), ((), i32),
    ]
    route = _span_route(M, L, 0, force_route=force_route)
    if route == 'direct':
        e_sv = J.aot(('mc_dir_v4', Lb, rows, K_b, P_b, int(is_pc)), mc_direct, solve_specs, dev)
        k1 = -(-(L * Q) // 256)
    else:
        e_sv = J.aot(('mc_wb_v4', Lb, rows, K_b, P_b, int(is_pc)), mc_woodbury, solve_specs, dev)
        k1 = -(-M // 256)

    S_d = e_sv(codes_d, wv_d, pid_d, cid_d, L_q_d, f_pats_d, lam_L_d, sc_act_d, put(tmask), put(i32(k1)))
    S_raw = np.asarray(S_d, dtype=np.float64)[:L, :L]
    S_raw = np.triu(S_raw, 1)
    S_raw = S_raw + S_raw.T
    W_ij = np.asarray(Wij_d, dtype=np.float64)[:L, :L]
    W_span_ij = np.asarray(Ws_d, dtype=np.float64)[:L, :L]
    active = np.diag(W_ij) > 0.0
    W_span = np.where(active, np.diag(W_span_ij), 0.0)
    W_span_eff = np.where(np.outer(active, active), W_span_ij, 0.0)
    C_span = W_span_eff / np.sqrt(np.maximum(np.outer(W_span, W_span), 1e-12))
    np.fill_diagonal(C_span, 0.0)
    return _paired_postprocess(S_raw, C_span, chains, sls, use_apc, active_pairs=active_pairs), W_ij


def _is_oom(exc):
    msg = str(exc)
    return 'RESOURCE_EXHAUSTED' in msg or 'out of memory' in msg.lower()


def _paired_core(Z_p, chains, w_raw, c, is_pc, threshold, min_ov, coverage_quantile, dev, use_apc,
                 force_route=None, active_pairs=None, raise_on_gpu_oom=False):
    M, L = Z_p.shape
    sls = _chain_slices(chains)
    w_ov, uniq_pats, pat_inv = _superset_overlap_weights(
        Z_p, sls, threshold=threshold, min_ov=min_ov, dev=dev, w_raw=w_raw,
    )
    res = None
    if dev.platform != 'cpu':
        try:
            res = _paired_core_jax(
                Z_p, chains, sls, w_ov, uniq_pats, pat_inv, c, is_pc, coverage_quantile, dev, use_apc,
                force_route=force_route, active_pairs=active_pairs,
            )
        except Exception as e:
            if not _is_oom(e):
                raise
            if raise_on_gpu_oom:
                raise
            print(f'jdca: the paired span_dca map (M={M}, L={L}) does not fit in GPU memory; computing it on the CPU',
                  file=sys.stderr, flush=True)
    if res is None:
        res = _paired_core_cpu(
            Z_p, chains, sls, w_ov, uniq_pats, pat_inv, c, is_pc, coverage_quantile, use_apc,
            force_route=force_route, active_pairs=active_pairs,
        )
    if not np.isfinite(res[0]).all():
        raise np.linalg.LinAlgError('non-finite multichain span_dca scores')
    return res


def _span_multichain(Z, chains, c, is_pc, threshold, min_ov, coverage_quantile, win_thresh, win_half,
                     comp_thresh, comp_min_L, dev, use_apc, w_raw=None, force_route=None):
    """2-Tier Anderson-MLE multichain span_dca: Tier-1 per-chain intra + Tier-2 co-presence component paired core."""
    Ltot = Z.shape[1]
    sls = _chain_slices(chains)
    K = len(chains)
    pres = np.column_stack([(Z[:, sl] < GAP).any(axis=1) for sl in sls])

    # Tier 1: Intra-chain blocks via exact single-chain _span_run on all rows covering chain k
    S_out = np.zeros((Ltot, Ltot), dtype=np.float64)
    W_intra = np.zeros(Ltot, dtype=np.float64)
    pair_meff = np.zeros((K, K), dtype=np.float64)
    for k, sl in enumerate(sls):
        rk = np.flatnonzero(pres[:, k])
        if len(rk) < 2:
            W_intra[sl] = float(len(rk))
            pair_meff[k, k] = float(len(rk))
            continue
        wk = None if w_raw is None else w_raw[rk]
        Sk, Wmk, Wk = _span_run(
            np.ascontiguousarray(Z[rk, sl]), c, is_pc, threshold, min_ov, coverage_quantile,
            win_thresh, win_half, comp_thresh, comp_min_L, dev, use_apc, w_raw=wk, force_route=force_route,
        )
        S_out[sl, sl] = Sk
        W_intra[sl] = Wk
        pair_meff[k, k] = float(Wmk)

    # Tier 2: Connected components of chain co-presence graph (edge iff >= 2 co-present rows)
    co_cnt = pres.astype(np.int32).T @ pres.astype(np.int32)
    comps = [comp.tolist() for comp in _connected_components(co_cnt >= 2) if len(comp) >= 2]

    def _solve_pair(ka, kb):
        idx_ab = np.flatnonzero(pres[:, ka] & pres[:, kb])
        if len(idx_ab) < 2:
            return
        La, Lb = chains[ka], chains[kb]
        cols_ab = np.concatenate([np.arange(sls[ka].start, sls[ka].stop), np.arange(sls[kb].start, sls[kb].stop)])
        Zab = np.ascontiguousarray(Z[idx_ab][:, cols_ab])
        wab = None if w_raw is None else w_raw[idx_ab]
        Sp, Wij_p = _paired_core(
            Zab, (La, Lb), wab, c, is_pc, threshold, min_ov, coverage_quantile, dev, use_apc,
            force_route=force_route,
        )
        blk = Sp[:La, La:]
        S_out[sls[ka], sls[kb]] = blk
        S_out[sls[kb], sls[ka]] = blk.T
        wab_m = Wij_p[:La, La:]
        pos_ab = wab_m[wab_m > 0.0]
        pm = float(np.median(pos_ab)) if len(pos_ab) else 0.0
        pair_meff[ka, kb] = pair_meff[kb, ka] = pm

    for comp in comps:
        if len(comp) == 2:
            _solve_pair(comp[0], comp[1])
            continue
        idx_p = np.flatnonzero(pres[:, comp].sum(axis=1) >= 2)
        if len(idx_p) < 2:
            continue
        c_chains = tuple(chains[k] for k in comp)
        L_comp = sum(c_chains)
        # Never 1D-window across chains; only fall back to pairwise 2-chain solves when a K >= 3 Direct solve exceeds win_thresh or OOMs
        use_pairwise = (L_comp > win_thresh and _span_route(len(idx_p), L_comp, 0, force_route=force_route) == 'direct')
        if not use_pairwise:
            c_cols = np.concatenate([np.arange(sls[k].start, sls[k].stop) for k in comp])
            Zp = np.ascontiguousarray(Z[idx_p][:, c_cols])
            wp = None if w_raw is None else w_raw[idx_p]
            ap_mask = co_cnt[np.ix_(comp, comp)] >= 2
            try:
                Sp, Wij_p = _paired_core(
                    Zp, c_chains, wp, c, is_pc, threshold, min_ov, coverage_quantile, dev, use_apc,
                    force_route=force_route, active_pairs=ap_mask, raise_on_gpu_oom=(dev.platform != 'cpu'),
                )
            except Exception as e:
                if not _is_oom(e):
                    raise
                print(f'jdca: the {len(comp)}-chain paired span_dca map (M={len(idx_p)}, L={L_comp}) does not fit in GPU memory; '
                      'falling back to pairwise 2-chain solves', file=sys.stderr, flush=True)
                use_pairwise = True
            else:
                c_sls = _chain_slices(c_chains)
                for a in range(len(comp)):
                    ka = comp[a]
                    for b in range(a + 1, len(comp)):
                        kb = comp[b]
                        if co_cnt[ka, kb] < 2:
                            continue
                        blk = Sp[c_sls[a], c_sls[b]]
                        S_out[sls[ka], sls[kb]] = blk
                        S_out[sls[kb], sls[ka]] = blk.T
                        wab_m = Wij_p[c_sls[a], c_sls[b]]
                        pos_ab = wab_m[wab_m > 0.0]
                        pm = float(np.median(pos_ab)) if len(pos_ab) else 0.0
                        pair_meff[ka, kb] = pair_meff[kb, ka] = pm
        if use_pairwise:
            for a in range(len(comp)):
                ka = comp[a]
                for b in range(a + 1, len(comp)):
                    kb = comp[b]
                    if co_cnt[ka, kb] >= 2:
                        _solve_pair(ka, kb)

    np.fill_diagonal(S_out, 0.0)
    pos = W_intra[W_intra >= 1.0]
    W_med = float(np.median(pos)) if len(pos) else 1.0
    return S_out, W_med, W_intra, pair_meff


def _resolve_chains(L, chains, chains_from_header, header_chains=None, source=None):
    """Resolve effective multichain lengths from explicit `chains` and optional ColabFold `header_chains`."""
    if chains is not None:
        resolved = _validate_chains(chains, L)
        if chains_from_header and header_chains is not None and len(header_chains) >= 2:
            where = f' in {source}' if source is not None else ''
            warnings.warn(
                f'explicit chains={resolved} overrides header chains={header_chains}{where} '
                '(pass chains_from_header=False to silence)',
                UserWarning, stacklevel=3,
            )
        return resolved
    if chains_from_header and header_chains is not None and len(header_chains) >= 2:
        if sum(header_chains) != L:
            where = f'{source}: ' if source is not None else ''
            raise ValueError(
                f'{where}header chains={header_chains} sum to {sum(header_chains)}, expected L={L} '
                '(pass chains_from_header=False to ignore)'
            )
        return header_chains
    return None


def span_dca(alignment, prior='auto', score='pc', threshold=0.8, min_ov=15, coverage_quantile=0.75,
             max_gap_fraction=None, win_thresh=1200, win_half=500, comp_thresh=0.005, comp_min_L=800,
             chains=None, chains_from_header=True, device='auto', use_apc=True, w_raw=None, force_route=None):
    """Span-masked 21-state Perron-Frobenius mixture-prior ridge DCA with CLT-scaled APC (`apc_sqrt`) and multichain support.

    alignment: FASTA/A3M path or (M, L) int8 code matrix (0..19 = AA, 20 = gap).
    prior: 'auto' / 'sqrt20' (default: sqrt(20)/sqrt(W_i), 20-AA DOF), 'ln21' (ln(21)/sqrt(W_i), 21-state entropy),
      or a positive float c for c / sqrt(W_i).
    score: 'pc' (partial correlations of 20x20 non-gap block, default) or 'fn' (zero-sum-gauged Frobenius norm).
    threshold, min_ov: overlap_weights parameters (gaps never match gaps).
    coverage_quantile: per-column sequence-length quantile (default 0.75) for local domain-coverage weighting q_m.
    win_thresh, win_half, comp_thresh, comp_min_L: long-protein connected-component split and overlapping window settings
      (applied intra-chain; paired multichain components are never 1D-windowed across chain boundaries).
    chains: None (default) or sequence of positive integers (L_1, ..., L_K) summing to L for 2-Tier multichain span_dca
      (exact single-chain intra blocks + zero-mean-mode paired inter blocks with Tukey L1 median-polish `apc_rect`).
    chains_from_header: if True (default) and `alignment` is a file starting with a ColabFold `#L1,L2,...[\\tC1,C2,...]`
      header (`len >= 2`), automatically use those chain lengths when `chains=None`; warns if explicit `chains` overrides
      a multichain header (pass `chains_from_header=False` to ignore the header or silence the warning).
    device: 'auto', 'server', 'gpu', or 'cpu'.
    Returns SpanDCA(scores (L, L) float64, meff float [median W_i], theta float [1 - threshold], col_meff (L,) float64 [W_i])
      — a 4-tuple compatible with IndepDCA, plus `.pair_meff` ((K, K) float64 effective depth matrix when chains are used, else None).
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
    if not isinstance(chains_from_header, bool):
        raise ValueError(f'chains_from_header={chains_from_header!r}: expected a bool')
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

    header_chains = read_chains(alignment) if is_path(alignment) else None
    mgf = 1.0 if max_gap_fraction is None else float(max_gap_fraction)
    Z = as_codes(alignment, mgf)
    resolved_chains = _resolve_chains(
        Z.shape[1], chains, chains_from_header, header_chains=header_chains,
        source=alignment if is_path(alignment) else None,
    )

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
                 chains=resolved_chains, chains_from_header=False, use_apc=use_apc, w_raw=w_raw, force_route=force_route),
            required=device == 'server',
        )
        if out is not None:
            return SpanDCA(*out)
        device = 'auto'

    dev = J.device(device)
    theta = round(1.0 - float(threshold), 12)
    if resolved_chains is None or len(resolved_chains) == 1:
        S, W_med, W_i = _span_run(
            Z, c, score == 'pc', float(threshold), float(min_ov), float(coverage_quantile),
            int(win_thresh), int(win_half), float(comp_thresh), int(comp_min_L),
            dev, bool(use_apc), w_raw=w_raw, force_route=force_route,
        )
        pm = None if resolved_chains is None else np.array([[W_med]], dtype=np.float64)
        return SpanDCA(S, W_med, theta, W_i, pm)

    S, W_med, W_i, pair_meff = _span_multichain(
        Z, resolved_chains, c, score == 'pc', float(threshold), float(min_ov), float(coverage_quantile),
        int(win_thresh), int(win_half), float(comp_thresh), int(comp_min_L),
        dev, bool(use_apc), w_raw=w_raw, force_route=force_route,
    )
    return SpanDCA(S, W_med, theta, W_i, pair_meff)
