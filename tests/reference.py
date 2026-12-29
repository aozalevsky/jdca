"""A direct float64 NumPy transcription of GaussDCA.jl (gDCA with score=:frob) -- the correctness reference for the tests.

It forms the pseudocounted frequencies and the covariance exactly as DCAUtils.jl does (no factorisation, no float32), so it is slow
(O(M^2 L) reweighting, a dense (20 L)^3 inverse) and only meant for small alignments."""
import numpy as np


def theta_auto(Z):
    M, L = Z.shape
    ids = sum(int((Z[a + 1:] == Z[a]).sum()) for a in range(M - 1))
    return 0.5 if ids == 0 else min(0.5, 0.38 * 0.32 / (ids / L / (0.5 * M * (M - 1))))


def weights(Z, theta):
    M, L = Z.shape
    thresh = np.floor(theta * L)
    if thresh <= 0:
        return np.ones(M)
    return 1.0 / np.array([((Z != Z[a]).sum(1) < thresh).sum() for a in range(M)], float)


def gaussdca_reference(Z, pseudocount=0.8, theta='auto', eps=0.0, apc_offdiagonal=True, q='max'):
    """GaussDCA.jl's gDCA (score=:frob). q = 'max' is GaussDCA.jl's `q = maximum(Z)` (here the largest 0-based code + 1); the last
    state is the reference state. theta = 'identity0.8' gives the adaptive mode's neighbours (identity >= 0.8 L)."""
    Z = np.asarray(Z, np.int64)
    M, L = Z.shape
    q = int(Z.max()) + 1 if q == 'max' else int(q)
    if theta == 'auto':
        theta = theta_auto(Z)
    if theta == 'identity0.8':                         # adaptive mode: neighbours share >= 0.8 L columns
        W = 1.0 / np.array([((Z == Z[a]).sum(1) >= 0.8 * L - 1e-9).sum() for a in range(M)], float)
        theta = 0.2
    else:
        W = weights(Z, theta)
    return _apc(fn_norms(Z, W, pseudocount, q, eps), apc_offdiagonal), W.sum(), theta


def fn_norms(Z, W, pc, q, eps=0.0):
    """The Frobenius norms of the zero-sum-gauged (q-1) x (q-1) blocks of C^-1, before APC, for raw weights W."""
    Z = np.asarray(Z, np.int64)
    M, L = Z.shape
    s = q - 1
    meff = W.sum()
    X = np.zeros((M, L * s))
    m, l = np.nonzero(Z < s)
    X[m, l * s + Z[m, l]] = 1.0
    Pi = W @ X / meff
    Pij_true = X.T @ (W[:, None] * X) / meff
    # DCAUtils.add_pseudocount: off-diagonal blocks (1 - pc) Pij + pc/q^2, diagonal blocks (1 - pc) Pij + (pc/q) I, Pi (1 - pc) Pi + pc/q
    Pij = (1 - pc) * Pij_true + pc / q / q
    for i in range(L):
        xr = slice(i * s, (i + 1) * s)
        Pij[xr, xr] = (1 - pc) * Pij_true[xr, xr] + np.eye(s) * (pc / q)
    Pi = (1 - pc) * Pi + pc / q
    C = Pij - np.outer(Pi, Pi) + eps * np.eye(L * s)
    J = np.linalg.inv(C)
    FN = np.zeros((L, L))
    for i in range(L - 1):
        for j in range(i + 1, L):
            B = J[i * s:(i + 1) * s, j * s:(j + 1) * s]
            B = B - B.mean(0, keepdims=True) - B.mean(1, keepdims=True) + B.mean()
            FN[i, j] = FN[j, i] = np.sqrt((B ** 2).sum())
    return FN


def windowed_reference(Z, w0, pseudocount=0.8, adaptive=False):
    """The windowed map: whole-alignment weights and q, tiles of 2 w0 + 1 columns every w0 columns, each tile's own inverse and APC;
    a pair (|i - j| <= w0) is read from the containing tile whose start is nearest to (i + j) // 2 - w0 (ties: the later tile).
    adaptive=True: the adaptive mode (identity >= 0.8 L neighbours, q = 21, the pseudocount for the tile's width, a 1e-4 diagonal,
    APC over all entries)."""
    Z = np.asarray(Z, np.int64)
    M, L = Z.shape
    nw = 2 * w0 + 1
    if adaptive:
        q, eps, offdiagonal = 21, 1e-4, False
        W = 1.0 / np.array([((Z == Z[a]).sum(1) >= 0.8 * L - 1e-9).sum() for a in range(M)], float)
        r = M / (nw * 20.0)
        pseudocount = 0.5 if r > 1.0 else max(0.5, 0.95 - 0.45 * r)
    else:
        q, eps, offdiagonal = int(Z.max()) + 1, 0.0, True
        W = weights(Z, theta_auto(Z))
    starts = list(range(0, L - nw + 1, w0))
    if starts[-1] != L - nw:
        starts.append(L - nw)
    tiles = [_apc(fn_norms(Z[:, s:s + nw], W, pseudocount, q, eps), offdiagonal) for s in starts]
    S = np.full((L, L), np.nan)
    np.fill_diagonal(S, 0.0)
    for i in range(L):
        for j in range(i + 1, min(L, i + w0 + 1)):
            want = (i + j) // 2 - w0
            k = min((k for k, s in enumerate(starts) if s <= i and s + nw > j), key=lambda k: (abs(starts[k] - want), -starts[k]))
            S[i, j] = S[j, i] = tiles[k][i - starts[k], j - starts[k]]
    return S


def _apc(FN, offdiagonal=True):
    L = FN.shape[0]
    if offdiagonal:
        Si = FN.sum(0)
        S = FN - np.outer(Si, Si) / (FN.sum() * (1 - 1 / L))
    else:
        m = FN.mean(1)
        S = FN - np.outer(m, m) / (FN.mean() + 1e-10)
    np.fill_diagonal(S, 0.0)
    return S


def ridge_reference(Z, c=4.07, column_ridge=True, score='pc', identity=0.8):
    """float64 transcription of the ridge DCA: weights 1 / #{identity > identity * L}, 21-state one-hot, N = sum(w) - sqrt(mean(w)),
    C = sum(w (x - mu)(x - mu)^T) / N + diag(lambda), P = C^-1, Frobenius norms of the 20 x 20 non-gap blocks (of the partial
    correlations for score='pc'), APC."""
    Z = np.asarray(Z, np.int64)
    M, L = Z.shape
    ns = 21
    w = 1.0 / np.array([((Z == Z[a]).sum(1) > identity * L).sum() for a in range(M)], float)
    X = np.zeros((M, L * ns))
    X[np.arange(M)[:, None], np.arange(L)[None, :] * ns + Z] = 1.0
    N = w.sum() - np.sqrt(w.mean())
    mu = (w[:, None] * X).sum(0) / N
    Xc = (X - mu) * np.sqrt(w)[:, None]
    C = Xc.T @ Xc / N
    if column_ridge:
        n = np.maximum((w[:, None] * (Z < 20)).sum(0), 1.0)
        lam = np.repeat(c / np.sqrt(n), ns)
    else:
        lam = np.full(L * ns, c / np.sqrt(w.sum()))
    P = np.linalg.inv(C + np.diag(lam))
    if score == 'pc':
        d = np.sqrt(np.diag(P))
        P = P / np.outer(d, d)
    FN = np.zeros((L, L))
    for i in range(L - 1):
        for j in range(i + 1, L):
            FN[i, j] = FN[j, i] = np.sqrt((P[i * ns:i * ns + 20, j * ns:j * ns + 20] ** 2).sum())
    return _apc(FN), w.sum()


def humphreys_reference(Z):
    """float64 transcription of the TensorFlow 1 graph of Humphreys et al. (Zhang, Humphreys, Pei et al., bioRxiv 2024.10.01.615885,
    supplementary Methods M5.3), step by step: 21-state one-hot, identities over all 21 states, weights 1 / #{identity > 0.8 L},
    tf_cov with weights, + I * 4.5 / sqrt(sum(w)), inverse, Frobenius norm of the [:-1, :-1] block, zero diagonal. Returns the raw
    scores (their output, before APC) and sum(w)."""
    Z = np.asarray(Z, np.int64)
    nr, nc = Z.shape
    ns = 21
    msa = np.eye(ns)[Z]                                                     # tf.one_hot(x, 21)
    pw = np.tensordot(msa, msa, [[1, 2], [1, 2]])
    weights = 1.0 / (pw > nc * 0.8).sum(-1)
    feat = msa.reshape(nr, nc * ns)
    num_points = weights.sum() - np.sqrt(weights.mean())                 # tf_cov(x, w)
    x_mean = (feat * weights[:, None]).sum(0, keepdims=True) / num_points
    x = (feat - x_mean) * np.sqrt(weights[:, None])
    c = x.T @ x / num_points + np.eye(nc * ns) * 4.5 / np.sqrt(weights.sum())
    w = np.linalg.inv(c).reshape(nc, ns, nc, ns)
    wi = np.sqrt((w[:, :-1, :, :-1] ** 2).sum((1, 3))) * (1 - np.eye(nc))
    return wi, weights.sum()


def humphreys_apc(s):
    """Their APC (supplementary Methods M5.3, one protein): dca_ij = s_ij - (sum_m s_im)(sum_n s_nj) / (sum_m sum_n s_mn), zero diagonal."""
    out = s - np.outer(s.sum(1), s.sum(0)) / s.sum()
    np.fill_diagonal(out, 0.0)
    return out


def overlap_weights_reference(Z, threshold=0.8, min_ov=15):
    """Direct float64 reference for overlap-aware sequence reweighting (gaps never match gaps)."""
    Z = np.asarray(Z, np.int64)
    M, L = Z.shape
    if M <= 1:
        return np.ones(M, dtype=np.float64), float(M)
    O = (Z < 20).astype(np.float64)
    lr = O.sum(axis=1)
    oh = np.zeros((M, L * 20), dtype=np.float64)
    mi, li = np.nonzero(Z < 20)
    oh[mi, li * 20 + Z[mi, li]] = 1.0
    ov = O @ O.T
    mt = oh @ oh.T
    req = np.maximum(float(min_ov), 0.5 * np.minimum(lr[:, None], lr[None, :]))
    ok = (ov >= req) & (mt >= float(threshold) * np.maximum(ov, 1.0) - 1e-5)
    w = 1.0 / np.maximum(ok.sum(axis=1), 1.0)
    return w, float(w.sum())


def indep_gaussdca_reference(Z, pseudocount='adaptive', threshold=0.8, min_ov=15, eps=1e-4, kappa=5.0, use_apc=True):
    """Direct float64 dense-inverse reference for continuous gap-masked independence-prior GaussDCA."""
    Z = np.asarray(Z, np.int64)
    M, L = Z.shape
    q, s = 21, 20
    if M < 2 or L < 2:
        return np.zeros((L, L)), float(M), np.full(L, float(M))
    w_raw, meff_tot = overlap_weights_reference(Z, threshold=threshold, min_ov=min_ov)
    O = (Z < 20).astype(np.float64)
    W_i = (w_raw[:, None] * O).sum(axis=0)
    W_med = float(np.median(W_i[W_i >= 1.0])) if (W_i >= 1.0).any() else max(meff_tot, 1.0)
    if pseudocount == 'adaptive':
        r = M / float(L * s)
        pc = 0.5 if r > 1.0 else max(0.5, 0.95 - 0.45 * r)
    else:
        pc = float(pseudocount)

    fr = np.zeros((L, s), dtype=np.float64)
    mi, li = np.nonzero(Z < 20)
    np.add.at(fr, (li, Z[mi, li]), w_raw[mi])
    W_safe = np.maximum(W_i, 1e-12)
    f = fr / W_safe[:, None]
    alpha = W_i / (W_i + kappa)
    scale_col = np.sqrt((1.0 - pc) * alpha / W_safe)
    sw_row = np.sqrt(w_raw)

    R = np.zeros((M, L, s), dtype=np.float64)
    coef = sw_row[mi] * scale_col[li]
    R[mi, li, :] = -coef[:, None] * f[li, :]
    R[mi, li, Z[mi, li]] += coef
    R2 = R.reshape(M, L * s)
    C = R2.T @ R2

    a = pc / q + eps
    b = pc / (q * q)
    A0 = a * np.eye(s) - b
    df = f - 1.0 / q
    for i in range(L):
        sl = slice(i * s, (i + 1) * s)
        C[sl, sl] += A0 + (pc * (1.0 - pc) * alpha[i]) * np.outer(df[i], df[i])

    J = np.linalg.inv(C)
    S = np.zeros((L, L), dtype=np.float64)
    for i in range(L - 1):
        for j in range(i + 1, L):
            B = J[i * s:(i + 1) * s, j * s:(j + 1) * s]
            B = B - B.mean(0, keepdims=True) - B.mean(1, keepdims=True) + B.mean()
            S[i, j] = S[j, i] = np.sqrt((B ** 2).sum())

    W_ij = (O * w_raw[:, None]).T @ O
    C_occ = W_ij / np.sqrt(np.maximum(np.outer(W_i, W_i), 1e-12))
    np.fill_diagonal(C_occ, 0.0)
    if use_apc:
        num_i = (S * C_occ).sum(axis=1)
        den_i = np.maximum(C_occ.sum(axis=1), 1e-6)
        m_i = num_i / den_i
        loc_mean = (C_occ @ m_i) / den_i
        denom_ij = np.sqrt(np.maximum(np.outer(loc_mean, loc_mean), 1e-10))
        S = C_occ * (S - np.outer(m_i, m_i) / np.maximum(denom_ij, 1e-10))
        np.fill_diagonal(S, 0.0)
    return S, W_med, W_i


def span_dca_reference(Z, prior='auto', score='pc', threshold=0.8, min_ov=15, coverage_quantile=0.75, use_apc=True):
    """Direct float64 dense-inverse reference for span-masked 21-state Perron-Frobenius ridge DCA (`span_dca`)."""
    Z = np.asarray(Z, np.int64)
    M, L = Z.shape
    q = 21
    if M < 2 or L < 2:
        return np.zeros((L, L)), float(M), np.full(L, float(M))
    if prior in ('auto', 'sqrt20'):
        c = float(np.sqrt(20.0))
    elif prior == 'ln21':
        c = float(np.log(21.0))
    else:
        c = float(prior)

    w_ov, _ = overlap_weights_reference(Z, threshold=threshold, min_ov=min_ov)
    O = (Z < 20)
    sl = O.sum(axis=1).astype(np.float64)
    ulens = np.unique(sl.astype(np.int32))
    W_u = np.zeros((len(ulens), L), dtype=np.float64)
    for idx, lv in enumerate(ulens):
        sel = (sl.astype(np.int32) == lv)
        W_u[idx] = w_ov[sel] @ O[sel].astype(np.float64)
    cw = np.cumsum(W_u, axis=0)
    W_i_ov = cw[-1]
    L_q = np.where(W_i_ov > 0.0, ulens[np.argmax(cw >= (coverage_quantile * W_i_ov)[None, :], axis=0)].astype(np.float64), 1.0)
    L_dom_m = (O.astype(np.float64) @ L_q) / np.maximum(sl, 1.0)
    q_m = np.where(sl > 0.0, np.minimum(1.0, sl / np.maximum(L_dom_m, 1.0)), 0.0)
    w_use = w_ov * q_m

    any_ng = O.any(axis=1)
    first = np.argmax(O, axis=1)
    last = L - 1 - np.argmax(O[:, ::-1], axis=1)
    cols = np.arange(L)[None, :]
    mask = (cols >= first[:, None]) & (cols <= last[:, None]) & any_ng[:, None]

    Of = O.astype(np.float64)
    W_ij = (Of * w_use[:, None]).T @ Of
    W_i = np.diag(W_ij).copy()
    active = W_i > 0.0
    pos = W_i[W_i >= 1.0]
    W_med = float(np.median(pos)) if len(pos) else max(float(w_use.sum()), 1.0)
    if int(active.sum()) < 2:
        return np.zeros((L, L)), W_med, W_i

    m_eff = (mask & active[None, :]).astype(np.float64)
    W_span_ij = (m_eff * w_use[:, None]).T @ m_eff
    W_span = np.diag(W_span_ij).copy()

    X = np.eye(q, dtype=np.float64)[Z]
    fr = np.einsum('m,ml,mla->la', w_use, m_eff, X)
    f_L = np.where(active[:, None], fr / np.maximum(W_span[:, None], 1e-12), 0.0)

    C_occ = np.where(np.outer(active, active), W_ij / np.sqrt(np.maximum(np.outer(W_i, W_i), 1e-12)), 0.0)
    np.fill_diagonal(C_occ, 0.0)
    C_span = W_span_ij / np.sqrt(np.maximum(np.outer(W_span, W_span), 1e-12))
    np.fill_diagonal(C_span, 0.0)

    sl_s = m_eff.sum(axis=1)
    Dm = (m_eff @ W_span) / np.maximum(sl_s, 1.0)
    invD = np.where(sl_s > 0.5, w_use / np.maximum(Dm, 1e-12), 0.0) @ m_eff
    W_dom = np.where(W_span > 0.0, np.maximum(W_span, W_span / np.maximum(invD, 1e-12)), 0.0)
    S_span = W_span_ij / np.sqrt(np.maximum(np.outer(W_dom, W_dom), 1e-12))

    # Connected components of C_occ > 0.15
    adj = C_occ > 0.15
    seen = np.zeros(L, dtype=bool)
    comps = []
    for i in range(L):
        if seen[i]:
            continue
        stk = [i]
        seen[i] = True
        comp = []
        while stk:
            u = stk.pop()
            comp.append(u)
            for nb in np.flatnonzero(adj[u]):
                if not seen[nb]:
                    seen[nb] = True
                    stk.append(int(nb))
        comps.append(np.array(sorted(comp), dtype=np.int64))

    scored = []
    for cc in comps:
        if len(cc) < 2:
            continue
        ev, V = np.linalg.eigh(S_span[np.ix_(cc, cc)])
        rho = np.abs(V.sum(axis=0)) / np.maximum(np.abs(V).sum(axis=0), 1e-12)
        sel = np.flatnonzero((ev > 1.0) & (rho > 0.5))
        if len(sel) == 0:
            sel = np.array([len(ev) - 1])
        for idx in sel:
            e = float(ev[idx])
            if e <= 0.0:
                continue
            r = np.zeros(L, dtype=np.float64)
            vec = V[:, idx]
            if vec.sum() < 0.0:
                vec = -vec
            r[cc] = vec * np.sqrt(e)
            scored.append((e, r))
    if not scored:
        U_pf = np.zeros((1, L), dtype=np.float64)
    else:
        scored.sort(key=lambda item: -item[0])
        U_pf = np.stack([r for _, r in scored[:16]], axis=0)

    lam_L = np.where(active, np.maximum(c / np.sqrt(np.maximum(W_i, 1.0)), 1e-4), 1.0)
    pi_L = (q * lam_L) / (1.0 + q * lam_L)
    sc_L = np.where(active & (W_span > 0.0), 1.0 / np.sqrt(np.maximum(W_dom, 1e-12)), 0.0)
    v_L = np.where(active[:, None], (f_L - (1.0 / q)) * np.sqrt(pi_L)[:, None], 0.0)

    R_emp = ((np.sqrt(w_use)[:, None] * m_eff * sc_L[None, :])[:, :, None] * (X - f_L[None, :, :])).reshape(M, L * q)
    R_mean = (U_pf[:, :, None] * v_L[None, :, :]).reshape(len(U_pf), L * q)
    C = R_emp.T @ R_emp + R_mean.T @ R_mean + np.diag(np.repeat(lam_L, q))
    P = np.linalg.inv(C)
    d = np.sqrt(np.maximum(np.diag(P), 1e-12))

    S = np.zeros((L, L), dtype=np.float64)
    for i in range(L - 1):
        for j in range(i + 1, L):
            B = P[i * q:i * q + 20, j * q:j * q + 20]
            if score == 'pc':
                B = B / np.outer(d[i * q:i * q + 20], d[j * q:j * q + 20])
            else:
                B = B - B.mean(0, keepdims=True) - B.mean(1, keepdims=True) + B.mean()
            S[i, j] = S[j, i] = np.sqrt((B ** 2).sum())

    if use_apc:
        K = np.sqrt(np.maximum(C_span, 0.0))
        den = np.maximum(C_span.sum(axis=1), 1e-6)
        m_i = (S * K).sum(axis=1) / den
        loc = (C_span @ m_i) / den
        denom = np.sqrt(np.maximum(np.outer(loc, loc), 1e-10))
        S = S - K * (np.outer(m_i, m_i) / denom)
        np.fill_diagonal(S, 0.0)
    return S, W_med, W_i


def _apc_rect_reference(S_ab, C_ab, n_iter=3):
    S = np.asarray(S_ab, dtype=np.float64)
    C = np.maximum(np.asarray(C_ab, dtype=np.float64), 0.0)
    if C.sum() < 1e-8:
        return np.zeros_like(S)
    K = np.sqrt(C)
    ok = (C > 1e-6) & (S > 1e-12) & np.isfinite(S)
    if int(ok.sum()) < 4:
        return np.where(ok, S, 0.0)
    fit = (C > 0.01) & ok
    r_emp = ok.any(axis=1) & (~fit.any(axis=1))
    c_emp = ok.any(axis=0) & (~fit.any(axis=0))
    if r_emp.any():
        fit[r_emp] = ok[r_emp]
    if c_emp.any():
        fit[:, c_emp] = ok[:, c_emp]
    row_ok = fit.any(axis=1)
    col_ok = fit.any(axis=0)
    with np.errstate(divide='ignore', invalid='ignore'):
        L = np.where(fit, np.log(np.maximum(S / np.maximum(K, 1e-6), 1e-12)), np.nan)
    a = np.zeros(S.shape[0], dtype=np.float64)
    b = np.zeros(S.shape[1], dtype=np.float64)
    R = L.copy()
    for _ in range(n_iter):
        if row_ok.any():
            dr = np.zeros(S.shape[0], dtype=np.float64)
            dr[row_ok] = np.nanmedian(R[row_ok], axis=1)
            a += dr
            R = R - dr[:, None]
        if col_ok.any():
            dc = np.zeros(S.shape[1], dtype=np.float64)
            dc[col_ok] = np.nanmedian(R[:, col_ok], axis=0)
            b += dc
            R = R - dc[None, :]
    valid_rc = row_ok[:, None] & col_ok[None, :]
    bg = np.where(valid_rc, K * np.exp(np.clip(a[:, None] + b[None, :], -30.0, 30.0)), 0.0)
    return np.where(valid_rc & (C > 1e-6), S - bg, 0.0)


def span_dca_multichain_reference(Z, chains, prior='auto', score='pc', threshold=0.8, min_ov=15,
                                  coverage_quantile=0.75, use_apc=True):
    """Direct float64 dense-inverse reference for 2-Tier multichain `span_dca(Z, chains=...)`."""
    Z = np.asarray(Z, np.int64)
    chains = tuple(int(x) for x in chains)
    M, Ltot = Z.shape
    q = 21
    if len(chains) == 1:
        S, W_med, W_i = span_dca_reference(Z, prior=prior, score=score, threshold=threshold, min_ov=min_ov,
                                           coverage_quantile=coverage_quantile, use_apc=use_apc)
        return S, W_med, W_i, np.array([[W_med]], dtype=np.float64)
    if prior in ('auto', 'sqrt20'):
        c = float(np.sqrt(20.0))
    elif prior == 'ln21':
        c = float(np.log(21.0))
    else:
        c = float(prior)

    sls, off = [], 0
    for Lc in chains:
        sls.append(slice(off, off + Lc))
        off += Lc
    K = len(chains)
    pres = np.column_stack([(Z[:, sl] < 20).any(axis=1) for sl in sls])

    S_out = np.zeros((Ltot, Ltot), dtype=np.float64)
    W_intra = np.zeros(Ltot, dtype=np.float64)
    pair_meff = np.zeros((K, K), dtype=np.float64)
    for k, sl in enumerate(sls):
        rk = np.flatnonzero(pres[:, k])
        if len(rk) < 2:
            W_intra[sl] = float(len(rk))
            pair_meff[k, k] = float(len(rk))
            continue
        Sk, Wmk, Wk = span_dca_reference(Z[rk, sl], prior=prior, score=score, threshold=threshold, min_ov=min_ov,
                                         coverage_quantile=coverage_quantile, use_apc=use_apc)
        S_out[sl, sl] = Sk
        W_intra[sl] = Wk
        pair_meff[k, k] = float(Wmk)

    co_cnt = pres.astype(np.int32).T @ pres.astype(np.int32)
    seen = [False] * K
    comps = []
    for k in range(K):
        if seen[k]:
            continue
        stk, comp = [k], []
        seen[k] = True
        while stk:
            u = stk.pop()
            comp.append(u)
            for v in range(K):
                if not seen[v] and co_cnt[u, v] >= 2:
                    seen[v] = True
                    stk.append(v)
        if len(comp) >= 2:
            comps.append(sorted(comp))

    for comp in comps:
        idx_p = np.flatnonzero(pres[:, comp].sum(axis=1) >= 2)
        if len(idx_p) < 2:
            continue
        c_chains = [chains[k] for k in comp]
        c_cols = np.concatenate([np.arange(sls[k].start, sls[k].stop) for k in comp])
        Zp = Z[idx_p][:, c_cols]
        Mp, Lp = Zp.shape
        c_sls, coff = [], 0
        for Lc in c_chains:
            c_sls.append(slice(coff, coff + Lc))
            coff += Lc

        pres_p = np.column_stack([(Zp[:, sl] < 20).any(axis=1) for sl in c_sls])
        uniq_pats, pat_inv = np.unique(pres_p, axis=0, return_inverse=True)
        w_ov = np.zeros(Mp, dtype=np.float64)
        for pi, pat in enumerate(uniq_pats):
            if not pat.any():
                continue
            rp = np.flatnonzero(pat_inv == pi)
            rsup = np.flatnonzero(pres_p[:, pat].all(axis=1))
            cols = np.concatenate([np.arange(c_sls[k].start, c_sls[k].stop) for k in range(len(c_chains)) if pat[k]])
            w_sup, _ = overlap_weights_reference(Zp[rsup][:, cols], threshold=threshold, min_ov=min_ov)
            w_ov[rp] = w_sup[np.searchsorted(rsup, rp)]

        mask_np = np.zeros((Mp, Lp), dtype=bool)
        q_mk = np.zeros((Mp, len(c_chains)), dtype=np.float64)
        for k, sl in enumerate(c_sls):
            Zk = Zp[:, sl]
            Ok = (Zk < 20)
            any_ng = Ok.any(axis=1)
            if any_ng.any():
                Lk = c_chains[k]
                first = np.argmax(Ok, axis=1)
                last = Lk - 1 - np.argmax(Ok[:, ::-1], axis=1)
                cc = np.arange(Lk)[None, :]
                mask_np[:, sl] = (cc >= first[:, None]) & (cc <= last[:, None]) & any_ng[:, None]
                O_pres = Ok[any_ng]
                sl_k = O_pres.sum(axis=1).astype(np.float64)
                ul = np.unique(sl_k.astype(np.int32))
                Wu = np.zeros((len(ul), Lk), dtype=np.float64)
                for ii, lv in enumerate(ul):
                    sel = (sl_k.astype(np.int32) == lv)
                    Wu[ii] = w_ov[any_ng][sel] @ O_pres[sel].astype(np.float64)
                cw = np.cumsum(Wu, axis=0)
                Wi_k = cw[-1]
                Lq = np.where(Wi_k > 0.0, ul[np.argmax(cw >= (coverage_quantile * Wi_k)[None, :], axis=0)].astype(np.float64), 1.0)
                Ldom = (O_pres.astype(np.float64) @ Lq) / np.maximum(sl_k, 1.0)
                q_mk[any_ng, k] = np.where(sl_k > 0.0, np.minimum(1.0, sl_k / np.maximum(Ldom, 1.0)), 0.0)

        w_col = np.zeros((Mp, Lp), dtype=np.float64)
        w_occ = np.zeros((Mp, Lp), dtype=np.float64)
        Op = (Zp < 20)
        for k, sl in enumerate(c_sls):
            wk = (w_ov * q_mk[:, k])[:, None]
            w_col[:, sl] = wk * mask_np[:, sl]
            w_occ[:, sl] = wk * Op[:, sl]
        sw_col = np.sqrt(w_col)
        sw_occ = np.sqrt(w_occ)
        W_ij = sw_occ.T @ sw_occ
        W_span_ij = sw_col.T @ sw_col
        W_i = np.diag(W_ij).copy()
        active = W_i > 0.0
        if int(active.sum()) < 2:
            continue
        W_span = np.where(active, np.diag(W_span_ij), 0.0)
        W_span_eff = np.where(np.outer(active, active), W_span_ij, 0.0)
        C_span = W_span_eff / np.sqrt(np.maximum(np.outer(W_span, W_span), 1e-12))
        np.fill_diagonal(C_span, 0.0)

        W_dom = np.zeros(Lp, dtype=np.float64)
        for k, sl in enumerate(c_sls):
            mk = (mask_np[:, sl] & active[None, sl]).astype(np.float64)
            wk = w_ov * q_mk[:, k]
            Wsk = W_span[sl]
            sl_m = mk.sum(axis=1)
            Dm = (mk @ Wsk) / np.maximum(sl_m, 1.0)
            invD = np.where(sl_m > 0.5, wk / np.maximum(Dm, 1e-12), 0.0) @ mk
            W_dom[sl] = np.where(Wsk > 0.0, np.maximum(Wsk, Wsk / np.maximum(invD, 1e-12)), 0.0)

        lam_L = np.where(active, np.maximum(c / np.sqrt(np.maximum(W_i, 1.0)), 1e-4), 1.0)
        sc_act = np.where(active & (W_span > 0.0), 1.0 / np.sqrt(np.maximum(W_dom, 1e-12)), 0.0)

        D = Lp * q
        C_emp = np.zeros((D, D), dtype=np.float64)
        X_all = np.eye(q, dtype=np.float64)[Zp]
        for pi, pat in enumerate(uniq_pats):
            if not pat.any():
                continue
            rp = np.flatnonzero(pat_inv == pi)
            wp_col = w_col[rp]
            Wsp = wp_col.sum(axis=0)
            frp = np.einsum('ml,mla->la', wp_col, X_all[rp])
            fp = np.where(Wsp[:, None] > 1e-12, frp / np.maximum(Wsp[:, None], 1e-12), 0.0)
            sw = np.sqrt(wp_col) * sc_act[None, :]
            R = (sw[:, :, None] * (X_all[rp] - fp[None, :, :])).reshape(len(rp), D)
            C_emp += R.T @ R

        P = np.linalg.inv(C_emp + np.diag(np.repeat(lam_L, q)))
        d = np.sqrt(np.maximum(np.diag(P), 1e-12))
        Sp = np.zeros((Lp, Lp), dtype=np.float64)
        for i in range(Lp - 1):
            for j in range(i + 1, Lp):
                B = P[i * q:i * q + 20, j * q:j * q + 20]
                if score == 'pc':
                    B = B / np.outer(d[i * q:i * q + 20], d[j * q:j * q + 20])
                else:
                    B = B - B.mean(0, keepdims=True) - B.mean(1, keepdims=True) + B.mean()
                Sp[i, j] = Sp[j, i] = np.sqrt((B ** 2).sum())

        for a in range(len(comp)):
            ka = comp[a]
            for b in range(a + 1, len(comp)):
                kb = comp[b]
                if co_cnt[ka, kb] < 2:
                    continue
                sa, sb = c_sls[a], c_sls[b]
                blk = _apc_rect_reference(Sp[sa, sb], C_span[sa, sb]) if use_apc else np.where(C_span[sa, sb] > 1e-6, Sp[sa, sb], 0.0)
                S_out[sls[ka], sls[kb]] = blk
                S_out[sls[kb], sls[ka]] = blk.T
                wab = W_ij[sa, sb]
                pos_ab = wab[wab > 0.0]
                pm = float(np.median(pos_ab)) if len(pos_ab) else 0.0
                pair_meff[ka, kb] = pair_meff[kb, ka] = pm

    np.fill_diagonal(S_out, 0.0)
    pos = W_intra[W_intra >= 1.0]
    W_med = float(np.median(pos)) if len(pos) else 1.0
    return S_out, W_med, W_intra, pair_meff
