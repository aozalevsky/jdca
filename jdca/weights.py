"""Sequence reweighting, exact: identity counts between all pairs of sequences.

S[a, b] = the number of columns where sequences a and b carry the same state (a gap matching a gap counts). S is an integer and is
computed exactly, over the upper triangle of row-block pairs only, with one of two encodings:
  GPU: int8 one-hots, S = their dot product with int32 accumulation (tensor cores);
  CPU: sequences packed in 5-bit fields, six per uint32, compared with XOR; the per-field mismatch flags of up to 31 words are added
       in place and collapsed once (DCAUtils.jl's trick, no popcount) -- about twice as fast as the int8 products on a CPU.
Rows are visited sorted by their gap count: sequences a, b differ in at least |g_a - g_b| columns, so a block pair whose gap counts are
too far apart to reach the identity threshold is skipped without changing any count.
"""
import numpy as np

from . import _jax as J
from .alignment import GAP, Q

_BLOCK = {'gpu': 2048, 'cpu': 1024}         # rows per block
_BLOCK_BYTES = 256 << 20                    # max bytes of one block's int8 one-hot (GPU)
_CACHE_BYTES = 2 << 30                      # one-hots of all blocks are kept on the device while they fit (GPU)
_FIELD, _PER = 5, 6                         # bits per residue, residues per uint32 (CPU)
_FLAGS = sum(1 << (_FIELD * k) for k in range(_PER))


def _onehot(B, Lk):
    j = J.jax()

    def f(codes):
        return j.nn.one_hot(codes, Q, dtype=j.numpy.int8).reshape(B, Lk * Q)      # code Q (padding) -> all zeros
    return f


def _matches(encoding):
    """(a, b blocks, L) -> (B, B) int32 S."""
    j = J.jax()
    jnp = j.numpy
    if encoding == 'onehot':
        return lambda a, b, L: j.lax.dot_general(a, b, (((1,), (1,)), ((), ())), preferred_element_type=jnp.int32)

    def bits(a, b, L):
        y = a[:, None, :] ^ b[None, :, :]
        t = (y | (y >> 1) | (y >> 2) | (y >> 3) | (y >> 4)) & jnp.uint32(_FLAGS)     # bit 0 of each field = "fields differ"
        W = t.shape[-1]
        t = jnp.pad(t, ((0, 0), (0, 0), (0, (-W) % 31))).reshape(t.shape[0], t.shape[1], -1, 31).sum(-1, dtype=jnp.uint32)
        d = sum((t >> (_FIELD * k)) & jnp.uint32(31) for k in range(_PER)).astype(jnp.int32).sum(-1)
        return L - d                                                                   # padding columns are 0 in both: equal
    return bits


def _pair(mode, matches):
    j = J.jax()
    jnp = j.numpy

    def hits(a, b, va, vb, thr, L):          # per row: #partners with S >= thr (both directions of the block pair)
        h = (matches(a, b, L) >= thr) & va[:, None] & vb[None, :]
        return h.sum(axis=1, dtype=jnp.int32), h.sum(axis=0, dtype=jnp.int32)

    def sums(a, b, va, vb, thr, L):          # per row: sum of S over the block pair (thr unused)
        s = jnp.where(va[:, None] & vb[None, :], matches(a, b, L), 0)
        return s.sum(axis=1), s.sum(axis=0)
    return hits if mode == 'hits' else sums


def _block_pairs(Z, dev, mode, min_matches=0):
    """Accumulate the per-row results of `_pair(mode)` over the upper triangle of row-block pairs. Returns int64 per original row
    (for 'sums' the totals over ALL partners b, each block pair counted from both sides)."""
    j = J.jax()
    Z = np.asarray(Z)
    M, L = Z.shape
    cpu = dev.platform == 'cpu'
    Lk = J.lbucket(L)
    B = int(max(64, min(_BLOCK['cpu' if cpu else 'gpu'], _BLOCK_BYTES // (Lk * Q))))
    nblk = -(-M // B)
    gaps = (Z == GAP).sum(axis=1)
    order = np.argsort(gaps, kind='stable')
    gs = gaps[order]
    lo = [int(gs[i * B]) for i in range(nblk)]
    hi = [int(gs[min((i + 1) * B, M) - 1]) for i in range(nblk)]
    valid = np.zeros(nblk * B, bool)
    valid[:M] = True
    i32 = np.int32
    if cpu:
        W = -(-Lk // _PER)
        P = np.zeros((nblk * B, W * _PER), np.uint32)
        P[:M, :L] = Z[order]
        P[M:] = 31                                                 # padding rows: a field value no residue has
        P = (P.reshape(-1, W, _PER) << (_FIELD * np.arange(_PER, dtype=np.uint32))).sum(-1, dtype=np.uint32)
        spec = ((B, W), np.uint32)
        block = lambda i: j.device_put(P[i * B:(i + 1) * B], dev)
    else:
        codes = np.full((nblk * B, Lk), Q, i32)
        codes[:M, :L] = Z[order]
        e_oh = J.aot(('oh', B, Lk), _onehot(B, Lk), [((B, Lk), i32)], dev)
        spec = ((B, Lk * Q), np.int8)
        block = lambda i: e_oh(j.device_put(codes[i * B:(i + 1) * B], dev))
    enc = 'bits' if cpu else 'onehot'
    e_pr = J.aot((mode, enc, B, Lk), _pair(mode, _matches(enc)), [spec, spec, ((B,), np.bool_), ((B,), np.bool_), ((), i32), ((), i32)],
                 dev)
    thr, Ld = j.device_put(i32(min_matches), dev), j.device_put(i32(L), dev)
    keep = cpu or nblk * B * Lk * Q <= _CACHE_BYTES
    cache = {}

    def blk(i):
        if i in cache:
            return cache[i]
        x = (block(i), j.device_put(valid[i * B:(i + 1) * B], dev))
        if keep:
            cache[i] = x
        return x
    acc = [None] * nblk
    for i in range(nblk):
        a, va = blk(i)
        for k in range(i, nblk):
            if mode == 'hits' and min_matches > L - (lo[k] - hi[i]):
                break                                # gap counts only drift further apart for larger k
            b, vb = (a, va) if k == i else blk(k)
            r, c = e_pr(a, b, va, vb, thr, Ld)
            if mode == 'sums':                       # identity sums can exceed int32 over many block pairs: add them on the host
                r, c = np.asarray(r, np.int64), np.asarray(c, np.int64)
            acc[i] = r if acc[i] is None else acc[i] + r
            if k != i:
                acc[k] = c if acc[k] is None else acc[k] + c
    n = np.concatenate([np.asarray(x, np.int64) if x is not None else np.zeros(B, np.int64) for x in acc])
    out = np.empty(M, np.int64)
    out[order] = n[:M]
    return out


def identity_counts(Z, min_matches, dev=None):
    """For each sequence a: the number of sequences b (a included) with at least `min_matches` identical columns."""
    if min_matches <= 0:                                  # every pair qualifies (and padding rows must not)
        return np.full(len(Z), len(Z), np.int64)
    return _block_pairs(Z, dev or J.device(), 'hits', int(min_matches))


def mean_identity(Z, dev=None):
    """The mean fraction of identical columns over all pairs of distinct sequences (GaussDCA's θ = 'auto' statistic)."""
    M, L = np.shape(Z)
    if M < 2:
        return 1.0
    total = int(_block_pairs(Z, dev or J.device(), 'sums').sum())        # sum over ordered pairs incl. a == b
    return (total - M * L) / 2 / (0.5 * M * (M - 1)) / L


def sequence_weights(Z, theta='auto', dev=None):
    """GaussDCA.jl's reweighting. θ = 'auto' is min(0.5, 0.38 * 0.32 / mean identity); a sequence's weight is 1 / #{sequences
    (itself included) at Hamming distance < floor(θ L)}. Returns (weights, Meff = their sum, θ)."""
    Z = np.asarray(Z)
    M, L = Z.shape
    dev = dev or J.device()
    if theta == 'auto':
        mi = mean_identity(Z, dev)
        theta = 0.5 if mi == 0 else min(0.5, 0.38 * 0.32 / mi)        # GaussDCA.jl: min(0.5, 0.1216 / 0) = 0.5
    theta = float(theta)
    thresh = np.floor(theta * L)
    if thresh <= 0:
        w = np.ones(M)
    else:
        w = 1.0 / identity_counts(Z, L - int(thresh) + 1, dev)            # distance < thresh  <=>  matches >= L - thresh + 1
    return w, float(w.sum()), theta


# ---------------------------------------------------------------------------------------------------------- Overlap-aware weights
def _ov_encode(B, Lk):
    """GPU block encoder for overlap-aware weights: 20-state AA one-hot (gap & padding = all zeros) + binary occupancy mask."""
    j = J.jax()
    jnp = j.numpy
    s = Q - 1

    def f(codes):
        oh = j.nn.one_hot(codes, s, dtype=jnp.int8).reshape(B, Lk * s)
        occ = (codes < s).astype(jnp.int8)
        return oh, occ
    return f


def _ov_pair():
    """GPU upper-triangle block pair for overlap-aware neighbour counts: exact int8 tensor-core dot products + int32 predicates."""
    j = J.jax()
    jnp = j.numpy

    def hits(oha, oa, ohb, ob, la, lb, va, vb, min_ov_i, lut):
        mt = j.lax.dot_general(oha, ohb, (((1,), (1,)), ((), ())), preferred_element_type=jnp.int32)
        ov = j.lax.dot_general(oa, ob, (((1,), (1,)), ((), ())), preferred_element_type=jnp.int32)
        min_l = jnp.minimum(la[:, None], lb[None, :])
        ok = (ov >= min_ov_i) & (2 * ov >= min_l) & (mt >= lut[ov]) & va[:, None] & vb[None, :]
        return ok.sum(axis=1, dtype=jnp.int32), ok.sum(axis=0, dtype=jnp.int32)
    return hits


def _overlap_order(O, len_row):
    """Sort sequences by the midpoint of their non-gap span so disjoint domains cluster into separate row blocks."""
    L = O.shape[1]
    first = np.argmax(O, axis=1)
    last = L - 1 - np.argmax(O[:, ::-1], axis=1)
    mid = np.where(len_row > 0, first + last, -1)
    return np.argsort(mid, kind='stable')


def _overlap_counts_cpu(Z, threshold, min_ov):
    """Exact CPU overlap-aware neighbour counts via upper-triangle float32 BLAS with exact support-disjointness pruning."""
    M, L = Z.shape
    s = Q - 1
    O = Z < GAP
    len_row = O.sum(axis=1, dtype=np.int32)
    order = _overlap_order(O, len_row)
    Z_ord = np.ascontiguousarray(Z[order])
    O_ord = O[order]
    lr_ord = len_row[order]

    min_ov_i = int(np.ceil(float(min_ov)))
    ov_vals = np.arange(L + 1, dtype=np.float64)
    min_mt_lut = np.ceil(float(threshold) * np.maximum(ov_vals, 1.0) - 1e-5).astype(np.int32)

    B = int(max(64, min(512, (64 << 20) // max(L * s * 4, 1))))
    nblk = -(-M // B)
    supp = [O_ord[i * B:min((i + 1) * B, M)].any(axis=0) for i in range(nblk)]
    keep = M * L <= 4_000_000
    cache = {}

    def blk(i):
        if i in cache:
            return cache[i]
        s0, s1 = i * B, min((i + 1) * B, M)
        Zb = Z_ord[s0:s1]
        mb = s1 - s0
        oh = np.zeros((mb, L * s), dtype=np.float32)
        mi, li = np.nonzero(Zb < GAP)
        oh[mi, li * s + Zb[mi, li].astype(np.intp)] = 1.0
        ob = O_ord[s0:s1].astype(np.float32)
        x = (oh, ob, lr_ord[s0:s1])
        if keep:
            cache[i] = x
        return x

    counts = np.zeros(M, dtype=np.int64)
    for i in range(nblk):
        s0, s1 = i * B, min((i + 1) * B, M)
        oha, oa, la = blk(i)
        for k in range(i, nblk):
            if min_ov_i > 0 and int((supp[i] & supp[k]).sum()) < min_ov_i:
                continue
            t0, t1 = k * B, min((k + 1) * B, M)
            ohb, ob, lb = (oha, oa, la) if k == i else blk(k)
            ov = np.rint(oa @ ob.T).astype(np.int32)
            mt = np.rint(oha @ ohb.T).astype(np.int32)
            ok = (ov >= min_ov_i) & (2 * ov >= np.minimum(la[:, None], lb[None, :])) & (mt >= min_mt_lut[ov])
            counts[s0:s1] += ok.sum(axis=1)
            if k != i:
                counts[t0:t1] += ok.sum(axis=0)

    out = np.empty(M, dtype=np.int64)
    out[order] = np.maximum(counts, 1)
    return out


def _overlap_counts_gpu(Z, threshold, min_ov, dev):
    """Exact GPU overlap-aware neighbour counts via int8 tensor-core dot products with exact support-disjointness pruning."""
    j = J.jax()
    M, L = Z.shape
    s = Q - 1
    Lk = J.lbucket(L)
    B_max = int(max(64, min(_BLOCK['gpu'], _BLOCK_BYTES // (Lk * Q))))
    B = 256
    while B < M and B < B_max:
        B *= 2
    B = min(B, B_max)
    nblk = -(-M // B)

    O = Z < GAP
    len_row = O.sum(axis=1, dtype=np.int32)
    order = _overlap_order(O, len_row)
    O_ord = O[order]
    supp = [O_ord[i * B:min((i + 1) * B, M)].any(axis=0) for i in range(nblk)]

    i32 = np.int32
    codes = np.full((nblk * B, Lk), Q, np.int8)
    codes[:M, :L] = Z[order]
    lr = np.zeros(nblk * B, i32)
    lr[:M] = len_row[order]
    valid = np.zeros(nblk * B, bool)
    valid[:M] = True

    min_ov_i = int(np.ceil(float(min_ov)))
    lut = np.full(Lk + 1, L + 1, i32)
    ov_vals = np.arange(L + 1, dtype=np.float64)
    lut[:L + 1] = np.ceil(float(threshold) * np.maximum(ov_vals, 1.0) - 1e-5).astype(i32)

    e_enc = J.aot(('ov_enc_i8', B, Lk), _ov_encode(B, Lk), [((B, Lk), np.int8)], dev)
    spec_oh, spec_o = ((B, Lk * s), np.int8), ((B, Lk), np.int8)
    e_pr = J.aot(('ov_hits', B, Lk), _ov_pair(),
                 [spec_oh, spec_o, spec_oh, spec_o, ((B,), i32), ((B,), i32), ((B,), np.bool_), ((B,), np.bool_),
                  ((), i32), ((Lk + 1,), i32)], dev)

    put = lambda x: j.device_put(x, dev)
    min_ov_d, lut_d = put(i32(min_ov_i)), put(lut)
    keep = nblk * B * Lk * Q <= _CACHE_BYTES
    cache = {}

    def blk(i):
        if i in cache:
            return cache[i]
        s0, s1 = i * B, (i + 1) * B
        oh, occ = e_enc(put(codes[s0:s1]))
        x = (oh, occ, put(lr[s0:s1]), put(valid[s0:s1]))
        if keep:
            cache[i] = x
        return x

    acc = [None] * nblk
    for i in range(nblk):
        oha, oa, la, va = blk(i)
        for k in range(i, nblk):
            if min_ov_i > 0 and int((supp[i] & supp[k]).sum()) < min_ov_i:
                continue
            ohb, ob, lb, vb = (oha, oa, la, va) if k == i else blk(k)
            r, c = e_pr(oha, oa, ohb, ob, la, lb, va, vb, min_ov_d, lut_d)
            acc[i] = r if acc[i] is None else acc[i] + r
            if k != i:
                acc[k] = c if acc[k] is None else acc[k] + c

    n = np.concatenate([np.asarray(x, np.int64) if x is not None else np.zeros(B, np.int64) for x in acc])
    out = np.empty(M, np.int64)
    out[order] = np.maximum(n[:M], 1)
    return out


def overlap_counts(Z, threshold=0.8, min_ov=15, dev=None):
    """Overlap-aware neighbour counts (gaps never match gaps).

    Two sequences a, b are neighbours iff their shared non-gap overlap satisfies
        ov >= max(min_ov, 0.5 * min(len_a, len_b))  and  matches >= threshold * max(ov, 1) - 1e-5.
    Returns int64[M] counts clamped below at 1 (so rows shorter than min_ov receive weight 1).
    """
    Z = np.asarray(Z)
    if not 0.0 <= float(threshold) <= 1.0:
        raise ValueError(f'threshold={threshold!r}: expected a fraction in [0, 1]')
    if float(min_ov) < 0.0:
        raise ValueError(f'min_ov={min_ov!r}: expected >= 0')
    M = Z.shape[0]
    if M <= 1:
        return np.ones(M, dtype=np.int64)
    dev = dev or J.device()
    if dev.platform == 'cpu':
        return _overlap_counts_cpu(Z, threshold, min_ov)
    return _overlap_counts_gpu(Z, threshold, min_ov, dev)


def overlap_weights(Z, threshold=0.8, min_ov=15, dev=None):
    """Overlap-aware sequence weights (gaps never match gaps). Returns (weights float64[M], sum(weights))."""
    c = overlap_counts(Z, threshold=threshold, min_ov=min_ov, dev=dev)
    w = 1.0 / c.astype(np.float64)
    return w, float(w.sum())
