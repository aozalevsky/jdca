"""jdca against float64 transcriptions of the estimators (tests/reference.py) on small synthetic alignments, on the CPU and (when JAX
sees one) the GPU; plus the identity counts, the reader, the command line and the server."""
import gzip
import os
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
import pytest

import jdca
from jdca import _jax as J
from reference import (gaussdca_reference, humphreys_apc, humphreys_reference, indep_gaussdca_reference,
                       overlap_weights_reference, ridge_reference, span_dca_multichain_reference,
                       span_dca_reference, windowed_reference)

DEVICES = ['cpu'] + (['gpu'] if J.device('auto').platform == 'gpu' else [])
TOL = 2e-5                        # measured float32 error: ~1e-7 to ~1e-6 relative


def synthetic(M, L, seed=0, gap=0.1, states=20):
    """Sequences drawn around a few ancestors, with planted co-varying column pairs and gaps (gap=0: none)."""
    rng = np.random.default_rng(seed)
    anc = rng.integers(0, states, size=(4, L))
    Z = anc[rng.integers(0, 4, M)].copy()
    mut = rng.random((M, L)) < 0.35
    Z[mut] = rng.integers(0, states, mut.sum())
    for i, j in rng.choice(L, size=(L // 6, 2), replace=False):
        Z[:, j] = (Z[:, i] * 7 + 3) % states
    if gap:
        Z[rng.random((M, L)) < gap] = 20
    return Z.astype(np.int8)


def rel(a, b):
    m = np.isfinite(b)
    return np.abs(a[m] - b[m]).max() / np.abs(b[m]).max()


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('M,L', [(60, 40), (900, 30)])       # Woodbury (M + 1 < 20 L / sqrt 2) and direct routes
def test_gaussdca(device, M, L):
    Z = synthetic(M, L)
    S, meff, theta = gaussdca_reference(Z)
    r = jdca.gaussdca(Z, device=device)
    assert r.theta == pytest.approx(theta, rel=1e-12)
    assert r.meff == pytest.approx(meff, rel=1e-12)
    assert rel(r.scores, S) < TOL


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('M', [300, 2200])                  # L = 150: several GPU tiles; Woodbury and (chunked) direct routes
def test_long_chain(device, M):
    Z = synthetic(M, 150, seed=8)
    S, _, _ = gaussdca_reference(Z)
    assert rel(jdca.gaussdca(Z, device=device).scores, S) < TOL
    S, _ = ridge_reference(Z)
    assert rel(jdca.ridge_dca(Z, device=device).scores, S) < TOL


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('states', [20, 12])
def test_gaussdca_gap_free(device, states):
    """No gap and no other symbol: GaussDCA.jl takes q = the largest code present, so the last amino acid becomes the reference state."""
    Z = synthetic(150, 30, seed=6, gap=0, states=states)
    assert Z.max() == states - 1
    S, meff, _ = gaussdca_reference(Z)
    r = jdca.gaussdca(Z, device=device)
    assert r.meff == pytest.approx(meff, rel=1e-12)
    assert rel(r.scores, S) < TOL


@pytest.mark.parametrize('device', DEVICES)
def test_gaussdca_parameters(device):
    Z = synthetic(120, 35, seed=1)
    for pc, th in ((0.5, 0.2), (0.95, 0.0), (0.3, 0.3)):
        S, meff, _ = gaussdca_reference(Z, pseudocount=pc, theta=th)
        r = jdca.gaussdca(Z, pseudocount=pc, theta=th, device=device)
        assert r.meff == pytest.approx(meff, rel=1e-12)
        assert rel(r.scores, S) < TOL


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('M,L', [(60, 40), (900, 30)])
def test_gaussdca_adaptive(device, M, L):
    from jdca.gauss import adaptive_pseudocount
    Z = synthetic(M, L, seed=4)
    S, meff, _ = gaussdca_reference(Z, pseudocount=adaptive_pseudocount(M, L), theta='identity0.8', eps=1e-4, apc_offdiagonal=False,
                                    q=21)
    r = jdca.gaussdca(Z, mode='adaptive', device=device)
    assert r.meff == pytest.approx(meff, rel=1e-12)
    assert rel(r.scores, S) < TOL


@pytest.mark.parametrize('device', DEVICES)
def test_windowed(device):
    Z = synthetic(300, 61, seed=5)
    w = jdca.gaussdca(Z, window=10, device=device).scores
    sep = np.abs(np.subtract.outer(np.arange(61), np.arange(61)))
    assert np.isfinite(w[sep <= 10]).all() and np.isnan(w[sep > 10]).all()
    assert rel(w, windowed_reference(Z, 10)) < TOL
    i, j, _ = jdca.ranking(w, 5)
    assert (j - i <= 10).all() and len(i) == ((sep >= 5) & (sep <= 10)).sum() // 2
    whole = jdca.gaussdca(Z, device=device).scores                # one tile spans the chain: the whole map
    assert np.array_equal(jdca.gaussdca(Z, window=30, device=device).scores, whole)


@pytest.mark.parametrize('device', DEVICES)
def test_windowed_adaptive(device):
    Z = synthetic(300, 61, seed=9)
    assert rel(jdca.gaussdca(Z, mode='adaptive', window=10, device=device).scores, windowed_reference(Z, 10, adaptive=True)) < TOL


@pytest.mark.parametrize('device', DEVICES)
def test_ridge_direct_tiles(device):
    """Ridge on its Cholesky route (M + 1 >= 21 Lb / sqrt 2) with several tiles: the tile sums stop at the padded positions."""
    Z = synthetic(2600, 150, seed=10)
    S, meff = ridge_reference(Z)
    r = jdca.ridge_dca(Z, device=device)
    assert r.meff == pytest.approx(meff, rel=1e-12)
    assert rel(r.scores, S) < TOL


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('M,L', [(60, 40), (900, 30)])
@pytest.mark.parametrize('column_ridge,score', [(True, 'pc'), (False, 'fn'), (False, 'pc'), (True, 'fn')])
def test_ridge(device, M, L, column_ridge, score):
    Z = synthetic(M, L, seed=2)
    c = 4.07 if column_ridge else 4.5
    S, meff = ridge_reference(Z, c=c, column_ridge=column_ridge, score=score)
    r = jdca.ridge_dca(Z, c=c, column_ridge=column_ridge, score=score, device=device)
    assert r.meff == pytest.approx(meff, rel=1e-12)
    assert rel(r.scores, S) < TOL


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('M,L', [(60, 40), (900, 30)])
def test_humphreys(device, M, L):
    """humphreys_dca against a step-by-step transcription of their TensorFlow graph: raw scores (their output) and with their APC."""
    Z = synthetic(M, L, seed=4)
    raw, meff = humphreys_reference(Z)
    r = jdca.humphreys_dca(Z, device=device, use_apc=False)
    assert r.meff == pytest.approx(meff, rel=1e-12)
    assert rel(r.scores, raw) < TOL
    assert rel(jdca.humphreys_dca(Z, device=device).scores, humphreys_apc(raw)) < TOL


@pytest.mark.parametrize('device', DEVICES)
def test_identity_counts(device):
    rng = np.random.default_rng(3)
    Z = synthetic(2500, 25, seed=3, gap=0)                         # several row blocks on either device
    Z[rng.random(Z.shape) < rng.random((len(Z), 1)) * 0.8] = 20     # rows with very different gap counts: block pairs get skipped
    dev = J.device(device)
    S = (Z[:, None, :] == Z[None, :, :]).sum(-1)
    for k in (0, 1, 13, 20, 25):
        assert np.array_equal(jdca.identity_counts(Z, k, dev), (S >= k).sum(1))
    M = len(Z)
    assert jdca.mean_identity(Z, dev) == pytest.approx((S.sum() - S.trace()) / 2 / (M * (M - 1) / 2) / Z.shape[1], rel=1e-12)


@pytest.mark.parametrize('device', DEVICES)
def test_edge_cases(device):
    Z = np.array([[0, 1, 2, 3], [4, 5, 6, 7]], np.int8)            # no column in common: mean identity 0 -> theta 0.5, as GaussDCA.jl
    assert jdca.sequence_weights(Z, 'auto', J.device(device))[2] == 0.5
    assert np.isfinite(jdca.gaussdca(synthetic(1, 20), device=device).scores).all()
    with pytest.raises(ValueError):
        jdca.ridge_dca(synthetic(1, 20), device=device)
    for kw in (dict(pseudocount=0), dict(pseudocount=1.5), dict(theta=2.0), dict(window=0)):
        with pytest.raises(ValueError):
            jdca.gaussdca(synthetic(50, 20), device=device, **kw)
    Z = synthetic(50, 20)
    for bad in (Z + 1, Z.astype(np.uint8) - np.uint8(1), Z[0], Z.astype(float)):     # 1-based, wrapped negative, 1-D, float
        for f in (jdca.gaussdca, jdca.ridge_dca, jdca.humphreys_dca):
            with pytest.raises(ValueError):
                f(bad, device=device)
    with pytest.raises(ValueError):                                 # pseudocount 1: every coupling is 0, APC undefined, not a NaN map
        jdca.gaussdca(Z, pseudocount=1.0, device=device)


@pytest.mark.parametrize('device', DEVICES)
def test_validation(device):
    Z = synthetic(50, 20)
    for kw in (dict(device='tpu'), dict(window=2.7), dict(window=True), dict(max_gap_fraction=0.5)):
        with pytest.raises(ValueError):
            jdca.gaussdca(Z, **dict(dict(device=device), **kw))
    for kw in (dict(identity=1.0), dict(identity=-0.1), dict(max_gap_fraction=0.5)):
        with pytest.raises(ValueError):
            jdca.ridge_dca(Z, device=device, **kw)
    assert jdca.ridge_dca(Z, device=device).theta == 0.2 and jdca.humphreys_dca(Z, device=device).theta == 0.2
    gaps = np.full((300, 50), 20, np.int8)                          # no amino acid: every coupling is exactly zero
    one = gaps.copy()
    one[:, 7] = synthetic(300, 1)[:, 0]                             # one informative column: still none
    for bad in (gaps, one):
        for kw in (dict(), dict(mode='adaptive')):
            with pytest.raises(ValueError):
                jdca.gaussdca(bad, device=device, **kw)
    two = one.copy()
    two[:, 30] = synthetic(300, 1, seed=1)[:, 0]
    assert np.isfinite(jdca.gaussdca(two, device=device).scores).all()
    long = np.full((200, 90), 20, np.int8)                          # windowed: a tile without signal gives zeros, the others scores
    long[:, :40] = synthetic(200, 40, seed=2)
    w = jdca.gaussdca(long, window=10, device=device).scores
    assert np.isfinite(w[:40, :40][np.abs(np.subtract.outer(np.arange(40), np.arange(40))) <= 10]).all()
    assert not w[60:, 60:][np.isfinite(w[60:, 60:])].any()


@pytest.mark.skipif('gpu' not in DEVICES, reason='needs a GPU')
def test_gpu_memory_fallback(monkeypatch, capsys):
    """A map that does not fit in GPU memory is computed on the CPU, with a message."""
    from jdca import gauss

    def oom(*a, **k):
        raise RuntimeError('RESOURCE_EXHAUSTED: Out of memory while trying to allocate 9.99GiB.')
    Z = synthetic(300, 40, seed=11)
    cpu = jdca.gaussdca(Z, device='cpu').scores
    monkeypatch.setattr(gauss, '_norms_jax', oom)
    assert rel(jdca.gaussdca(Z, device='gpu').scores, cpu) < 1e-12
    assert 'does not fit in GPU memory' in capsys.readouterr().err


def test_server_not_answering(monkeypatch, tmp_path, capsys):
    """A server that accepts no connection (e.g. suspended): the client gives up after TIMEOUT and computes locally."""
    import socket
    from jdca import server
    d = tmp_path / 'srv'
    d.mkdir(mode=0o700)
    path = str(d / 'server.sock')
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.bind(path)
    s.listen(1)                                                     # connections queue up, nothing ever answers
    monkeypatch.setattr(server, 'SOCKET', path)
    monkeypatch.setattr(server, 'TIMEOUT', 0.5)
    monkeypatch.setattr(server, '_CONN', {})
    try:
        t = time.perf_counter()
        r = jdca.gaussdca(synthetic(60, 20), device='auto')
        assert time.perf_counter() - t < 30 and np.isfinite(r.scores).all()
        assert 'does not answer' in capsys.readouterr().err
        assert server._ask('status') == ('timeout',)
        with pytest.raises(RuntimeError):
            jdca.gaussdca(synthetic(60, 20), device='server')
    finally:
        s.close()


def test_read_alignment(tmp_path):
    text = '>q\nACDE-FG\n>s1\nAC.dDEkk-FG\n>s2 gappy\n---x----\n>s3\nACXEBFZ\n'
    p = tmp_path / 'x.a3m'
    p.write_text(text)
    Z = jdca.read_alignment(p, max_gap_fraction=0.9)
    assert Z.tolist() == [[0, 1, 2, 3, 20, 4, 5], [0, 1, 2, 3, 20, 4, 5], [0, 1, 20, 3, 20, 4, 20]]
    assert len(jdca.read_alignment(p, max_gap_fraction=1.0)) == 4
    assert jdca.humphreys_dca(p, device='cpu').scores.shape == (7, 7)             # a path: every sequence kept, as in their script
    g = tmp_path / 'x.a3m.gz'
    g.write_bytes(gzip.compress(text.encode()))
    assert np.array_equal(jdca.read_alignment(g), Z)
    for bad, msg in (('>a\n\n>b\nAC\n', 'no match columns'), ('>a\nacd\n>b\nefg\n', 'no match columns'),
                     ('ACDE\nACDE\n', 'no FASTA'), ('>a\nAC\n>b\nACD\n', 'not aligned')):
        p.write_text(bad)
        with pytest.raises(ValueError, match=msg):
            jdca.read_alignment(p)


def test_cli(tmp_path):
    Z = synthetic(80, 30, seed=7)
    aln = tmp_path / 'aln.fasta'
    aln.write_text(''.join(f'>s{k}\n' + ''.join('ACDEFGHIKLMNPQRSTVWY-'[c] for c in row) + '\n' for k, row in enumerate(Z)))
    out = tmp_path / 'out.txt'
    from jdca.cli import main
    assert main([str(aln), '-o', str(out), '--device', 'cpu']) == 0
    rows = np.loadtxt(out)
    i, j, s = jdca.ranking(jdca.gaussdca(jdca.read_alignment(aln), device='cpu').scores)
    assert len(rows) == len(i) and np.array_equal(rows[:, 0].astype(int), i + 1) and np.array_equal(rows[:, 1].astype(int), j + 1)
    assert np.allclose(rows[:, 2], s, rtol=1e-6)
    for opts, call, rank_kw in (
        (['--method', 'humphreys'], lambda: jdca.humphreys_dca(aln, device='cpu'), {}),
        (['--method', 'ridge'], lambda: jdca.ridge_dca(aln, device='cpu'), {}),
        (['--method', 'span'], lambda: jdca.span_dca(aln, device='cpu'), {}),
        (['--method', 'span', '--prior', 'ln21', '--score', 'fn'],
         lambda: jdca.span_dca(aln, prior='ln21', score='fn', device='cpu'), {}),
        (['--method', 'span', '--chains', '15,15'],
         lambda: jdca.span_dca(aln, chains=(15, 15), device='cpu'), {'chains': (15, 15)}),
        (['--mode', 'adaptive'], lambda: jdca.gaussdca(aln, mode='adaptive', device='cpu'), {}),
        (['--mode', 'indep'], lambda: jdca.gaussdca(aln, mode='indep', device='cpu'), {}),
        (['--mode', 'span'], lambda: jdca.gaussdca(aln, mode='span', device='cpu'), {}),
        (['--window', '10'], lambda: jdca.gaussdca(aln, window=10, device='cpu'), {}),
    ):
        assert main([str(aln), '-o', str(out), '--device', 'cpu'] + opts) == 0
        rows = np.loadtxt(out)
        i, j, s = jdca.ranking(call().scores, **rank_kw)
        assert np.array_equal(rows[:, 0].astype(int), i + 1) and np.array_equal(rows[:, 1].astype(int), j + 1), opts
        assert np.allclose(rows[:, 2], s, rtol=1e-6), opts
    # Inter-chain boundary pair (15, 16) (1-based, |i-j|=1) must be present for --chains 15,15 despite --min-separation 5
    assert main([str(aln), '-o', str(out), '--device', 'cpu', '--method', 'span', '--chains', '15,15']) == 0
    rows_mc = np.loadtxt(out)
    pairs_mc = set(zip(rows_mc[:, 0].astype(int), rows_mc[:, 1].astype(int)))
    assert (15, 16) in pairs_mc and (14, 15) not in pairs_mc
    # ColabFold header auto-detection and --no-chains-from-header in CLI
    cf = tmp_path / 'complex.a3m'
    cf.write_text('#15,15\t1,1\n' + aln.read_text())
    assert main([str(cf), '-o', str(out), '--device', 'cpu', '--method', 'span']) == 0
    rows_auto = np.loadtxt(out)
    assert np.allclose(rows_auto, rows_mc, rtol=1e-6)
    assert main([str(cf), '-o', str(out), '--device', 'cpu', '--method', 'span', '--no-chains-from-header']) == 0
    rows_no = np.loadtxt(out)
    i0, j0, s0 = jdca.ranking(jdca.span_dca(Z, device='cpu').scores)
    assert np.array_equal(rows_no[:, 0].astype(int), i0 + 1) and np.allclose(rows_no[:, 2], s0, rtol=1e-6)


@pytest.mark.skipif('gpu' not in DEVICES, reason='the server needs a GPU')
def test_server():
    """A server on a private socket: results equal the local GPU call, also with several threads in one client."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    d = tempfile.mkdtemp()                                        # mode 0700
    # No preallocation for the client either: by default it takes what this process leaves of the GPU, and a server that has to
    # compile a program (an empty cache) then runs out of memory.
    pp = [root, os.path.join(root, 'tests')] + ([os.environ['PYTHONPATH']] if os.environ.get('PYTHONPATH') else [])
    env = dict(os.environ, JDCA_SOCKET=os.path.join(d, 'server.sock'),
               PYTHONPATH=os.pathsep.join(pp), XLA_PYTHON_CLIENT_PREALLOCATE='false')
    srv = subprocess.Popen([sys.executable, '-m', 'jdca.server', 'start', '--foreground'], env=env, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL)
    try:
        for _ in range(120):
            if os.path.exists(env['JDCA_SOCKET']):
                break
            time.sleep(0.5)
        code = ('import threading, numpy as np, jdca, jdca.server\n'
                'from test_jdca import synthetic\n'
                'Zs = [synthetic(200 + 40 * k, 30 + k, seed=k) for k in range(6)]\n'
                'local = [jdca.gaussdca(Z, device="gpu").scores for Z in Zs]\n'
                'got = [None] * 6\n'
                'def run(k): got[k] = jdca.gaussdca(Zs[k], device="server").scores\n'
                'ts = [threading.Thread(target=run, args=(k,)) for k in range(6)]\n'
                '[t.start() for t in ts]; [t.join() for t in ts]\n'
                'assert all(np.array_equal(a, b) for a, b in zip(got, local)), "server != local"\n'
                'Z = Zs[5]\n'
                'for f in (lambda d: jdca.ridge_dca(Z, device=d), lambda d: jdca.humphreys_dca(Z, device=d),\n'
                '          lambda d: jdca.gaussdca(Z, mode="adaptive", window=8, device=d),\n'
                '          lambda d: jdca.indep_gaussdca(Z, device=d),\n'
                '          lambda d: jdca.span_dca(Z, device=d),\n'
                '          lambda d: jdca.span_dca(Z, prior="ln21", device=d),\n'
                '          lambda d: jdca.span_dca(Z, chains=(15, 20), device=d)):\n'
                '    rs, rg = f("server"), f("gpu")\n'
                '    assert np.array_equal(rs.scores, rg.scores, equal_nan=True), "server != local"\n'
                '    if hasattr(rg, "pair_meff") and rg.pair_meff is not None:\n'
                '        assert np.array_equal(rs.pair_meff, rg.pair_meff), "pair_meff mismatch"\n'
                'try:\n'
                '    jdca.server.request("gaussdca", Z, dict(mode="bogus"), required=True)\n'
                'except ValueError as e:\n'
                '    assert "bogus" in str(e)\n'
                'else:\n'
                '    raise AssertionError("no error reply")\n'
                'assert np.array_equal(jdca.gaussdca(Z, device="server").scores, local[5]), "connection unusable after an error"\n'
                'print("ok")\n')
        p = subprocess.run([sys.executable, '-c', code], env=env, capture_output=True, text=True, cwd=root)
        assert p.stdout.strip().endswith('ok'), p.stderr[-2000:]
    finally:
        stop = subprocess.run([sys.executable, '-m', 'jdca.server', 'stop'], env=env, capture_output=True, text=True)
        srv.wait(timeout=60)
        shutil.rmtree(d, ignore_errors=True)
    assert stop.stdout.strip() == 'stopped'                       # `stop` returns once the server has exited: a restart can follow


@pytest.mark.parametrize('device', DEVICES)
def test_overlap_weights_multidomain(device):
    """Overlap weights on a multi-domain chimera with huge |g_a - g_b| (where gap-count pruning would fail) and short fragments."""
    rng = np.random.default_rng(42)
    L = 120
    # Full-length query + 150 domain-A homologs (cols 0..49) + 150 domain-B homologs (cols 70..119) + 20 full-length + 10 tiny fragments
    Z = np.full((331, L), 20, dtype=np.int8)
    q_seq = rng.integers(0, 20, size=L, dtype=np.int8)
    Z[0] = q_seq
    # Domain-A homologs closely matching query (so |g_a - g_b| = 70 vs query, yet ov = 50 >= 0.5*min(50, 120) and 100% match!)
    Z[1:151, :50] = q_seq[:50]
    mut_a = rng.random((150, 50)) < 0.15
    Z[1:151, :50][mut_a] = rng.integers(0, 20, mut_a.sum(), dtype=np.int8)
    # Domain-B homologs
    Z[151:301, 70:] = q_seq[70:]
    mut_b = rng.random((150, 50)) < 0.20
    Z[151:301, 70:][mut_b] = rng.integers(0, 20, mut_b.sum(), dtype=np.int8)
    # Full-length homologs
    Z[301:321] = q_seq
    mut_f = rng.random((20, L)) < 0.15
    Z[301:321][mut_f] = rng.integers(0, 20, mut_f.sum(), dtype=np.int8)
    # Tiny fragments (< min_ov = 15): must receive count clamped to 1 (weight 1.0)
    Z[321:, :8] = q_seq[:8]

    dev = J.device(device)
    w_ref, meff_ref = overlap_weights_reference(Z, threshold=0.8, min_ov=15)
    w_got, meff_got = jdca.overlap_weights(Z, threshold=0.8, min_ov=15, dev=dev)
    assert np.max(np.abs(w_got - w_ref)) < 1e-12
    assert meff_got == pytest.approx(meff_ref, rel=1e-12)
    assert np.all(w_got[321:] == 1.0)
    # Query must see both full-length AND matching single-domain homologs despite |g_a - g_b| = 70
    assert w_got[0] < 1.0 / 25.0


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('M,L,force_route', [
    (60, 40, 'woodbury'),
    (60, 40, 'direct'),
    (900, 30, 'woodbury'),
    (900, 30, 'direct'),
])
def test_indep_gaussdca_vs_float64_ref(device, M, L, force_route):
    """indep_gaussdca (both Woodbury and Direct) against direct float64 dense inverse."""
    Z = synthetic(M, L, seed=17, gap=0.35)
    S_ref, m_ref, wi_ref = indep_gaussdca_reference(Z)
    r = jdca.indep_gaussdca(Z, device=device, force_route=force_route)
    assert len(r) == 4
    assert r.theta == pytest.approx(0.2, rel=1e-12)
    assert r.meff == pytest.approx(m_ref, rel=1e-5)
    assert np.max(np.abs(r.col_meff - wi_ref)) / max(wi_ref.max(), 1.0) < 1e-5
    assert np.max(np.abs(r.scores - S_ref)) < 1e-4
    # gaussdca(..., mode='indep') preserves 3-tuple unpacking and matches indep_gaussdca
    if force_route == ('woodbury' if M < L * 20 / np.sqrt(2.0) else 'direct'):
        s3, m3, th3 = jdca.gaussdca(Z, mode='indep', device=device)
        assert np.max(np.abs(s3 - r.scores)) < 1e-12
        assert m3 == pytest.approx(r.meff, rel=1e-12) and th3 == pytest.approx(0.2, rel=1e-12)


@pytest.mark.parametrize('device', DEVICES)
def test_indep_gaussdca_multitile_and_long(device):
    """Multi-tile (L=150), disconnected component splitting, windowed fallback, and edge cases."""
    # Multi-tile Woodbury vs Direct parity
    Z = synthetic(260, 150, seed=19, gap=0.3)
    rw = jdca.indep_gaussdca(Z, device=device, force_route='woodbury')
    rd = jdca.indep_gaussdca(Z, device=device, force_route='direct')
    assert np.max(np.abs(rw.scores - rd.scores)) < 1e-4

    # Disconnected 2-domain split (triggering comp_min_L=100) vs full single-component solve
    rng = np.random.default_rng(23)
    Z_disc = np.full((121, 200), 20, dtype=np.int8)
    Z_disc[0] = rng.integers(0, 20, size=200, dtype=np.int8)
    Z_disc[1:61, :90] = synthetic(60, 90, seed=24, gap=0.05)
    Z_disc[61:, 110:] = synthetic(60, 90, seed=25, gap=0.05)
    r_split = jdca.indep_gaussdca(Z_disc, comp_min_L=100, comp_thresh=0.005, device=device)
    r_full = jdca.indep_gaussdca(Z_disc, comp_thresh=0.0, device=device)
    assert np.max(np.abs(r_split.scores[:90, 110:])) == 0.0
    assert np.corrcoef(r_split.scores[:90, :90].ravel(), r_full.scores[:90, :90].ravel())[0, 1] > 0.995

    # Windowed mode (win_thresh=120, win_half=50 on L=160)
    Z_w = synthetic(100, 160, seed=29, gap=0.1)
    r_win = jdca.indep_gaussdca(Z_w, win_thresh=120, win_half=50, comp_thresh=0.0, device=device)
    assert r_win.scores.shape == (160, 160) and np.isfinite(r_win.scores).all()
    sep = np.abs(np.subtract.outer(np.arange(160), np.arange(160)))
    assert np.all(r_win.scores[sep > 50] == 0.0)
    assert np.any(r_win.scores[sep <= 50] != 0.0)

    # Edge cases: M=1 and all-gap columns stay finite
    r1 = jdca.indep_gaussdca(synthetic(1, 20), device=device)
    assert r1.scores.shape == (20, 20) and not r1.scores.any() and r1.meff == 1.0
    Z_gap = synthetic(50, 30, seed=31, gap=0.1)
    Z_gap[:, 5:10] = 20
    rg = jdca.indep_gaussdca(Z_gap, device=device)
    assert np.isfinite(rg.scores).all() and not rg.scores[5:10, :].any() and not rg.col_meff[5:10].any()


@pytest.mark.skipif('gpu' not in DEVICES, reason='needs a GPU')
def test_indep_gpu_memory_fallback(monkeypatch, capsys):
    """indep_gaussdca falls back cleanly to CPU on GPU OOM."""
    from jdca import gauss

    def oom(*a, **k):
        raise RuntimeError('RESOURCE_EXHAUSTED: Out of memory while trying to allocate 9.99GiB.')
    Z = synthetic(120, 40, seed=33, gap=0.3)
    cpu = jdca.indep_gaussdca(Z, device='cpu')
    monkeypatch.setattr(gauss, '_indep_core_jax', oom)
    got = jdca.indep_gaussdca(Z, device='gpu')
    assert np.max(np.abs(got.scores - cpu.scores)) < 1e-12
    assert 'does not fit in GPU memory' in capsys.readouterr().err


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('M,L,force_route', [
    (60, 40, 'woodbury'),
    (60, 40, 'direct'),
    (900, 30, 'woodbury'),
    (900, 30, 'direct'),
])
@pytest.mark.parametrize('prior,score', [('auto', 'pc'), ('ln21', 'pc'), ('sqrt20', 'fn')])
def test_span_dca_vs_float64_ref(device, M, L, force_route, prior, score):
    """span_dca (Woodbury & Direct, auto/sqrt20 & ln21, pc & fn) against float64 dense inverse."""
    Z = synthetic(M, L, seed=41, gap=0.30)
    S_ref, m_ref, wi_ref = span_dca_reference(Z, prior=prior, score=score)
    r = jdca.span_dca(Z, prior=prior, score=score, device=device, force_route=force_route)
    assert len(r) == 4
    assert r.theta == pytest.approx(0.2, rel=1e-12)
    assert r.meff == pytest.approx(m_ref, rel=1e-5)
    assert np.max(np.abs(r.col_meff - wi_ref)) / max(wi_ref.max(), 1.0) < 1e-5
    assert np.max(np.abs(r.scores - S_ref)) < 1e-4
    # 'auto' must equal 'sqrt20' and gaussdca(mode='span') must preserve 3-tuple unpacking
    if prior == 'auto' and score == 'pc' and force_route == ('woodbury' if M + 1 < L * 21 / np.sqrt(2.0) else 'direct'):
        r_sq = jdca.span_dca(Z, prior='sqrt20', device=device)
        assert np.max(np.abs(r_sq.scores - r.scores)) < 1e-12
        s3, m3, th3 = jdca.gaussdca(Z, mode='span', device=device)
        assert np.max(np.abs(s3 - r.scores)) < 1e-12
        assert m3 == pytest.approx(r.meff, rel=1e-12) and th3 == pytest.approx(0.2, rel=1e-12)


@pytest.mark.parametrize('device', DEVICES)
def test_span_dca_multitile_chimera_and_edges(device):
    """Multi-tile parity, 73:1 chimera invariance, component split, windowed mode, and edge cases."""
    # Multi-tile Woodbury vs Direct parity
    Z = synthetic(260, 150, seed=43, gap=0.25)
    rw = jdca.span_dca(Z, device=device, force_route='woodbury')
    rd = jdca.span_dca(Z, device=device, force_route='direct')
    assert np.max(np.abs(rw.scores - rd.scores)) < 1e-4

    # 73:1 chimera invariance: shallow domain (50 seqs) stitched onto 73x deeper domain (3650 seqs) + 1 shared query
    Z_deep = synthetic(3650, 60, seed=44, gap=0.05)
    Z_shal = synthetic(50, 50, seed=45, gap=0.05)
    Z_chi = np.full((1 + 3649 + 49, 110), 20, dtype=np.int8)
    Z_chi[0, :60] = Z_deep[0]
    Z_chi[0, 60:] = Z_shal[0]
    Z_chi[1:3650, :60] = Z_deep[1:]
    Z_chi[3650:, 60:] = Z_shal[1:]
    r_alone = jdca.span_dca(Z_shal, device=device)
    r_chi = jdca.span_dca(Z_chi, comp_thresh=0.0, device=device)
    sub = r_chi.scores[60:, 60:]
    assert np.corrcoef(r_alone.scores.ravel(), sub.ravel())[0, 1] > 0.995
    assert np.max(np.abs(r_alone.col_meff - r_chi.col_meff[60:])) / max(r_alone.col_meff.max(), 1.0) < 0.05

    # Disconnected component split (comp_min_L=100) vs full single-component solve
    rng = np.random.default_rng(47)
    Z_disc = np.full((121, 200), 20, dtype=np.int8)
    Z_disc[0] = rng.integers(0, 20, size=200, dtype=np.int8)
    Z_disc[1:61, :90] = synthetic(60, 90, seed=48, gap=0.05)
    Z_disc[61:, 110:] = synthetic(60, 90, seed=49, gap=0.05)
    r_split = jdca.span_dca(Z_disc, comp_min_L=100, comp_thresh=0.005, device=device)
    r_full = jdca.span_dca(Z_disc, comp_thresh=0.0, device=device)
    assert np.max(np.abs(r_split.scores[:90, 110:])) == 0.0
    assert np.corrcoef(r_split.scores[:90, :90].ravel(), r_full.scores[:90, :90].ravel())[0, 1] > 0.995

    # Windowed mode (win_thresh=120, win_half=50 on L=160)
    Z_w = synthetic(100, 160, seed=53, gap=0.1)
    r_win = jdca.span_dca(Z_w, win_thresh=120, win_half=50, comp_thresh=0.0, device=device)
    assert r_win.scores.shape == (160, 160) and np.isfinite(r_win.scores).all()
    sep = np.abs(np.subtract.outer(np.arange(160), np.arange(160)))
    assert np.all(r_win.scores[sep > 50] == 0.0)
    assert np.any(r_win.scores[sep <= 50] != 0.0)

    # Edge cases: M=1, all-gap columns, custom float prior, and validation errors
    r1 = jdca.span_dca(synthetic(1, 20), device=device)
    assert r1.scores.shape == (20, 20) and not r1.scores.any() and r1.meff == 1.0
    Z_gap = synthetic(50, 30, seed=59, gap=0.1)
    Z_gap[:, 5:10] = 20
    rg = jdca.span_dca(Z_gap, device=device)
    assert np.isfinite(rg.scores).all() and not rg.scores[5:10, :].any() and not rg.col_meff[5:10].any()
    rc = jdca.span_dca(synthetic(40, 20, seed=61), prior=3.5, device=device)
    assert np.isfinite(rc.scores).all()
    with pytest.raises(ValueError):
        jdca.span_dca(synthetic(40, 20), prior='bogus', device=device)
    with pytest.raises(ValueError):
        jdca.span_dca(synthetic(40, 20), prior=-1.0, device=device)
    with pytest.raises(ValueError):
        jdca.span_dca(synthetic(40, 20), score='bogus', device=device)
    with pytest.raises(ValueError):
        jdca.span_dca(synthetic(40, 20), max_gap_fraction=0.9, device=device)
    with pytest.raises(ValueError):
        jdca.span_dca(synthetic(40, 20), w_raw=np.ones(10), device=device)
    with pytest.raises(ValueError):
        jdca.gaussdca(synthetic(40, 20), mode='span', pseudocount=0.5, device=device)


def test_apc_sqrt_limits():
    """apc_sqrt nulls constant backgrounds, equals apc_coocc on binary C, converges to apc as O(1/L), and decouples disjoint domains."""
    rng = np.random.default_rng(71)
    u = 0.5 + rng.random(24)
    A = rng.random((24, 24))
    C_full = np.ones((24, 24)) - np.eye(24)
    S_const = np.ones((24, 24)) - np.eye(24)
    assert np.max(np.abs(jdca.apc_sqrt(S_const, C_full))) < 1e-12
    S = 0.5 * (A + A.T)
    np.fill_diagonal(S, 0.0)
    assert np.max(np.abs(jdca.apc_sqrt(S, C_full) - jdca.apc_coocc(S, C_full))) < 1e-12
    A100 = rng.random((100, 100))
    S100 = 0.5 * (A100 + A100.T)
    np.fill_diagonal(S100, 0.0)
    C100 = np.ones((100, 100)) - np.eye(100)
    assert np.max(np.abs(jdca.apc_sqrt(S100, C100) - jdca.apc(S100, offdiagonal=True))) < 2e-3
    # Exact decoupling of disjoint 2-domain block-diagonal C: each block equals its own standalone apc_sqrt to machine precision
    S2 = np.zeros((30, 30))
    B1 = rng.random((12, 12)); B1 = 0.5 * (B1 + B1.T); np.fill_diagonal(B1, 0.0)
    B2 = rng.random((18, 18)); B2 = 0.5 * (B2 + B2.T); np.fill_diagonal(B2, 0.0)
    S2[:12, :12] = B1
    S2[12:, 12:] = B2
    C1 = 1.0 - np.eye(12)
    C2_blk = 1.0 - np.eye(18)
    C2 = np.zeros((30, 30))
    C2[:12, :12] = C1
    C2[12:, 12:] = C2_blk
    out = jdca.apc_sqrt(S2, C2)
    assert np.allclose(out[:12, :12], jdca.apc_sqrt(B1, C1), atol=1e-12)
    assert np.allclose(out[12:, 12:], jdca.apc_sqrt(B2, C2_blk), atol=1e-12)
    assert not out[:12, 12:].any()
    assert np.isfinite(jdca.apc_sqrt(np.outer(u, u) * C_full, C_full)).all()


@pytest.mark.skipif('gpu' not in DEVICES, reason='needs a GPU')
def test_span_gpu_memory_fallback(monkeypatch, capsys):
    """span_dca falls back cleanly to CPU on GPU OOM."""
    from jdca import span

    def oom(*a, **k):
        raise RuntimeError('RESOURCE_EXHAUSTED: Out of memory while trying to allocate 9.99GiB.')
    Z = synthetic(120, 40, seed=67, gap=0.3)
    cpu = jdca.span_dca(Z, device='cpu')
    monkeypatch.setattr(span, '_span_core_jax', oom)
    got = jdca.span_dca(Z, device='gpu')
    assert np.max(np.abs(got.scores - cpu.scores)) < 1e-12
    assert 'does not fit in GPU memory' in capsys.readouterr().err


def _make_hybrid_2ch(M_pair, M_u0, M_u1, L0, L1, seed=101, gap=0.15):
    """Build synthetic 2-chain hybrid MSA [paired; unpaired_A; unpaired_B]."""
    rng = np.random.default_rng(seed)
    Zp = synthetic(M_pair, L0 + L1, seed=seed, gap=gap)
    # Plant a strong inter-chain coevolving pair between col 2 (chain 0) and col L0+3 (chain 1)
    aa = rng.integers(0, 20, size=M_pair, dtype=np.int8)
    Zp[:, 2] = aa
    Zp[:, L0 + 3] = (aa + 5) % 20
    rows = [Zp]
    if M_u0 > 0:
        u0 = np.full((M_u0, L0 + L1), 20, dtype=np.int8)
        u0[:, :L0] = synthetic(M_u0, L0, seed=seed + 1, gap=gap)
        rows.append(u0)
    if M_u1 > 0:
        u1 = np.full((M_u1, L0 + L1), 20, dtype=np.int8)
        u1[:, L0:] = synthetic(M_u1, L1, seed=seed + 2, gap=gap)
        rows.append(u1)
    return np.ascontiguousarray(np.vstack(rows))


def _make_hybrid_3ch(seed=131):
    """Build synthetic 3-chain partial-row hybrid MSA [A|B|C; A|---|C; A|B|---; A|---|---; ---|B|---; ---|---|C]."""
    L0, L1, L2 = 18, 16, 14
    Ltot = L0 + L1 + L2
    Z_abc = synthetic(30, Ltot, seed=seed, gap=0.10)
    Z_ac = np.full((18, Ltot), 20, dtype=np.int8)
    Z_ac[:, :L0] = synthetic(18, L0, seed=seed + 1, gap=0.10)
    Z_ac[:, L0 + L1:] = synthetic(18, L2, seed=seed + 2, gap=0.10)
    Z_ab = np.full((16, Ltot), 20, dtype=np.int8)
    Z_ab[:, :L0 + L1] = synthetic(16, L0 + L1, seed=seed + 3, gap=0.10)
    Z_a = np.full((25, Ltot), 20, dtype=np.int8)
    Z_a[:, :L0] = synthetic(25, L0, seed=seed + 4, gap=0.10)
    Z_b = np.full((20, Ltot), 20, dtype=np.int8)
    Z_b[:, L0:L0 + L1] = synthetic(20, L1, seed=seed + 5, gap=0.10)
    Z_c = np.full((22, Ltot), 20, dtype=np.int8)
    Z_c[:, L0 + L1:] = synthetic(22, L2, seed=seed + 6, gap=0.10)
    return np.ascontiguousarray(np.vstack([Z_abc, Z_ac, Z_ab, Z_a, Z_b, Z_c])), (L0, L1, L2)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('force_route', ['woodbury', 'direct'])
@pytest.mark.parametrize('score,use_apc', [('pc', True), ('fn', True), ('pc', False)])
def test_span_dca_multichain_vs_float64_ref(device, force_route, score, use_apc):
    """2-chain and 3-chain partial-row multichain span_dca match float64 reference on CPU and GPU (Woodbury & Direct)."""
    import pickle
    Z2 = _make_hybrid_2ch(55, 40, 35, 22, 18, seed=107)
    S_ref2, m_ref2, wi_ref2, pm_ref2 = span_dca_multichain_reference(Z2, (22, 18), score=score, use_apc=use_apc)
    r2 = jdca.span_dca(Z2, chains=(22, 18), score=score, use_apc=use_apc, device=device, force_route=force_route)
    assert isinstance(r2, jdca.IndepDCA) and isinstance(r2, jdca.SpanDCA) and len(r2) == 4
    s_u, m_u, th_u, w_u = r2
    assert s_u is r2.scores and m_u == r2.meff and th_u == pytest.approx(0.2, rel=1e-12) and w_u is r2.col_meff
    assert r2.meff == pytest.approx(m_ref2, rel=1e-5)
    assert np.max(np.abs(r2.col_meff - wi_ref2)) / max(wi_ref2.max(), 1.0) < 1e-5
    assert r2.pair_meff.shape == (2, 2) and np.allclose(r2.pair_meff, pm_ref2, rtol=1e-5, atol=1e-5)
    assert np.max(np.abs(r2.scores - S_ref2)) < 1e-4
    r2_pkl = pickle.loads(pickle.dumps(r2))
    assert np.array_equal(r2_pkl.scores, r2.scores) and np.array_equal(r2_pkl.pair_meff, r2.pair_meff)

    Z3, ch3 = _make_hybrid_3ch(seed=137)
    S_ref3, m_ref3, wi_ref3, pm_ref3 = span_dca_multichain_reference(Z3, ch3, score=score, use_apc=use_apc)
    r3 = jdca.span_dca(Z3, chains=ch3, score=score, use_apc=use_apc, device=device, force_route=force_route)
    assert r3.meff == pytest.approx(m_ref3, rel=1e-5)
    assert r3.pair_meff.shape == (3, 3) and np.allclose(r3.pair_meff, pm_ref3, rtol=1e-5, atol=1e-5)
    assert np.max(np.abs(r3.scores - S_ref3)) < 1e-4


@pytest.mark.parametrize('device', DEVICES)
def test_span_dca_multichain_invariants_and_edges(device):
    """K=1 bit-exactness, 0-paired exact zero, unobserved-pair collider immunity, conserved cols, non-windowed Woodbury."""
    # 1. K=1 bit-exact to chains=None
    Z1 = synthetic(60, 30, seed=141, gap=0.2)
    r_none = jdca.span_dca(Z1, device=device)
    r_one = jdca.span_dca(Z1, chains=(30,), device=device)
    assert r_none.pair_meff is None
    assert r_one.pair_meff.shape == (1, 1) and r_one.pair_meff[0, 0] == r_one.meff
    assert np.array_equal(r_none.scores, r_one.scores) and np.array_equal(r_none.col_meff, r_one.col_meff)

    # 2. Purely unpaired (only query row 0 spans both chains; all other rows are single-chain) -> exact 0 inter-chain
    Z_unp = _make_hybrid_2ch(1, 50, 45, 20, 18, seed=149)
    r_unp = jdca.span_dca(Z_unp, chains=(20, 18), device=device)
    assert np.all(r_unp.scores[:20, 20:] == 0.0) and np.all(r_unp.scores[20:, :20] == 0.0)
    assert r_unp.pair_meff[0, 1] == 0.0 and r_unp.pair_meff[1, 0] == 0.0
    assert r_unp.pair_meff[0, 0] > 1.0 and r_unp.pair_meff[1, 1] > 1.0

    # 3. Unobserved pair (A, C) in bridged 3-chain [A|B|---; ---|B|C] -> exact 0 on (A, C) for both use_apc=True & False
    L0, L1, L2 = 16, 16, 16
    Z_ab = np.full((40, L0 + L1 + L2), 20, dtype=np.int8)
    Z_ab[:, :L0 + L1] = synthetic(40, L0 + L1, seed=151, gap=0.1)
    Z_bc = np.full((40, L0 + L1 + L2), 20, dtype=np.int8)
    Z_bc[:, L0:] = synthetic(40, L1 + L2, seed=152, gap=0.1)
    Z_bridge = np.ascontiguousarray(np.vstack([Z_ab, Z_bc]))
    for ua in (True, False):
        rb = jdca.span_dca(Z_bridge, chains=(L0, L1, L2), use_apc=ua, device=device)
        assert np.all(rb.scores[:L0, L0 + L1:] == 0.0) and np.all(rb.scores[L0 + L1:, :L0] == 0.0)
        assert rb.pair_meff[0, 2] == 0.0 and rb.pair_meff[2, 0] == 0.0
        assert rb.pair_meff[0, 1] > 1.0 and rb.pair_meff[1, 2] > 1.0

    # 4. Disjoint 4-chain sub-complexes [A|B|---|---; ---|---|C|D]
    Z_d4 = np.full((70, 56), 20, dtype=np.int8)
    Z_d4[:35, :28] = synthetic(35, 28, seed=157, gap=0.1)
    Z_d4[35:, 28:] = synthetic(35, 28, seed=158, gap=0.1)
    rd4 = jdca.span_dca(Z_d4, chains=(14, 14, 14, 14), device=device)
    assert np.all(rd4.scores[:28, 28:] == 0.0) and np.all(rd4.pair_meff[:2, 2:] == 0.0)

    # 5. 100%-conserved columns in both chains -> exact 0 (no negative stripe from apc_rect)
    Z_cons = _make_hybrid_2ch(60, 20, 20, 20, 18, seed=163, gap=0.05)
    Z_cons[:, 0] = 0
    Z_cons[:, 20] = 1
    rc = jdca.span_dca(Z_cons, chains=(20, 18), device=device)
    assert np.all(rc.scores[0, 20:] == 0.0) and np.all(rc.scores[:20, 20] == 0.0)

    # 6. Non-windowed paired Woodbury: L0+L1 = 140 > win_thresh=100 must NOT zero inter-chain pairs at |i-j| > 40
    Z_long = _make_hybrid_2ch(50, 20, 20, 70, 70, seed=167, gap=0.1)
    rl_small_win = jdca.span_dca(Z_long, chains=(70, 70), win_thresh=100, win_half=40, device=device)
    rl_full = jdca.span_dca(Z_long, chains=(70, 70), win_thresh=1200, win_half=500, device=device)
    assert np.max(np.abs(rl_small_win.scores[:70, 70:] - rl_full.scores[:70, 70:])) < 1e-12
    assert rl_small_win.scores[2, 73] == rl_small_win.scores[:70, 70:].max() and rl_small_win.scores[2, 73] > 0.03

    # 7. Large K>=3 Direct pairwise fallback (L_comp > win_thresh with force_route='direct')
    Z3, ch3 = _make_hybrid_3ch(seed=173)
    r3_pw = jdca.span_dca(Z3, chains=ch3, win_thresh=40, win_half=15, force_route='direct', device=device)
    assert np.isfinite(r3_pw.scores).all() and r3_pw.pair_meff.shape == (3, 3) and r3_pw.pair_meff[0, 2] > 1.0

    # 8. Custom w_raw and validation errors
    Z2 = _make_hybrid_2ch(40, 15, 15, 16, 14, seed=179)
    rw = jdca.span_dca(Z2, chains=(16, 14), w_raw=np.ones(len(Z2)), device=device)
    assert np.isfinite(rw.scores).all()
    for bad_ch in ((0, 30), (10, 10), '16,14', (True, 29), ()):
        with pytest.raises(ValueError):
            jdca.span_dca(Z2, chains=bad_ch, device=device)
    with pytest.raises(ValueError):
        jdca.span_dca(Z2, chains_from_header='yes', device=device)


def test_read_chains_and_header_detection(tmp_path):
    """ColabFold #L1,L2,...\\tC1,C2,... header parsing, auto-detection, homomers, NUL bytes, and override warning."""
    Z = _make_hybrid_2ch(50, 20, 20, 18, 14, seed=181)
    body = ''.join(f'>s{k}\n' + ''.join('ACDEFGHIKLMNPQRSTVWY-'[c] for c in row) + '\n' for k, row in enumerate(Z))

    # Heterodimer header + trailing NUL byte
    p_het = tmp_path / 'het.a3m'
    p_het.write_bytes(b'#18,14\t1,1\x00\n' + body.encode() + b'\x00')
    assert jdca.read_chains(p_het) == (18, 14)
    r_auto = jdca.span_dca(p_het, device='cpu')
    r_exp = jdca.span_dca(Z, chains=(18, 14), device='cpu')
    assert np.array_equal(r_auto.scores, r_exp.scores) and np.array_equal(r_auto.pair_meff, r_exp.pair_meff)

    # chains_from_header=False ignores the header
    r_ign = jdca.span_dca(p_het, chains_from_header=False, device='cpu')
    r_sc = jdca.span_dca(Z, device='cpu')
    assert r_ign.pair_meff is None and np.array_equal(r_ign.scores, r_sc.scores)

    # Explicit chains overrides header with UserWarning; chains_from_header=False silences it
    with pytest.warns(UserWarning, match='overrides header'):
        r_ovr = jdca.span_dca(p_het, chains=(16, 16), device='cpu')
    assert np.array_equal(r_ovr.scores, jdca.span_dca(Z, chains=(16, 16), device='cpu').scores)
    import warnings
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        jdca.span_dca(p_het, chains=(16, 16), chains_from_header=False, device='cpu')
    assert not any(issubclass(w.category, UserWarning) for w in rec)

    # Homomer #32\t2 stays single-chain; heterotetramer #18,14\t2,2 parses (18, 14); gzipped & comment headers
    p_hom = tmp_path / 'hom.a3m'
    p_hom.write_text('#32\t2\n' + body)
    assert jdca.read_chains(p_hom) == (32,)
    assert jdca.span_dca(p_hom, device='cpu').pair_meff is None

    p_gz = tmp_path / 'het.a3m.gz'
    with gzip.open(p_gz, 'wb') as f:
        f.write(b'#18,14\t2,2\n' + body.encode())
    assert jdca.read_chains(p_gz) == (18, 14)

    p_cmt = tmp_path / 'cmt.a3m'
    p_cmt.write_text('# generated by hhblits\n' + body)
    assert jdca.read_chains(p_cmt) is None

    p_bad = tmp_path / 'bad.a3m'
    p_bad.write_text('#10,10\t1,1\n' + body)
    with pytest.raises(ValueError, match='sum to'):
        jdca.span_dca(p_bad, device='cpu')
    assert jdca.span_dca(p_bad, chains_from_header=False, device='cpu').pair_meff is None


def test_apc_rect_block_zscore_and_ranking():
    """Tukey apc_rect rank-1 nulling + conserved guard, apc_block symmetry, block_zscore gating/clipping, ranking chains."""
    rng = np.random.default_rng(191)
    # 1. Pure rank-1 CLT multiplicative background K * exp(u_i + v_j) is nulled exactly by Tukey apc_rect
    C = 0.2 + 0.8 * rng.random((20, 25))
    u = rng.normal(-2.0, 0.5, size=20)
    v = rng.normal(-2.0, 0.5, size=25)
    S_bg = np.sqrt(C) * np.exp(u[:, None] + v[None, :])
    assert np.max(np.abs(jdca.apc_rect(S_bg, C))) < 1e-12
    # Guarded conserved zero row/col & C == 0 masking
    S_bg[0, :] = 0.0
    S_bg[:, 1] = 0.0
    C[3, 4] = 0.0
    S_bg[3, 4] = 5.0
    out_r = jdca.apc_rect(S_bg, C)
    assert np.all(out_r[0, :] == 0.0) and np.all(out_r[:, 1] == 0.0) and out_r[3, 4] == 0.0

    # 2. apc_block combines apc_sqrt on diagonals + apc_rect symmetrically on off-diagonals
    A = rng.random((30, 30)); S = 0.5 * (A + A.T); np.fill_diagonal(S, 0.0)
    C2 = 0.5 * (rng.random((30, 30)) + 0.5); C2 = 0.5 * (C2 + C2.T); np.fill_diagonal(C2, 0.0)
    B = jdca.apc_block(S, C2, (12, 18))
    assert np.allclose(B, B.T) and np.all(np.diag(B) == 0.0)
    assert np.allclose(B[:12, :12], jdca.apc_sqrt(S[:12, :12], C2[:12, :12]))
    assert np.allclose(B[:12, 12:], jdca.apc_rect(S[:12, 12:], C2[:12, 12:]))

    # 3. block_zscore: K=1 monomer standardization, K=2 null gate rejects noise & low meff, passes strong signal, clips inter
    S_blk = rng.normal(0.0, 0.02, size=(50, 50))
    S_blk = 0.5 * (S_blk + S_blk.T)
    np.fill_diagonal(S_blk, 0.0)
    Z_noise, g_noise = jdca.block_zscore(S_blk, chains=(25, 25), pair_meff=np.full((2, 2), 50.0), return_gate=True)
    assert g_noise[0, 1] == 0.0 and np.all(Z_noise[:25, 25:] == 0.0)
    assert g_noise[0, 0] == 1.0 and np.any(Z_noise[:25, :25] != 0.0)
    S_sig = S_blk.copy()
    for p, q in ((3, 28), (4, 29), (5, 30)):
        S_sig[p, q] = S_sig[q, p] = 0.5
    Z_sig, g_sig = jdca.block_zscore(S_sig, chains=(25, 25), pair_meff=np.full((2, 2), 50.0), clip=(-2.0, 5.0), return_gate=True)
    assert g_sig[0, 1] == 1.0 and Z_sig[3, 28] == pytest.approx(5.0) and Z_sig[:25, 25:].min() >= -2.0
    Z_low, g_low = jdca.block_zscore(S_sig, chains=(25, 25), pair_meff=np.array([[50.0, 1.5], [1.5, 50.0]]), return_gate=True)
    assert g_low[0, 1] == 0.0 and np.all(Z_low[:25, 25:] == 0.0)

    # 4. ranking(..., chains=...) applies min_separation intra-chain only
    S_rk = np.zeros((20, 20))
    S_rk[9, 10] = S_rk[10, 9] = 10.0   # inter-chain boundary pair (|i-j|=1)
    S_rk[8, 9] = S_rk[9, 8] = 9.0      # intra-chain adjacent pair (|i-j|=1)
    S_rk[0, 6] = S_rk[6, 0] = 5.0      # intra-chain sep=6 pair
    i_sc, j_sc, _ = jdca.ranking(S_rk, min_separation=5)
    assert (9, 10) not in set(zip(i_sc, j_sc)) and (0, 6) in set(zip(i_sc, j_sc))
    i_mc, j_mc, s_mc = jdca.ranking(S_rk, min_separation=5, chains=(10, 10))
    assert (i_mc[0], j_mc[0]) == (9, 10) and s_mc[0] == 10.0
    assert (8, 9) not in set(zip(i_mc, j_mc)) and (0, 6) in set(zip(i_mc, j_mc))


def test_burial_surface_reweight_interface_posteriors_and_robust_gate():
    """Pure-DCA burial_proxy, surface_reweight, interface_posteriors, and block_zscore paralog/1-col-spike guard."""
    rng = np.random.default_rng(203)
    LA, LB, LC = 80, 80, 70
    chains = (LA, LB, LC)
    Ltot = sum(chains)
    S = rng.normal(0.0, 0.01, size=(Ltot, Ltot))
    S = 0.5 * (S + S.T)
    np.fill_diagonal(S, 0.0)

    # Plant folded domain core in chain A (residues 0..24 with strong long-range intra-chain contacts |i-j| >= 6);
    # leave chain B purely unfolded/noisy (with only local helix band |i-j| <= 4) to test fold_snr IDP gating!
    for i in range(25):
        for j in range(i + 6, 32):
            S[i, j] = S[j, i] = 0.30
    for i in range(LB - 4):
        for d_loc in (1, 2, 3, 4):
            S[LA + i, LA + i + d_loc] = S[LA + i + d_loc, LA + i] = 0.35
    # Shallow column confidence check: make residue 0 shallow (col_meff=1.0), rest deep (50.0)
    col_meff = np.full(Ltot, 50.0)
    col_meff[0] = 1.0

    # 1. burial_proxy: buried core >> exposed surface; shallow column & unfolded/local-helix-only chain B stay 0
    bp = jdca.burial_proxy(S, chains=chains, col_meff=col_meff)
    assert isinstance(bp, jdca.BurialProxy)
    assert bp.h_intra.shape == bp.burial.shape == bp.z_intra.shape == (Ltot,)
    assert bp.fold_snr.shape == (3,)
    assert np.all((bp.burial >= 0.0) & (bp.burial <= 1.0))
    assert bp.fold_snr[0] > 1.7 and bp.fold_snr[1] < 0.7           # folded chain A vs local-helix-only IDP chain B
    assert np.all(bp.burial[LA:LA + LB] == 0.0)                    # unfolded chain B stays neutral even at col_meff=50
    assert bp.burial[0] == 0.0                                     # shallow col_meff <= 2.0 stays neutral
    assert bp.burial[1:24].mean() > 0.70                           # buried core high
    assert bp.burial[45:LA].mean() < 0.45                          # exposed tail lower
    assert bp.h_intra[1:24].mean() > 5.0 * max(bp.h_intra[45:LA].mean(), 1e-4)
    # Single-chain call matches chain A slice identically
    bp_a = jdca.burial_proxy(S[:LA, :LA], col_meff=col_meff[:LA])
    assert np.allclose(bp_a.burial, bp.burial[:LA]) and np.isclose(bp_a.fold_snr[0], bp.fold_snr[0])

    # 2. surface_reweight: preserves intra-chain blocks bit-exact, symmetric, downweights buried inter-chain endpoints
    S_rw = jdca.surface_reweight(S, chains=chains, col_meff=col_meff, strength=0.25)
    assert np.allclose(S_rw, S_rw.T)
    assert np.array_equal(S_rw[:LA, :LA], S[:LA, :LA])
    assert np.array_equal(S_rw[LA:LA + LB, LA:LA + LB], S[LA:LA + LB, LA:LA + LB])
    assert np.array_equal(jdca.surface_reweight(S, chains=chains, strength=0.0), S)
    assert np.array_equal(jdca.surface_reweight(S[:LA, :LA], chains=(LA,)), S[:LA, :LA])
    # A core residue (i=2) vs surface residue (i=55) with equal raw inter-chain coupling
    S_eq = S.copy()
    S_eq[2, LA + 15] = S_eq[LA + 15, 2] = 0.20
    S_eq[55, LA + 15] = S_eq[LA + 15, 55] = 0.20
    S_eq_rw = jdca.surface_reweight(S_eq, chains=chains, col_meff=col_meff, strength=0.25)
    assert S_eq_rw[55, LA + 15] > S_eq_rw[2, LA + 15]

    # 3. Build 3-chain stress matrix:
    #    - Block (0, 2): TRUE localized interface (5 distinct residue pairs at 0.35 on surface residues 50..54)
    #    - Block (0, 1): PARALOG DIAGONAL self-hit artifact (every i=0..79 paired with j=i at 0.25!)
    #    - Block (1, 2): 1-COLUMN HUB SPIKE artifact (single col i=10 on chain 1 hits 8 cols on chain 2 at 0.40!)
    S_st = S.copy()
    for d_i in range(5):
        ia, ic = 50 + d_i, LA + LB + 5 + d_i
        S_st[ia, ic] = S_st[ic, ia] = 0.35
    for i in range(LA):
        S_st[i, LA + i] = S_st[LA + i, i] = 0.25 + 0.05 * ((i % 5) / 4.0)
    for jc in range(8):
        S_st[LA + 10, LA + LB + jc * 8] = S_st[LA + LB + jc * 8, LA + 10] = 0.40

    pm = np.full((3, 3), 50.0)

    # block_zscore: legacy robust_gate=False gets fooled on BOTH paralog (0,1) and 1-col spike (1,2)!
    _, g_leg = jdca.block_zscore(S_st, chains=chains, pair_meff=pm, robust_gate=False, return_gate=True)
    assert g_leg[0, 2] == 1.0 and g_leg[0, 1] == 1.0 and g_leg[1, 2] == 1.0

    # block_zscore: default robust_gate=True passes TRUE interface (0,2) and REJECTS paralog (0,1) & 1-col spike (1,2)!
    Z_rob, g_rob = jdca.block_zscore(S_st, chains=chains, pair_meff=pm, return_gate=True)
    assert g_rob[0, 2] == 1.0
    assert g_rob[0, 1] == 0.0 and np.all(Z_rob[:LA, LA:LA + LB] == 0.0)
    assert g_rob[1, 2] == 0.0 and np.all(Z_rob[LA:LA + LB, LA + LB:] == 0.0)

    # 4. interface_posteriors: calibrated pair_prob & 1D Noisy-OR residue_prob isolate true interface (0, 2)
    ip = jdca.interface_posteriors(S_st, chains=chains, pair_meff=pm, col_meff=col_meff)
    assert isinstance(ip, jdca.InterfacePosteriors)
    assert ip.pair_prob.shape == ip.ppi_score.shape == ip.tail_excess.shape == (3, 3)
    assert ip.residue_prob.shape == (Ltot,)
    assert np.allclose(ip.pair_prob, ip.pair_prob.T) and np.all(np.diag(ip.pair_prob) == 0.0)
    assert np.all((ip.pair_prob >= 0.0) & (ip.pair_prob <= 1.0))
    assert np.all((ip.residue_prob >= 0.0) & (ip.residue_prob <= 1.0))
    # True interface (0, 2) has high posterior; paralog (0, 1) and 1-col spike (1, 2) are suppressed!
    assert ip.pair_prob[0, 2] > 0.85
    assert ip.pair_prob[0, 1] < 0.05
    assert ip.pair_prob[1, 2] < 0.05
    # Hotspot residues (50..54 on chain 0, 5..9 on chain 2) stand out cleanly over non-interface background
    assert ip.residue_prob[50:55].mean() > 0.50 and ip.residue_prob[50:55].mean() > 5.0 * ip.residue_prob[0:15].mean()
    assert ip.residue_prob[LA + LB + 5:LA + LB + 10].mean() > 0.50
    # Chain 1 has no true interface -> near-zero residue_prob
    assert ip.residue_prob[LA:LA + LB].max() < 0.05

    # Low pair_meff (< 2.0) zeros out pair_prob & ppi_score; K=1 returns clean zeros
    ip_low = jdca.interface_posteriors(S_st, chains=chains, pair_meff=np.full((3, 3), 1.0))
    assert np.all(ip_low.pair_prob == 0.0) and np.all(ip_low.residue_prob == 0.0)
    ip_k1 = jdca.interface_posteriors(S[:LA, :LA], chains=(LA,))
    assert ip_k1.pair_prob.shape == (1, 1) and np.all(ip_k1.residue_prob == 0.0)

    # Single-chain multi-domain chimera (chains=None): cross-domain ~0.05x residual must NOT collapse MAD or inflate IDP burial
    rng_ch = np.random.default_rng(123)
    L1, L2 = 80, 220
    Lc = L1 + L2
    Ac = rng_ch.standard_normal((Lc, Lc)) * 0.0004
    Ac[:L1, :L1] = rng_ch.standard_normal((L1, L1)) * 0.015  # unfolded shallow IDP with larger noise scale
    Ac[L1:, L1:] = rng_ch.standard_normal((L2, L2)) * 0.008  # folded globular domain
    S_ch = 0.5 * (Ac + Ac.T)
    np.fill_diagonal(S_ch, 0.0)
    bp_null_ch = jdca.burial_proxy(S_ch)
    assert bp_null_ch.fold_snr[0] < 0.3 and bp_null_ch.burial.max() < 0.05
    # Add long-range tertiary core contacts ONLY among buried core residues ((i - L1) % 3 == 0) of domain 2
    for a_idx in range(0, L2, 3):
        i = L1 + a_idx
        for c in range(1, 7):
            j = L1 + (a_idx + 18 * c) % (3 * (L2 // 3))
            if abs(j - i) >= 6:
                S_ch[i, j] = S_ch[j, i] = 0.06
    bp_mix_ch = jdca.burial_proxy(S_ch)
    bp_solo2 = jdca.burial_proxy(S_ch[L1:, L1:])
    assert bp_mix_ch.burial[:L1].mean() < 0.05  # unfolded IDP domain stays neutral
    assert bp_mix_ch.burial[L1::3].mean() > 0.70 and bp_mix_ch.burial[L1 + 1::3].mean() < 0.40
    assert np.mean(np.abs(bp_mix_ch.burial[L1:] - bp_solo2.burial)) < 0.03

    # Validation checks
    with pytest.raises(ValueError, match='strength'):
        jdca.surface_reweight(S, chains=chains, strength=1.5)
    with pytest.raises(ValueError, match='surface_prior'):
        jdca.interface_posteriors(S, chains=chains, surface_prior=-0.1)
    with pytest.raises(ValueError, match='col_meff'):
        jdca.burial_proxy(S, chains=chains, col_meff=np.ones(5))


@pytest.mark.skipif('gpu' not in DEVICES, reason='needs a GPU')
def test_span_multichain_gpu_oom_fallback(monkeypatch, capsys):
    """Multichain span_dca falls back cleanly on GPU OOM (2-chain -> CPU; 3-chain -> pairwise 2-chain)."""
    from jdca import span

    def oom(*a, **k):
        raise RuntimeError('RESOURCE_EXHAUSTED: Out of memory while trying to allocate 9.99GiB.')

    # 2-chain OOM -> CPU paired core
    Z2 = _make_hybrid_2ch(50, 20, 20, 20, 18, seed=197)
    cpu2 = jdca.span_dca(Z2, chains=(20, 18), device='cpu')
    monkeypatch.setattr(span, '_paired_core_jax', oom)
    got2 = jdca.span_dca(Z2, chains=(20, 18), device='gpu')
    assert np.max(np.abs(got2.scores - cpu2.scores)) < 1e-4
    assert 'does not fit in GPU memory' in capsys.readouterr().err

    # 3-chain OOM -> pairwise 2-chain solves
    Z3, ch3 = _make_hybrid_3ch(seed=199)
    orig = span._paired_core_jax

    def oom_3ch(Z_p, chains, *a, **k):
        if len(chains) >= 3:
            raise RuntimeError('RESOURCE_EXHAUSTED: Out of memory')
        return orig(Z_p, chains, *a, **k)

    monkeypatch.setattr(span, '_paired_core_jax', oom_3ch)
    got3 = jdca.span_dca(Z3, chains=ch3, device='gpu')
    assert np.isfinite(got3.scores).all() and got3.pair_meff.shape == (3, 3) and got3.pair_meff[0, 2] > 1.0
    assert 'falling back to pairwise 2-chain solves' in capsys.readouterr().err
