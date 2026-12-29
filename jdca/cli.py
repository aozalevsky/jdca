"""jdca ALIGNMENT [-o OUT]: contact scores of a FASTA / A3M alignment, written as 'i j score' lines (1-based, best first)."""
import argparse
import os
import sys
import time

from . import gaussdca, humphreys_dca, ranking, read_alignment, read_chains, ridge_dca, span_dca
from .gauss import MODES
from .span import _resolve_chains


def fraction_or_auto(s):
    try:
        return s if s == 'auto' else float(s)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected 'auto' or a fraction, not {s!r}") from None


def span_prior_arg(s):
    if s in ('auto', 'sqrt20', 'ln21'):
        return s
    try:
        return float(s)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected 'auto', 'sqrt20', 'ln21', or a positive float, not {s!r}") from None


def chains_arg(s):
    try:
        vals = tuple(int(tok) for tok in s.split(','))
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected comma-separated positive integers (e.g. '110,85'), not {s!r}") from None
    if not vals or any(v < 1 for v in vals):
        raise argparse.ArgumentTypeError(f"expected comma-separated positive integers (e.g. '110,85'), not {s!r}")
    return vals


def main(argv=None):
    ap = argparse.ArgumentParser(prog='jdca', description=__doc__)
    ap.add_argument('alignment')
    ap.add_argument('-o', '--out', help='output file (default: stdout)')
    ap.add_argument('--method', choices=['gauss', 'ridge', 'humphreys', 'span'], default='gauss',
                    help='GaussDCA (default), ridge DCA, Humphreys et al., or span-masked 21-state ridge DCA')
    ap.add_argument('--mode', choices=sorted(MODES), default='auto',
                    help="GaussDCA settings: 'auto' (default, GaussDCA.jl), 'adaptive', 'indep' (20-AA gap-masked), or 'span'")
    ap.add_argument('--prior', type=span_prior_arg, default='auto',
                    help="span_dca ridge prior: 'auto'/'sqrt20' (default, sqrt(20)/sqrt(W_i)), 'ln21' (ln(21)/sqrt(W_i)), or float")
    ap.add_argument('--chains', type=chains_arg, default=None,
                    help="comma-separated chain lengths for multichain span_dca (e.g. '110,85'); overrides ColabFold header")
    ap.add_argument('--no-chains-from-header', action='store_true',
                    help='ignore ColabFold #L1,L2,... multichain header in --method span (and silence override warnings)')
    ap.add_argument('--pseudocount', type=float, default=None, help="GaussDCA pseudocount (default: the mode's)")
    ap.add_argument('--theta', type=fraction_or_auto, default=None, help="reweighting threshold, a fraction or 'auto' (auto mode default)")
    ap.add_argument('--max-gap-fraction', type=float, default=None,
                    help='drop sequences with more gaps (default: 0.9 in auto mode, 1.0 in adaptive/indep/span/ridge)')
    ap.add_argument('--ridge', type=float, default=None, help='ridge constant c (default 4.07, or 5.11 with --single-ridge)')
    ap.add_argument('--single-ridge', action='store_true', help='one ridge c / sqrt(Meff) instead of c / sqrt(n_i) per column')
    ap.add_argument('--score', choices=['pc', 'fn'], default='pc', help='ridge/span score: partial correlations (default) or Frobenius norm')
    ap.add_argument('--window', type=int, default=None,
                    help='windowed DCA for very long chains: tiles of 2W+1 columns, pairs up to W apart (default: whole chain)')
    ap.add_argument('--min-separation', type=int, default=5, help='smallest intra-chain |i - j| written (default 5)')
    ap.add_argument('--device', choices=['auto', 'server', 'gpu', 'cpu'], default='auto')
    a = ap.parse_args(argv)
    if 'jax' not in sys.modules:                       # JAX not imported yet (a command, not a call)
        os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')     # XLA's informational lines on loading cached programs
        if a.device == 'cpu':
            os.environ['JAX_PLATFORMS'] = 'cpu'       # keep it off the GPU entirely
    gauss_opts = (('--mode', a.mode != 'auto'), ('--pseudocount', a.pseudocount is not None), ('--theta', a.theta is not None),
                  ('--window', a.window is not None))
    ridge_opts = (('--ridge', a.ridge is not None), ('--single-ridge', a.single_ridge), ('--score', a.score != 'pc'))
    span_only = (('--prior', a.prior != 'auto'), ('--chains', a.chains is not None),
                 ('--no-chains-from-header', a.no_chains_from_header))
    ignored = [o for o, v in {
        'gauss': ridge_opts + span_only,
        'ridge': gauss_opts + span_only,
        'humphreys': gauss_opts + ridge_opts + span_only + (('--max-gap-fraction', a.max_gap_fraction is not None),),
        'span': (('--mode', a.mode != 'auto'), ('--pseudocount', a.pseudocount is not None),
                 ('--ridge', a.ridge is not None), ('--single-ridge', a.single_ridge)),
    }[a.method] if v]
    if ignored:
        print(f'jdca: {", ".join(ignored)} do(es) not apply to --method {a.method}; ignored', file=sys.stderr)
    if a.method in ('gauss', 'span') and a.window is not None and a.window < a.min_separation:
        print(f'jdca: --window {a.window} < --min-separation {a.min_separation}: no pair can be written', file=sys.stderr)
    t = time.perf_counter()
    resolved_chains = None
    try:
        if a.method == 'gauss':
            Z = read_alignment(a.alignment, MODES[a.mode]['max_gap_fraction'] if a.max_gap_fraction is None else a.max_gap_fraction)
            r = gaussdca(Z, mode=a.mode, pseudocount=a.pseudocount, theta=a.theta, window=a.window, device=a.device)
        elif a.method == 'ridge':
            Z = read_alignment(a.alignment, 1.0 if a.max_gap_fraction is None else a.max_gap_fraction)
            r = ridge_dca(Z, c=a.ridge, column_ridge=not a.single_ridge, score=a.score, device=a.device)
        elif a.method == 'span':
            header_chains = read_chains(a.alignment)
            Z = read_alignment(a.alignment, 1.0 if a.max_gap_fraction is None else a.max_gap_fraction)
            if a.theta == 'auto':
                raise ValueError("--method span does not support --theta auto; pass a dissimilarity fraction in [0, 1]")
            resolved_chains = _resolve_chains(
                Z.shape[1], a.chains, not a.no_chains_from_header, header_chains=header_chains, source=a.alignment,
            )
            threshold = 0.8 if a.theta is None else 1.0 - float(a.theta)
            kw = dict(prior=a.prior, score=a.score, threshold=threshold, chains=resolved_chains,
                      chains_from_header=False, device=a.device)
            if a.window is not None:
                kw['win_thresh'] = 2 * int(a.window) + 1
                kw['win_half'] = int(a.window)
            r = span_dca(Z, **kw)
        else:
            Z = read_alignment(a.alignment, 1.0)
            r = humphreys_dca(Z, device=a.device)
        i, j, s = ranking(r.scores, a.min_separation, chains=resolved_chains)
        if len(i) == 0 and Z.shape[1] > a.min_separation:
            print('jdca: no pair could be scored', file=sys.stderr)
            return 1
        out = open(a.out, 'w') if a.out else sys.stdout
    except (OSError, ValueError, RuntimeError) as e:     # unreadable input, invalid settings, no GPU for --device gpu / server
        print(f'jdca: error: {e}', file=sys.stderr)
        return 1
    for x, y, v in zip(i + 1, j + 1, s):
        out.write(f'{x} {y} {v:e}\n')
    if a.out:
        out.close()
    ch_note = f" chains={','.join(str(x) for x in resolved_chains)}" if resolved_chains and len(resolved_chains) >= 2 else ''
    print(f'jdca: M={Z.shape[0]} L={Z.shape[1]}{ch_note} Meff={r.meff:.1f} theta={r.theta:.4f} in {time.perf_counter() - t:.2f} s',
          file=sys.stderr)
    return 0


if __name__ == '__main__':
    sys.exit(main())
