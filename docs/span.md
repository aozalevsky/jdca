# Multi-domain and chimera MSAs: `span_dca` and `indep_gaussdca`

Standard DCA estimators (`jdca.gaussdca`, `jdca.ridge_dca`, `jdca.humphreys_dca`) reweight sequences by full-length identity (where
gaps match gaps) and normalise the covariance with a single global alignment depth. On partial-coverage, multi-domain, or chimeric
alignments — where different regions of the query are covered by different homolog families at very different depths — that causes
two failure modes: phantom gap–gap coevolution across unaligned domains, and deep domains drowning out shallower ones.

jdca adds two overlap-aware, multi-domain / chimera-invariant estimators (both returning `IndepDCA(scores, meff, theta, col_meff)`,
with per-column effective depth `col_meff` = Wᵢ and `meff` = median Wᵢ over columns with Wᵢ ≥ 1):

* **`jdca.span_dca`** (`--method span`, or `jdca.gaussdca(..., mode='span')`) — a 21-state span-masked Perron–Frobenius
  mixture-prior ridge DCA with CLT-scaled APC (`jdca.apc_sqrt`). This is the recommended multi-domain and general-purpose add-on: it
  improves over all four whole-alignment estimators on both multi-domain and single-domain alignments while remaining invariant to
  chimeric domain depth ratios.
* **`jdca.indep_gaussdca`** (`jdca.gaussdca(..., mode='indep')`) — a 20-amino-acid gap-masked independence-prior GaussDCA with
  co-occupancy-weighted APC (`jdca.apc_coocc`), re-implemented on GPU/JAX from the `trilat` SS8 pipeline.

Neither changes the default `jdca.gaussdca` (GaussDCA.jl's estimator).

## The estimators

| | `jdca.span_dca` | `jdca.indep_gaussdca` |
|---|---|---|
| alphabet / states | 21 (20 AA + internal deletions; terminal/external overhangs masked by sequence span `[first_aa, last_aa]`) | 20 amino acids (all gap positions masked to zero residual) |
| sequence reweighting | `jdca.overlap_weights` (gaps never match gaps; overlap ≥ max(15, 0.5 min(lenₐ, lenᵦ)), identity ≥ 0.8) × local domain coverage `qₘ = min(1, lenₘ / L_dom(m))` | `jdca.overlap_weights` |
| depth normalisation | per-column local harmonic domain depth `W_dom,i` | per-column non-gap effective depth `Wᵢ`, shrinkage `αᵢ = Wᵢ / (Wᵢ + 5)` |
| regularisation | native per-column ridge `λᵢ = c / √max(Wᵢ, 1)` + per-component non-oscillatory Perron–Frobenius mixture-prior mean modes (`πᵢ = 21 λᵢ / (1 + 21 λᵢ)`). `prior='auto'` / `'sqrt20'` (default): `c = √20` (20-AA DOF); `prior='ln21'`: `c = ln 21` (21-state entropy); or any positive float | block-diagonal independence prior `Aᵢ = A₀ + pc(1 − pc) αᵢ (fᵢ − 1/21)(fᵢ − 1/21)ᵀ` (analytic rank-1 Sherman–Morrison inverse), `pc = adaptive_pseudocount(M, L)` |
| inverse | Woodbury or Cholesky in float32 (single `int8` H2D upload, fused GPU prep/frequencies, adaptive 256–2048-row Direct chunks) | Woodbury or Cholesky in float32 |
| pair score | Frobenius norm of the 20 × 20 non-gap block of partial correlations (`score='pc'`, default) or zero-sum-gauged block (`score='fn'`) | Frobenius norm of the zero-sum-gauged 20 × 20 block |
| correction | CLT-scaled least-squares APC (`jdca.apc_sqrt(S, C_span)`), scaling null background by `√C_span,ij` | co-occupancy-weighted APC (`jdca.apc_coocc(S, C_occ)`) |
| long chains | connected-component split (`L > 800`, `C_raw ≥ 0.005`), overlapping windows (`L > 1,200`, `win_half = 500`), GPU OOM → CPU fallback | same |

### Why `prior='auto'` defaults to `sqrt20` (and when to use `ln21`)

In `span_dca`, the ridge scale `c / √Wᵢ` is length-independent (in folded 3D proteins each residue has O(1) spatial contacts rather
than O(L), so scaling with √L over-regularises 900–1,200 residue chains). Two native zero-constant scales sit at the edges of the
flat optimum:

* **`prior='auto'` / `'sqrt20'` (`c = √(Q − 1) = √20 ≈ 4.472`)**: the single-site 20-AA degree-of-freedom standard error. Slightly
  stronger on shallow MSAs, chimeric alignments, and downstream 20-AA contact/secondary-structure consumers.
* **`prior='ln21'` (`c = ln Q = ln 21 ≈ 3.045`)**: the maximum 21-state Shannon entropy in nats. Virtually tied overall and
  marginally sharper on deep alignments.

### Why `apc_sqrt` uses `√C_span`

Under independent columns, the sample covariance block over `W_span,ij` co-spanned rows has variance proportional to
`W_span,ij / (W_dom,i W_dom,j)`, so the null Frobenius norm scales as `√C_span,ij` rather than `C_span,ij`. Least-squares APC with
kernel `K_ij = √C_span,ij` (`K_ij² = C_span,ij`) agrees with classical off-diagonal APC when `C_span = 1` off-diagonal (up to
`O(1/L)` self-exclusion in the local row mean), decouples disjoint domains exactly when `C_span = 0`, and avoids inverting high- vs
partial-co-occupancy background scores on multi-domain alignments.

## Contact metrics on the seven AlphaFold DB targets

Same targets, truth (Cβ–Cβ < 8 Å, pLDDT ≥ 70, |i − j| ≥ 6), and 19 metrics as [comparison.md](comparison.md) (`bench/out/metrics.json`,
default arguments for every method; `P29474` at L = 1,203 uses overlapping windows in `span_dca` and `indep_gaussdca` with the same
AP = 0.224 as the whole-chain solve). Means over the seven targets, best in bold (lowest for redundancy):

| metric | top | GaussDCA | adaptive | Humphreys et al. | ridge | `indep_gaussdca` | `span_dca` (`auto` / `sqrt20`) | `span_dca` (`ln21`) |
|---|---|---|---|---|---|---|---|---|
| precision | L/5 | 0.553 | 0.566 | 0.562 | 0.568 | 0.510 | **0.668** | 0.667 |
| precision | L/2 | 0.434 | 0.423 | 0.415 | 0.431 | 0.386 | **0.527** | 0.526 |
| precision | L | 0.340 | 0.331 | 0.329 | 0.335 | 0.309 | **0.415** | 0.413 |
| long-range | L/5 | 0.520 | 0.520 | 0.513 | 0.504 | 0.503 | 0.596 | **0.605** |
| long-range | L/2 | 0.381 | 0.390 | 0.383 | 0.377 | 0.379 | **0.463** | 0.462 |
| long-range | L | 0.294 | 0.300 | 0.296 | 0.298 | 0.283 | 0.348 | **0.354** |
| tolerant | L/5 | 0.658 | 0.662 | 0.661 | 0.664 | 0.616 | **0.777** | 0.776 |
| tolerant | L/2 | 0.552 | 0.541 | 0.529 | 0.547 | 0.517 | **0.662** | 0.660 |
| tolerant | L | 0.462 | 0.458 | 0.455 | 0.465 | 0.450 | **0.572** | 0.571 |
| patch recall | L/5 | 0.155 | 0.166 | 0.164 | 0.161 | 0.148 | **0.176** | **0.176** |
| patch recall | L/2 | 0.270 | 0.261 | 0.265 | 0.270 | 0.226 | **0.295** | 0.292 |
| patch recall | L | 0.352 | 0.346 | 0.351 | 0.351 | 0.311 | **0.389** | 0.387 |
| SSE-pair | L/5 | **0.294** | 0.279 | 0.291 | 0.286 | 0.251 | 0.285 | 0.291 |
| SSE-pair | L/2 | 0.430 | 0.428 | 0.422 | 0.421 | 0.355 | **0.437** | **0.437** |
| SSE-pair | L | 0.522 | 0.510 | 0.502 | 0.523 | 0.434 | **0.545** | 0.544 |
| redundancy | L/5 | 1.399 | **1.361** | 1.370 | 1.403 | 1.420 | 1.637 | 1.633 |
| redundancy | L/2 | 1.578 | 1.578 | **1.530** | 1.593 | 1.716 | 1.930 | 1.932 |
| redundancy | L | 1.863 | 1.856 | **1.816** | 1.859 | 1.988 | 2.227 | 2.236 |
| average precision | | 0.181 | 0.181 | 0.179 | 0.184 | 0.165 | 0.223 | **0.225** |

Per-target average precision on the seven entries (`span_dca` improves over Humphreys et al. on all 7):

| target | L | M | GaussDCA | adaptive | Humphreys et al. | ridge | `indep_gaussdca` | `span_dca` (`auto`) | `span_dca` (`ln21`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| P34884 | 115 | 2,548 | 0.247 | 0.244 | 0.241 | 0.239 | 0.249 | 0.256 | **0.260** |
| P0A9S1 | 382 | 17,508 | 0.457 | 0.443 | 0.447 | 0.471 | 0.413 | **0.477** | 0.476 |
| P57740 | 925 | 1,883 | 0.082 | **0.086** | 0.079 | **0.086** | 0.039 | 0.083 | 0.082 |
| P49588 | 968 | 17,536 | 0.221 | 0.234 | 0.232 | 0.242 | 0.196 | 0.251 | **0.258** |
| P53396 | 1,101 | 15,581 | 0.087 | 0.084 | 0.075 | 0.075 | 0.069 | 0.155 | **0.158** |
| P29474 | 1,203 | 16,793 | 0.116 | 0.123 | 0.121 | 0.114 | 0.120 | **0.224** | **0.224** |
| P17301 | 1,181 | 17,216 | 0.059 | 0.056 | 0.056 | 0.061 | 0.066 | **0.117** | 0.114 |

Redundancy is higher for `span_dca` because `precision@L` is +0.086 higher (more true contacts land inside the same structural
patches), while both distinct `patch recall@L` (+0.037) and `SSE-pair@L` (+0.043) also increase.

## Held-out AFDB targets and chimeras

To check that the gains are not specific to the seven entries above, `span_dca` was evaluated on 45 additional stratified AlphaFold
DB v6 targets (L = 75–968, M = 39–19,744 across shallow/mid/deep and short/medium/long bins; 52 targets combined) and on four real
61–85:1 chimeras built by stitching deep `P0A9S1` (M = 17,508) onto shallow held-out domains (M = 205–287) with one shared query
sequence:

| benchmark | GaussDCA | adaptive | Humphreys et al. | ridge | `span_dca` (`auto`) | `span_dca` (`ln21`) |
|---|---:|---:|---:|---:|---:|---:|
| 52 AFDB targets, mean AP | 0.145 | 0.140 | 0.140 | 0.148 | **0.162** | **0.162** |
| 45 held-out AFDB targets, mean AP | 0.139 | 0.134 | 0.134 | 0.143 | **0.152** | **0.152** |
| Shallow (`M < 300`, n = 11), mean AP | 0.048 | **0.052** | 0.046 | 0.044 | 0.051 | 0.050 |
| Very long (`L ≥ 900`, n = 6), mean AP | 0.102 | 0.103 | 0.099 | 0.102 | 0.152 | **0.153** |
| Real 61–85:1 chimeras (alone → in chimera AP) | 0.053 → 0.041 | 0.060 → 0.044 | 0.051 → 0.042 | 0.050 → 0.045 | **0.064 → 0.064** | 0.060 → 0.060 |

Across all 52 targets, `span_dca(prior='auto')` wins on AP against `gaussdca` 41–11, `adaptive` 39–13, `humphreys` 45–7, and
`ridge` 40–12 (`ln21`: 39–13, 40–12, 46–6, 44–8).

## Time and CPU/GPU parity

Measured on an NVIDIA L40 GPU (JAX 0.11.2, warm batch median of 3 runs) against 8 CPU cores (`OMP_NUM_THREADS=8`) on four real
ColabFold lab chimeras and two multi-domain CASP12 chains:

| case | M | L | `span_dca` CPU (8c) | `span_dca` GPU (warm) | speedup | rel \|ΔS\| (GPU vs CPU) | `indep_gaussdca` GPU (warm) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `p53TAD_sfGFP` | 485 | 360 | 1.07 s | **0.104 s** | 10.3× | 3.1e-6 | 0.007 s |
| `T4L_sfGFP` | 1,331 | 430 | 0.79 s | **0.056 s** | 14.0× | 3.5e-7 | 0.017 s |
| `REAL_8SBU` | 3,179 | 618 | 2.64 s | **0.121 s** | 21.9× | 2.4e-6 | 0.050 s |
| `Ubq_sfGFP` | 10,143 | 337 | 3.03 s | **0.226 s** | 13.4× | 1.2e-5 | 0.079 s |
| `CASP12 5uvn_A` | 10,052 | 455 | 5.42 s | **0.335 s** | 16.2× | 4.0e-5 | 0.158 s |
| `CASP12 5mqp_A` | 14,696 | 624 | 12.87 s | **0.651 s** | 19.8× | 1.6e-5 | 0.275 s |

On synthetic long chains (L = 2,500–4,000, multi-domain disconnected or single-domain windowed), `indep_gaussdca` runs in 0.12–0.33 s
warm on the L40 (23–32× vs 8 CPU cores) with peak VRAM 192–393 MB; `span_dca` uses the same connected-component split and windowed
fallback.

## Multi-chain complexes (`span_dca(..., chains=...)`)

On ColabFold-style hybrid multi-chain MSAs (`[paired; unpaired_A; unpaired_B; ...]`) or paired complex MSAs (`K ≥ 2` chains),
single-chain DCA suffers from cross-chain mixture-prior conservation leaks (even on shuffled alignments), cross-block APC
over-subtraction, and unpaired-row dilution of `C_AB`. Passing `chains=(L_1, ..., L_K)` — or reading a ColabFold `.a3m` file with a
`#L1,L2,...\tC1,C2,...` header (`chains_from_header=True`, default; homomers `#L\t2` stay single-chain) — switches `span_dca` to a
2-Tier Anderson-MLE decomposition with zero extra hyperparameters:

1. **Tier 1 (intra-chain diagonal blocks `(k, k)`)**: runs exact single-chain `span_dca` on all rows covering chain `k`
   (paired + unpaired), preserving 100% monomeric depth and accuracy (`K = 1` is bit-exact to `chains=None`).
2. **Tier 2 (inter-chain off-diagonal blocks `(a, b)`)**: splits chains into connected components of the co-presence graph
   (edge iff ≥ 2 rows cover both chains `a` and `b`; pairs with < 2 co-present rows receive exact `0.0`, preventing collider fill-in).
   On each component's paired rows (`≥ 2` chains present):
   * per-chain span masking (`_span_mask`) and per-chain local coverage weights `q_{m,k}`;
   * superset-aware `overlap_counts` per unique boolean chain-occupancy pattern (supports arbitrary `K`);
   * per-pattern residual centering `f^(p)` (eliminates rank-1 clade shift across partial `K ≥ 3` pairing patterns);
   * **zero mean-mode prior (`R_mean = 0`)**: eliminates cross-chain conservation leaks on independent/shuffled alignments and
     improves inter-chain AP on both operon and noisy taxonomic MSAs;
   * **guarded 3-pass Tukey (1977) L1 median-polish rectangular APC** (`jdca.apc_rect` / `jdca.apc_block`) on
     `log(S_ij / √C_span,ij)`, resistant to sparse interface hubs and guarded against 100%-conserved zero rows/columns and
     `C_span ≤ 1e-6`;
   * **no 1D sequence windowing across chains**: paired components solve directly on GPU/CPU Woodbury or Cholesky (falling back to
     pairwise 2-chain paired solves only if a `K ≥ 3` Direct component exceeds `win_thresh` or GPU memory).

`span_dca` returns `SpanDCA`, a 4-tuple subclass of `IndepDCA` (`scores, meff, theta, col_meff`) carrying `.pair_meff`: `None` for
single-chain `chains=None`, or a symmetric `(K, K)` float64 matrix whose diagonal holds each chain's median intra-chain `col_meff`
and off-diagonals hold the median paired co-occupancy depth of interface `(a, b)` (`0.0` when `< 2` co-present rows).

### Helpers for multi-chain consumers

* `jdca.read_chains(path)`: parses ColabFold `#L1,L2,...[\tC1,C2,...]` unique-entity lengths (ignoring copy cardinalities).
* `jdca.apc_rect(S_ab, C_ab)` and `jdca.apc_block(S, C, chains)`: guarded Tukey L1 rectangular APC and block-aware APC.
* `jdca.block_zscore(S, chains=None, pair_meff=None, min_sep=6, meff_min=5.7, null_gate=True, null_margin=2.0, robust_gate=True, clip=None, return_gate=False)`:
  standardizes intra-chain blocks on `|i − j| ≥ min_sep` and inter-chain blocks on active non-zero entries (`std`-scale), gating
  each inter-chain block by paired depth (`pair_meff[a, b]`) and, when `null_gate=True` and `robust_gate=True` (default since
  `0.2.3`), a breakdown-point-1 joint gate combining bipartite-matched ranks #2–#3 excess
  `clip((z_bip23 − (√(2 ln N_act) + 1)) / null_margin, 0, 1)` with trimmed row-peak MAD localization
  `clip((T_trim_min − 2.8) / 1.5, 0, 1)`. Across 163 negative/artifact controls (60 non-contacting `4HEA` operon pairs, 45
  shuffled MSAs, 45 synthetic `+25σ` 1-column hub spikes, and 13 zero-signal/Ab–Ag/paralog-diagonal blocks), `robust_gate=True`
  cuts false positives (`gate ≥ 0.25`) from 49.7% to **0.0%** (including automatically zeroing paralogous diagonal self-hits
  like `2D1P_0-1` and `1VFB_0-1` without reading `.a3m` headers). Pass `robust_gate=False` for the legacy `0.2.1` top-3 gate.
* `jdca.burial_proxy(scores, chains=None, col_meff=None, min_sep=6, topk=4)` and
  `jdca.surface_reweight(scores, chains, col_meff=None, strength=0.25, min_sep=6, topk=4)`:
  100% pure-DCA intra-chain burial estimator returning `BurialProxy(h_intra, burial, z_intra, fold_snr)` — `h_intra[i]` = mean
  of top-`topk` long-range intra-chain couplings `|j − i| ≥ min_sep` (Spearman `+0.42..+0.51` with crystal 3D burial across 220
  chains), length-invariant chain fold-emergence score `fold_snr[k] = p75_i((h_intra[i] − med_j)/MAD_j − √(2 ln(max(L_k, 8)/2.5)))`
  (1.0000 ROC-AUC separating folded domains — `[+1.74, +10.15]` deep, `+0.82` shallow MDM2 — from unfolded IDPs / single-helix
  tails `[-0.56, +0.66]`), and
  confidence-weighted smooth `burial[i] = fold_conf[i] · conf[i] · σ(z_intra[i] − 0.5) ∈ [0, 1]` that stays neutral (`0`) on
  unfolded IDPs, single-helix tails, and unconverged shallow/clonal chains (`mean IDP burial: 0.436 → 0.168`), and automatically
  isolates disconnected single-chain multi-domain / chimeric blocks purely from the negative-half first-difference dispersion of
  `scores` (preventing cross-domain MAD collapse or cross-domain burial inflation even when `chains=None`).
  `surface_reweight` applies `w_i = 1 − strength · burial[i]` multiplicatively to inter-chain blocks only (leaving intra-chain
  blocks untouched). Always run PPI gating (`block_zscore` / `interface_posteriors`) on unmodified APC scores *before*
  `surface_reweight`.
* `jdca.interface_posteriors(scores, chains, pair_meff=None, col_meff=None, min_sep=6, meff_min=5.7, surface_prior=0.25)`:
  returns `InterfacePosteriors(pair_prob, residue_prob, ppi_score, tail_excess)` — calibrated Bayesian chain-pair interaction
  posterior (with `K`-aware sparsity prior `p0 = min(0.5, 2 / max(1, K − 1))`, chain-level MAD floor, and breakdown-point-1
  paralog/spike immunity), continuous unclipped `ppi_score = 0.5 · z_bip3 + T_sym`, and 1D Noisy-OR per-residue interface hotspot
  posterior modulated by the intra-chain burial prior.
* `jdca.ranking(scores, min_separation=5, chains=None)`: when `chains` is given, applies `min_separation` only intra-chain so
  inter-chain contacts near chain boundaries are preserved (also wired into `jdca --method span --chains ...`).

> **Note on homologous/paralogous chain pairs**: on paralogous heteromers (e.g. SmD1–SmD2, IgV Light–Heavy, `2D1P` TusB–TusC),
> ColabFold `pairgreedy` can emit overlapping self-hits (the same UniRef sequence aligned to both chains) that produce artificial
> diagonal inter-chain couplings. Because those self-hits light up 50–100% of residues along the chain, they inflate the 1D
> row-peak MAD by 5–15× and are automatically flagged/zeroed by `block_zscore(..., robust_gate=True)` and `interface_posteriors`.

### Multi-chain contact benchmarks (110 real interfaces + 58 shuffled controls)

Evaluated across Sergey Ovchinnikov's 2014 *eLife* (32 complexes), 2026 *Cell* `MSA_Pairformer` operon (`msas/`, 30) and noisy
taxonomic (`unpaired_msas/`, 30) suites, and 18 ColabFold hybrid heteromer interfaces (all-copies biological-unit Cβ–Cβ < 8 Å):

| method | Sergey 2014 (32) | Sergey 2026 operon (30) | Sergey 2026 `unpaired_msas` (30) | ColabFold hybrid (18) | 4-suite mean AP | 58 shuffled P@10 |
|---|---:|---:|---:|---:|---:|---:|
| `gaussdca(mode='adaptive')` | 0.0796 | 0.0798 | 0.1090 | 0.0861 | 0.0886 | 3.62% |
| `humphreys_dca` | 0.0810 | 0.0827 | 0.1142 | 0.0838 | 0.0904 | **0.34%** |
| `span_dca` single-chain (`0.2.0`) | 0.0787 | 0.0765 | 0.1149 | 0.0921 | 0.0905 | 3.28% |
| **`span_dca(..., chains=...)` (`pc`, default)** | 0.0747 | 0.0784 | **0.1336** | **0.0943** | **0.0953** | 0.52% |
| **`span_dca(..., chains=..., score='fn')`** | **0.0796** | **0.0837** | 0.1273 | 0.0909 | **0.0953** | 0.52% |

On `unpaired_msas`, `span_dca(..., chains=...)` improves +17.0% relative AP over Humphreys et al. (22W–0T–8L) and 14W–1T–3L on
ColabFold hybrid MSAs.

### Pure-DCA post-processing (`surface_reweight`, `interface_posteriors`, `robust_gate`)

Applying `jdca.surface_reweight(r.scores, chains, r.col_meff, strength=0.25)` after `span_dca` (purely from intra-chain diagonal
blocks, zero 3D structure input) improves inter-chain contact AP and P@10 across all **5 real suites** (**104W–18T–25L** across
147 contacting interfaces, $p \approx 1.6 \times 10^{-12}$) with zero shuffled false-positive inflation (45 shuffled P@10: 0.44% →
0.44%):

| suite | N | `span_dca` AP (P@10) | `+ surface_reweight` AP (P@10) | W–T–L |
|---|---:|---:|---:|---:|
| Sergey 2014 (`pdb_bench`) | 31 | 0.0747 (42.6%) | **0.0800** (**46.5%**) | 23W–3T–6L |
| Sergey 2026 operon | 30 | 0.0785 (40.3%) | **0.0816** (40.3%) | 20W–3T–7L |
| Sergey 2026 `unpaired_msas` | 30 | 0.1336 (53.0%) | **0.1387** (53.0%) | **27W–1T–2L** |
| `4HEA` Complex I (14 chains) | 31 | 0.0426 (23.5%) | **0.0443** (**25.5%**) | 21W–5T–5L |
| ColabFold heteromer + IDP panel | 24 | 0.0722 (25.8%) | **0.0746** (**26.7%**) | 13W–6T–5L |
| **5-suite mean** | **147** | 0.0803 (37.1%) | **0.0838** (**38.4%**) | **104W–18T–25L** |

On `4HEA` Complex I PPI screening (91 pairs: 31 contacting vs 60 non-contacting in the same bacterial operon), `ppi_score` from
`jdca.interface_posteriors` reaches **0.8317 ROC-AUC** (0.8187 AP), improving over `block_zscore` `z2d_ex` (0.8118), Baker `smax`
(0.7629), and Humphreys et al. (0.747). On 14-subunit holoenzyme residue hotspot prediction, Bayesian Noisy-OR + burial prior
improves over raw `max_b S_ib` (AP 0.5547 → **0.5746**, ROC-AUC 0.6129 → **0.6240**), and beats raw row-peak MAD-Z on all 3
Sergey suites (`+0.011..+0.018` ROC-AUC).

### Multi-chain GPU speed & CPU / float64 parity

Measured on an NVIDIA L40 GPU (JAX 0.11.2, warm median of 5 runs in `0.2.2`) against 8 CPU cores (`OMP_NUM_THREADS=8`) and
against `0.2.1` on the same GPU:

| complex | M (M_pair) | L | chains | CPU (8c) | GPU `0.2.1` | GPU `0.2.2` | vs CPU (`0.2.1`) | max \|ΔS\| (GPU vs CPU) | `block_zscore` gates (`0.2.3`) |
|---|---:|---:|---|---:|---:|---:|---:|---:|---|
| `1UB4_MazFE` | 11,594 (2,740) | 195 | `(110, 85)` | 1.73 s | 0.133 s | **0.048 s** | 36.0× (2.76×) | 3.41e-6 (`ref64: 3.41e-6`) | `[0.49]` |
| `1FM0_MoaDE` | 21,426 (11,140) | 231 | `(81, 150)` | 6.81 s | 0.437 s | **0.261 s** | 26.1× (1.68×) | 1.38e-5 (`ref64: 1.38e-5`) | `[1.00]` |
| `1EFP_ETF` | 43,545 (27,947) | 559 | `(307, 252)` | 82.84 s | 2.030 s | **0.899 s** | 92.1× (2.26×) | 1.75e-5 | `[1.00]` |
| `2D1P_TusBCD` | 11,700 (4,736) | 354 | `(140, 119, 95)` | 3.98 s | 0.362 s | **0.169 s** | 23.6× (2.14×) | 6.61e-6 | `[0.00*, 1.00, 1.00]` |
| `1RHZ_SecYEG` | 7,396 (1,818) | 563 | `(436, 74, 53)` | 4.21 s | 0.262 s | **0.184 s** | 22.9× (1.42×) | 2.41e-6 | `[0.00, 0.00, 0.00]` |
| `1VFB_AbAg` | 22,854 (1,245) | 352 | `(107, 116, 129)` | 2.91 s | 0.161 s | **0.099 s** | 29.5× (1.63×) | 9.29e-6 | `[0.00*, 0.00, 0.00]` |
| `1BXR_A_B` | 1,004 (1,004) | 1,452 | `(1073, 379)` | 8.98 s | 0.466 s | **0.217 s** | 41.3× (2.15×) | 5.88e-7 | `[1.00]` |

*\*On `2D1P_TusBCD` `(0, 1)` and `1VFB_AbAg` `(0, 1)`, ColabFold `pairgreedy` emitted paralogous diagonal self-hits (`0%` top-10
true contacts); `block_zscore(..., robust_gate=True)` automatically zeros both blocks (legacy `robust_gate=False` gave `1.00`).*

Single-chain `span_dca` benefits from the same plain-JAX pipeline (`0.2.1 → 0.2.2` warm on L40: `1UB4_chA` 139.2 → 98.0 ms,
1.42×; `1EFP_chA` 455.9 → 210.5 ms, 2.17×; `1BXR_chA` 203.5 → 80.3 ms, 2.53×; all `max|ΔS| ≤ 1.66e-5` vs CPU): single `int8`
H2D upload across `overlap_counts`, prep, and solve; fused GPU coverage/span/frequency/harmonic-depth kernels; vectorized `K`-chain
Tier-2 kernels; GPU `eigh` for `L ≥ 192`; inter-chain tile skipping in `_tile_scores`; adaptive up-to-2048-row Direct Gram chunks;
and C-vectorized `apc_rect` median polish.

On `1BXR_A_B` (`L = 1,452 > 1,200`), non-windowed Woodbury preserves inter-chain contacts at `|i − j| > 500` in 0.22 s warm on
the L40. GPU Woodbury vs Direct route parity is `5.03e-6` (`1UB4_MazFE`) and `5.91e-6` (`2D1P_TusBCD`).
