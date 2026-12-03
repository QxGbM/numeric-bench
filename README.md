# What this library does

This library contains some examples for using Hyacin for computing low-rank approximation

# Authors
Qianxiang Ma, RIKEN R-CCS. ma@rio.scrc.iir.isct.ac.jp / qianxiang.ma@riken.jp

Codex, OpenAI — The BEST AI coding assistant.

# Matrix generation

Benchmarks that generate a matrix accept `kernel=Helmholtz` (default) or
`kernel=Gauss`. The first letter selects the kernel, so `kernel=H`,
`kernel=G`, and `kernel=Gaussian` are also valid. Helmholtz uses
`wave_number=4` by default. At distance `d > 0` its complex entry is
`-exp(-i * wave_number * d) / d`. Real runs use its real part.
Gaussian uses `exp(-d^2 / (2*l^2))` with `length_scale=0.5` by default.
Its complex entries have zero imaginary part. Both kernels return 1
for coincident points.

Dense benchmark output shows `[kernel=Gauss]` or `[kernel=Helmholtz]`
immediately after the dimensions and `[kernel_time=... ms]` for the solver time.
Pass dense benchmark options as `key=value`. Unknown options and malformed
values print `Ignored parameter` and leave the current settings in effect.

The dense vendor and Hyacin benchmarks use separate row and column points.
BLR and HSS use a single set of points and their own tree geometry. The
generator accepts a distance evaluator after the leading dimension, for
example `matrix_generator<double>(M, N).generate_block(mb, nb, A, lda, evaluator)`.
Omit the evaluator to use the default Helmholtz kernel.

# Vendor benchmarks

The vendor executables support `data=D` for real FP64 (the default) and `data=Z`
for complex FP64. This selects real or complex matrix generation, storage,
BLAS operations, and solver compute types throughout the benchmark.

```
./build/xgeqp3_magma.app M=4096 N=512 eps=1e-12 data=D
./build/xgesvd_cusolver.app M=4096 N=512 eps=1e-12 data=D
./build/xgesvdr_cusolver.app M=4096 N=512 K=64 oversampling=16 piters=1 data=D
./build/xgesvj_magma_batch.app M=256 N=128 batchN=16 eps=1e-12 data=D
./build/xgersvd_kblas_batch.app M=256 N=256 K=64 batchN=16 eps=1e-12 data=D
CUDA_VISIBLE_DEVICES=0 ./build/xgevd_vendor.app M=4096 N=512 K=64 data=D
```

MAGMA accepts named arguments (`M=... N=... eps=... data=D`), matching the
other vendor benchmarks. The SYRK/HERK + EVD benchmark uses NCCL; set
`CUDA_VISIBLE_DEVICES` to the GPU list for its row-distributed run.

Vendor timings report the mean over `kernel_runs` in `benchmark_common.hpp` after a warmup.
Inputs and MAGMA pivot flags are restored before each timed factorization; input
copies are excluded from kernel time. The EVD path rebuilds the Gram matrix on
every run. Its `kernel_time` covers Gram formation, the Gram all-reduce, and the
replicated eigensolve. The projection GEMM runs separately for residual
validation. `comm` and `replicate` report the all-reduce and eigensolve
portions, respectively. Times are averaged over ranks and runs.

EVD `[flops=...]` estimates the work per run for the global problem. It covers
triangular SYRK/HERK and one full SYEVD/HEEVD.
The eigensolve model includes dense tridiagonal reduction and eigenvector
backtransformation, plus real divide-and-conquer merge work without deflation.
The reported GFlops divides the estimate by the measured `kernel_time`,
which includes communication.

GESVDR keeps `jobu=N`, `jobvt=S` for timing and reports its V-side projection
error as `err_AVVH`. An additional untimed `jobu=S`, `jobvt=S` decomposition forms
`B=U*S` with cuBLAS DGMM and reports `err_USVH = ||A-B*V^H||_F / ||A||_F`.
Both checks run for real and complex FP64.

`xgesvj_magma_batch.app` benchmarks `magma_dgesvj_batched_strided` or
`magma_zgesvj_batched_strided` on one GPU with `MagmaVec` for both U and V.
Defaults are `M=32 N=32 batchN=1024 eps=1e-12 data=D`. Both tall and wide blocks
are supported, including dimensions above 32. These MAGMA routines take
GPU-resident arrays despite having no `_gpu` suffix; they return economy-size
`M`-by-`min(M,N)` U and `N`-by-`min(M,N)` V factors. Dimensions, batch count, and
per-matrix strides must fit MAGMA's integer type. The shared generator
creates one `M`-by-`N*batchN` matrix, with consecutive groups of `N` columns
forming the batch.

Only validation uses `eps`: each block is truncated using the same reverse
cumulative squared-singular-value rule as the GESVD benchmark. `err_USVH`
reports `||B-A||_F/||A||_F` for the concatenated reconstruction
`B=[U1*S1*V1^H U2*S2*V2^H ...]`. The output includes minimum, mean, and maximum
retained rank. Timed calls compute economy-size singular vectors without truncation,
restore the input before each call, exclude copy time, and average over
`kernel_runs` using events on the MAGMA queue's CUDA stream. The driver's
internal workspace setup remains part of each timed call. Both the MAGMA return
status and every batch member's `info` are checked after each call.
The reported `flops` and GFlops use a two-sided GESVD-equivalent estimate summed
over the batch, `batchN * gesvd_both_flops(max(M,N), min(M,N), scalar_factor)`.
Actual Jacobi work depends on convergence, and this strided driver does not
expose sweep counts.

On the RTX A5000, MAGMA 2.10's default complex block-size tuning can exceed
available shared memory for some shapes, including `M=128 N=64 data=Z`.
The benchmark rejects a blocked path when its matrix/eigenvector storage alone
exceeds the GPU limit; MAGMA can otherwise print an error while returning
success and zero `info`. Complex `M=192 N=96` and `M=96 N=192` were verified on
this GPU. Other affected shapes require a change to MAGMA's tuning or use of its
expert interface with a smaller block size. The scalar `1x1` case is also rejected
because MAGMA 2.10's fused path fails an internal thread-count assertion.

`xgersvd_kblas_batch.app` profiles KBLAS GERSVD through
`kblasDsvd_full_batch_strided(..., SVD_random, ...)`. Defaults are
`M=256 N=256 K=64 batchN=16 eps=1e-12 data=D seed=0`. It uses the shared
generator for one `M`-by-`N*batchN` matrix and requests rank `K` for every block.
The installed KBLAS SVD interface supports real FP32/FP64 only. This benchmark
uses real FP64 (`data=D`). Dimensions, batch count, strides, and
per-block workspace must fit KBLAS's integer interface, with
`1 <= K <= min(M,N)` and `K<N` so the timed call
uses the randomized algorithm. KBLAS's `K=N` fallback switches to ordinary Jacobi
and failed the tall-block workspace/reconstruction checks in this installation;
this benchmark rejects that boundary.
This interface exposes neither oversampling nor power iterations.

The installed FP64 batched QR has a **1024-row limit**, independent of alignment.
With `QR_SUPPORT_LARGE` enabled, its configured maximum is
`32768 / (4 * sizeof(double)) = 1024`. GERSVD applies QR to both an `M`-by-`K`
sample and an `N`-by-`K` projection, so the benchmark rejects either `M>1024` or
`N>1024` before GPU setup. Padding the leading dimension does not bypass this
check. The public header still documents 512 rows; the
[kernel configuration](https://github.com/ecrc/kblas-gpu/blob/master/src/batch_svd/qr_kernels.cuh#L22-L36)
and [QR argument check](https://github.com/ecrc/kblas-gpu/blob/master/src/batch_svd/batch_qr.cu#L940-L944)
give the effective limit in this installation.

KBLAS returns a left basis `U` and a scaled right factor `V=A^T*U`, so the
reconstruction is `U*V^T`. Singular values must not be multiplied into these
factors again. Validation sorts the returned singular values and the
corresponding factor columns, applies the same Frobenius-tail truncation rule
as GESVD, and reports the concatenated relative residual as `err_UVT`.
For `err_energy`, validation subtracts the sum of the squared retained
singular values from each block's squared Frobenius norm and floors negative
differences at zero. It sums the discarded energies across the batch,
takes the square root, and divides by the Frobenius norm of the full input.
`eps` affects validation only, and a rank cap can prevent the requested
tolerance from being reached.

The random state and queried workspace are allocated before timing. Each timed
call uses the original rank `K`, restores the input outside the measured interval,
and runs on the KBLAS handle's CUDA stream; reported kernel time is the mean over
`kernel_runs`. KBLAS's internal input copy and factor construction remain part of
the timed full-interface call. Return codes and CUDA completion are checked.
Flops are leading-order estimates for the randomized factorization plus its
left-basis rotation and final `A^T*U`; convergence-dependent inner Jacobi work is
not counted exactly.

CMake requires the installed `kblasgpu` package and links this benchmark through
`KBLASGPU::kblasgpu`. CMake looks under `CMAKE_INSTALL_PREFIX` for KBLAS in
`lib/cmake/kblasgpu` or `lib64/cmake/kblasgpu`, for Hyacin in `lib/cmake`, and
for MAGMA via `lib/pkgconfig`. Set the prefix before configuring, for example with
`export CMAKE_INSTALL_PREFIX="$HOME/cmake_install"`, or pass
`-DCMAKE_INSTALL_PREFIX=/path/to/prefix`. Use `-Dkblasgpu_DIR=/path/to/package`
to select a separate KBLAS installation. The package supplies its CUDA, BLAS,
OpenMP, and MAGMA dependencies.

GESVD throughput for `JOBU=N, JOBVT=S` uses the right-only reference estimate.
For `m >= n`, the benchmark takes the smaller of the direct and QR-first
[Golub–Reinsch work estimates](https://icl.utk.edu/files/publications/2018/icl-utk-1341-2018.pdf#page=20).
The two-sided estimate uses `JOBU=O` or `S` and `JOBVT=S`.

| Singular vectors | Direct bidiagonalization | QR first |
| --- | --- | --- |
| Right only | `4*m*n^2 + 6*n^3` | `2*m*n^2 + (28/3)*n^3` |
| Both thin bases | `12*m*n^2 + (16/3)*n^3` | `6*m*n^2 + 16*n^3` |

The counts use real arithmetic and a fourfold factor for complex runs.
Bidiagonal QR work depends on convergence and vendor implementation.

CUDA runtime, cuBLAS, cuSOLVER, and NCCL failures report the failing call and source
location and cause a nonzero exit. Solver `info` values and MAGMA statuses are
also checked, including each timed run.

Build and run all regression checks (CUDA libraries and a working GPU are required):

```
cmake --build build -j
ctest --test-dir build --output-on-failure
```

The checks cover real/complex dispatch, residual calculations, GESVD work scaling,
library failure reporting, and GPU compression. All dependencies are required;
the build always includes the host and GPU test targets.

Hyacin's GPU projection and norm checks run with CTest, or directly through
`./build/hyacin_checks.app --gpu`.
These cover all supported storage types, FP64 promotion, padded matrices,
adjoint inputs, and projection onto nonorthogonal bases.

# Hyacin benchmarks

The Hyacin executables are `xlra_hyacin.app`, `xsvd_hyacin.app`, and
`xsvd_1drow_hyacin.app`. Use `data=D` for real FP64 or `data=Z` for complex FP64.
For example, to run the default 2048-by-2048 problem:

```
./build/xlra_hyacin.app data=D
./build/xsvd_hyacin.app data=Z
CUDA_VISIBLE_DEVICES=0,1 ./build/xsvd_1drow_hyacin.app data=D
```

The distributed SVD uses the GPUs listed in `CUDA_VISIBLE_DEVICES`.

Hyacin LRA and SVD print an estimated per-run `[flops=...]` count and effective
GFlop/s computed as `flops / (kernel_ms * 1e6)`. Kernel time is averaged over
`kernel_runs`. These are equivalent conventional algorithm work estimates;
Hyacin's quantized kernels execute a different mix of operations.

For real arithmetic, with `r` the returned rank and `k = min(M,N)`:

- LRA: `2*M*N*k - (2/3)*k^3 + r^2*(N-r)`. This counts full GEQP3 without
  forming Q, followed by a left triangular solve on `r` by `N-r` right-hand sides.
- SVD: `4*M*N*r + r^2*(4*M + 2*N)`. This uses the same leading-order estimate as
  cuSOLVER GESVDR with `jobu=N`, `jobvt=S`, no oversampling, and no power
  iterations, at the achieved rank rather than the maximum rank budget `K`.

Complex arithmetic multiplies these counts by four. The MAGMA LRA and cuSOLVER
GESVDR benchmarks share these formulas. Distributed Hyacin SVD uses global `M`
and the existing time averaged across GPUs and repetitions, including the
communication segment; its throughput is for the whole problem.

# BLR construction benchmarks

`blr_cusolver.app` and `blr_hyacin.app` build a real or complex FP64 BLR matrix from
the same distributed dense Helmholtz matrix. They compare the BLR matvec with
the blocked dense result and report construction time and storage. Both keep
diagonal tiles dense and use dense storage whenever low-rank factors would
take up at least as much space.
BLR stores factors in flat host `U` and `V` vectors indexed by tile prefixes.
Construction downloads diagonal tiles individually. Between diagonals,
each backend packs its off-diagonal factors on the GPU and downloads each
nonempty factor buffer once. Dense fallback tiles occupy only `U`. The
compressed matvec applies `U*V^H` with host BLAS, and the blocked dense
reference uses cuBLAS.

```sh
CUDA_VISIBLE_DEVICES=0,1 mpiexec -n 2 ./build/blr_hyacin.app N=2048 leaf_size=256 eps=1e-10 data=Z
```

The defaults are `N=2048`, `leaf_size=512`, `eps=1e-10`, and `data=Z`.
Use `data=D` for real FP64, which uses the real part of the Helmholtz kernel.
The positional form `N leaf_size eps` is also supported. The Hyacin benchmark
computes a right basis for each local off-diagonal tile and forms the compact
left factor as `A*V`.

`blr_rsvd.app` uses cuSOLVER GESVDR in either precision. It accepts
`K` (rank cap, default 200), `oversampling` (default 0), and `piters`
(default 0). The per-tile rank also respects the cuSOLVER sketch size limit
and the dense storage break-even point. The benchmark estimates the relative
Frobenius tail from the input norm and retained singular values. Tiles whose
estimated tail exceeds `eps` stay dense. Accepted tiles store `U*Σ` and `V`.

`blr_kblas.app` runs the KBLAS FP64 strided-batch RSVD. It defaults to
`data=D` and `eps=1e-6`, and accepts the same `K` option as `blr_rsvd.app`. Each
batch is the contiguous run of off-diagonal tiles between successive diagonal
tiles in local tile-row storage, clipped at MPI rank boundaries. The solver
works on a copy of the padded batch. The original tiles supply the dense
fallback when the same Frobenius energy test rejects a tile. KBLAS returns
`U` and `A^T*U`, so the factors are stored without another scaling pass.
Both `leaf_size` and the actual tile dimensions must be at most 1024.

For both RSVD backends, `eps=1` accepts the selected rank for every nonzero
off-diagonal tile whose factors save storage and meet the backend's rank
limits. Diagonal tiles stay dense.

BLR reports total and maximum per-rank two-sided GESVD-equivalent FLOPs outside
the timers. The estimate counts each off-diagonal factorization, including tiles
that fall back to dense storage afterward. KBLAS uses the padded dimensions
passed to its batched solver. Tiles that bypass factorization contribute zero.

# HSS construction benchmark

`hss_cusolver.app` constructs a real or complex FP64 HSS representation from a distributed
dense Helmholtz matrix and compares its matvec against the dense reference. It
uses MPI processes with NCCL GPU communication; local MPI ranks select GPUs from
`CUDA_VISIBLE_DEVICES` in round-robin order. HSS sets `NCCL_RUNTIME_CONNECT=0`
before initialization so NCCL connects peers during setup. Tree levels reuse
communicators with the same membership and rank order. Single-rank subgroups
skip NCCL creation. Prime groups retain an NCCL handle at every size. To share a GPU
between ranks, set `NCCL_MULTI_RANK_GPU_ENABLE=1` in the launch environment
when using an NCCL version that supports it.

```
CUDA_VISIBLE_DEVICES=0,1 mpiexec -n 2 ./build/hss_cusolver.app N=2048 leaf_size=512 eps=1e-10 data=D
```

All HSS benchmarks accept `N` (matrix order, default 2048), `leaf_size` (default
512), and `data=D` for real FP64 or `data=Z` for complex FP64 (default). The
real benchmark generates the real part of the same Helmholtz kernel. The GESVD and
Hyacin backends accept `eps` for construction tolerance (default `1e-10`). The
original positional forms also work, with `data` passed as a named argument.

Pass `csv=path/to/ranks.csv` to export the constructed ranks. MPI rank 0
writes one row per tree cell with columns `level_from_leaves,cell_index,rank_u,rank_v`.
Leaves are at level 0 and cell indices are zero-based in the benchmark's
binary tree. The root has ranks `0,0` because it has no U or V basis. The
export runs outside the construction and matvec timers.

To plot the U and V ranks and estimate fixed-rank RSVD parameters, run
`python3 plot_hss_ranks.py ranks.csv -o ranks.png` with NumPy and Matplotlib installed.
The script fits `alpha + beta * level + gamma * 2**level` as an upper
envelope of the maximum U or V rank at each non-root level. With two non-root
levels, it fits both maxima using `K` and `beta` with `gamma=0`. It plots the
measured ranks and fitted integer schedule, and prints the RSVD arguments
`K=`, `beta=`, and `gamma=` along with rank RMSE and total excess rank.

`DenseMatrix<T>::eps` is public and initialized to `0.`. The benchmark sets it
before HSS construction. The reported error compares the HSS and dense
matvec results for one deterministic random right-hand side.

For HSS, `Scalars stored` compares the total lengths of the `U`, `V`, `A`, and
`C` vectors across all levels and active MPI ranks with the dense matrix's
`N*N` entries. Replicas count once per rank that stores them. Each entry
counts as one scalar of the selected real or complex type.
Both HSS and BLR report the stored count as a percentage of dense storage.

HSS reports estimated GESVD-equivalent FLOPs for the U and V compression
passes. `GESVD-equiv FLOPs sum` adds the work across MPI ranks, and
`GESVD-equiv FLOPs max` is the largest total assigned to any one rank.
The estimate uses each backend's constructed block dimensions and the same
two-sided GESVD work model for all three. At each level, the U pass counts a
`sum(Vrow)`-by-`Urow` SVD per cell, and the V pass counts a
`sum(Ucol)`-by-`Vrow` SVD per cell after U truncation. Only representative
ranks contribute SVD work. The counters run outside the timers.

For HSS and BLR, `Compression max (s)` is the largest per-rank total wall time
inside `compress()` and `toBLR()`, respectively. It includes factor formation,
copies, and any communication those calls perform. HSS also reports
`Communication max (s)` for the largest per-rank total wall time inside
`adjointA()` and `redistribute()` combined, including their local work. Each
timed call synchronizes its CUDA stream at entry and exit.

All benchmarks require MPI and a Hyacin installation built with NCCL. The
distributed dense, BLR, and HSS benchmarks use MPI for process startup and
NCCL for GPU communication.

# Benchmark headers

`benchmark_common.hpp` contains the shared matrix generator, MPI/NCCL bootstrap,
status checks, timing settings, FP64 reference BLAS operations, and flop estimates.
It does not include Hyacin. `hyacin_common.hpp` includes that shared header and
adds the Hyacin precision mappings, real/complex FP16/FP32/FP64 conversions, and
the typed wrapper for `hyacinCheckNorm`. The library residual checks promote the stored inputs
to FP64 before computing QR, products, and norms. `vendor_common.hpp` includes the
shared header directly and provides the simpler real/complex FP64 vendor wrappers
and reference checks. Each benchmark includes its backend header; HSS remains
independent of all three headers.

# Launching distributed dense benchmarks

Run an executable directly for one MPI rank. Use your MPI launcher to set the
rank count for a distributed run.

```bash
CUDA_VISIBLE_DEVICES=0,1 mpiexec -n 3 ./build/bootstrap_check.app
CUDA_VISIBLE_DEVICES=0,1 mpiexec -n 4 ./build/xsvd_1drow_hyacin.app data=D
CUDA_VISIBLE_DEVICES=0,1 mpiexec -n 4 ./build/xgevd_vendor.app data=Z
```

These three executables set `NCCL_MULTI_RANK_GPU_ENABLE=1` before initializing
NCCL and assign each rank to `local_rank % device_count`. Running multiple ranks
per GPU requires NCCL 2.31 or newer.

# Hyacin tuning options

The dense Hyacin benchmarks accept `algo=`, `batch=`, `u_corr=`, and
`jacobi=` as overrides for the corresponding Hyacin environment variables.
When you omit an option, Hyacin uses the inherited environment or its
[library default](https://github.com/QxGbM/hyacinth/blob/main/README.md).
The library defaults are `algo=A`, `batch=8192`, `u_corr=7`, and `jacobi=3`.
The benchmarks enable `HYACIN_CREATE_TIMER=1` to report kernel timings.

# Fixed-rank HSS with RSVD

`hss_rsvd.app` shares all HSS construction, redistribution, communication, and
matvec code with `hss_cusolver.app` through `hss_common.hpp`. These headers are
independent of the dense benchmark headers. `DenseMatrixCustom`, defined in
`hss_rsvd.cu`, is local to that executable and derives from `DenseMatrix<T>`. Virtual compression and tolerance hooks select
its RSVD behavior when HSS holds a `DenseMatrix<T>&`.

```
CUDA_VISIBLE_DEVICES=0,1 mpiexec -n 2 ./build/hss_rsvd.app N=2048 leaf_size=512 K=200 beta=30 gamma=0 data=D
```

`K` sets the leaf rank (default 200). `oversampling` and `piters` default to 0.
The rank at level `L` is `ceil(alpha + beta * L + gamma * 2**L)`, with
`alpha = K - gamma` so the schedule starts at `K` at the leaves.
`beta` defaults to `0.15 * K` and `gamma` to 0. Both can have either sign
as long as every computed rank is positive. RSVD reports the three model
coefficients and keeps the base class's `eps` field unused.

To fit the schedule from a fixed-accuracy run and pass it to RSVD in the same
Slurm allocation, use the same matrix and tree settings for both runs.

```sh
mpiexec ./build/hss_hyacin.app N=8192 eps=1e-2 csv=ranks_N8192_e1e-2.csv
python3 plot_hss_ranks.py ranks_N8192_e1e-2.csv ranks_N8192_e1e-2.config
mpiexec ./build/hss_rsvd.app N=8192 config=ranks_N8192_e1e-2.config
```

The optional second Python argument writes `K`, `beta`, and `gamma` as
`key=value` lines. MPI rank 0 reads the config and broadcasts the values. Use
`config=` in place of the corresponding command-line parameters. Pass
`-o ranks.png` if you also want a plot. Matplotlib is only needed for plotting.

RSVD calls `cusolverDnXgesvdr` with `jobu=N`, `jobvt=S` on the original block
shape, including wide blocks. It preserves the input and computes the compact
left factor as `A*V` with real or complex FP64 GEMM. Singular values are neither used to
scale the compact factor nor read for tail truncation; every compressed block
writes exactly `K` into its recipe. Invalid rank/oversampling combinations are
rejected rather than silently reducing `K`: cuSOLVER requires
[`K + oversampling < min(block rows, block cols)`](https://docs.nvidia.com/cuda/archive/13.3.1/cusolver/).
The same constraint must hold at every level.

GPU regression tests for tall/wide blocks, fixed rank on rank-deficient inputs,
`A*V`, overlapping compaction, ignored `eps`, and virtual rank iteration can be
built and run with the standard configuration:

```
cmake -S . -B build
cmake --build build --target hss_rsvd_checks.app -j
ctest --test-dir build -R hss_rsvd_gpu_checks --output-on-failure
```
# Tolerance-based HSS with Hyacin

`hss_hyacin.app` uses the same HSS construction and matvec code in
`hss_common.hpp`, with a local `DenseMatrixCustom` compression override in
`hss_hyacin.cu`.

```
CUDA_VISIBLE_DEVICES=0,1 mpiexec -n 2 ./build/hss_hyacin.app N=2048 leaf_size=512 eps=1e-10 data=Z
```

Compression uses the base class's public `eps` and retains the
base no-op tolerance-iteration hook. Hyacin fits the right basis directly for
both tall and wide blocks, caps the rank at `min(M,N)`, and writes its internally
truncated rank into the recipe. The input and basis use separate allocations,
so the preserved input supplies the compact left factor through `A*V` in the selected FP64 precision.

The matrix owns one Hyacin handle, initialized with the HSS stream, cuBLAS, and
cuSOLVER handles before `hyacinCreate`. This requires Hyacin's null-checking
resource initialization; ownership is managed entirely by Hyacin. HSS retains
its existing NCCL communication, while each Hyacin fit processes a local block.

Build `hss_hyacin_checks.app` and run
`ctest --test-dir build -R hss_hyacin_gpu_checks --output-on-failure` to check
tall/wide inputs, internal truncation, `A*V`, overlapping block compaction, and
borrowed-resource lifetime.
