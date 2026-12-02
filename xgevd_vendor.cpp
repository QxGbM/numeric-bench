
#include <vendor_common.hpp>
#include <iostream>

template <class T>
void run(int64_t gM, int64_t N, int64_t K, int64_t mb, const matrix_kernel::Kernel& kernel) {
  if (gM <= 0 || N <= 0 || K <= 0 || mb <= 0) throw std::invalid_argument("Require positive M,N,K,mb");
  N = std::min(gM, N); K = std::min(N, K);

  int32_t world_rank, world_size, local_rank; ncclUniqueId id;
  bootstrap_mpi(world_rank, local_rank, world_size, id);

  int32_t grid_row = world_rank, tile_m = world_size;
  int64_t lM = mb * (gM / (mb * tile_m));
  lM += std::max(int64_t(0), std::min(mb, gM - lM * tile_m - mb * grid_row));

  std::vector<T> matA(lM * N);
  matrix_generator<T>(gM, N).generate_block(mb, 512, &matA[0], lM, kernel, grid_row, 0, tile_m, 1);

  T* dA = nullptr, *dV = nullptr, *dB = nullptr; double* dS = nullptr;
  void* evd_work_device = nullptr, *evd_work_host = nullptr;
  LIBRARY_CHECK(cudaMalloc((void**)(&dA), lM * N * sizeof(T)));
  LIBRARY_CHECK(cudaMalloc((void**)(&dV), N * N * sizeof(T)));
  LIBRARY_CHECK(cudaMalloc((void**)(&dB), lM * K * sizeof(T)));
  LIBRARY_CHECK(cudaMalloc((void**)(&dS), N * sizeof(double)));

  cudaStream_t stream;
  cublasHandle_t blas;
  cusolverDnHandle_t solver;
  cusolverDnParams_t params;
  ncclComm_t comm;

  LIBRARY_CHECK(cudaStreamCreate(&stream));
  LIBRARY_CHECK(cublasCreate(&blas));
  LIBRARY_CHECK(cublasSetStream(blas, stream));
  LIBRARY_CHECK(cusolverDnCreate(&solver));
  LIBRARY_CHECK(cusolverDnSetStream(solver, stream));
  LIBRARY_CHECK(cusolverDnCreateParams(&params));
  LIBRARY_CHECK(ncclCommInitRank(&comm, tile_m, id, grid_row));

  size_t workspaceInBytesOnDevice = 0, workspaceInBytesOnHost = 0;
  LIBRARY_CHECK(cusolverDnXsyevd_bufferSize(solver, params, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER,
    N, vendor_type<T>, dV, N, CUDA_R_64F, dS, vendor_type<T>, &workspaceInBytesOnDevice, &workspaceInBytesOnHost));

  LIBRARY_CHECK(cudaMalloc((void**)(&evd_work_device), workspaceInBytesOnDevice));
  evd_work_host = std::malloc(workspaceInBytesOnHost);
  if (workspaceInBytesOnHost && !evd_work_host) throw std::bad_alloc();
  LIBRARY_CHECK(cudaMemcpy(dA, matA.data(), lM * N * sizeof(T), cudaMemcpyHostToDevice));

  cudaEvent_t start, stop, cstart, cstop;
  LIBRARY_CHECK(cudaEventCreate(&start));
  LIBRARY_CHECK(cudaEventCreate(&stop));
  LIBRARY_CHECK(cudaEventCreate(&cstart));
  LIBRARY_CHECK(cudaEventCreate(&cstop));

  int* info = nullptr; LIBRARY_CHECK(cudaMalloc((void**)&info, sizeof(int)));
  std::array<double, 5> stats{};
  double* d_stats = nullptr;
  LIBRARY_CHECK(cudaMalloc(&d_stats, sizeof(stats)));
  LIBRARY_CHECK(cudaMemsetAsync(d_stats, 0, sizeof(double), stream));
  T one(1.), zero(0.);
  int64_t col_start = N - K;
  LIBRARY_CHECK(cudaMemsetAsync(dV, 0, N * N * sizeof(T), stream));
  LIBRARY_CHECK(vendor_gram(blas, N, lM, dA, lM, dV));
  LIBRARY_CHECK(ncclAllReduce(dV, dV, int64_t(sizeof(T) / sizeof(double)) * N * N, ncclDouble, ncclSum, comm, stream));
  LIBRARY_CHECK(cusolverDnXsyevd(solver, params, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER,
    N, vendor_type<T>, dV, N, CUDA_R_64F, dS, vendor_type<T>, evd_work_device, workspaceInBytesOnDevice, evd_work_host, workspaceInBytesOnHost, info));
  check_solver_info(info, stream, "SYEVD/HEEVD");
  LIBRARY_CHECK(vendor_gemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, lM, K, N, &one, dA, lM, &dV[col_start * N], N, &zero, dB, lM));
  LIBRARY_CHECK(cudaStreamSynchronize(stream));

  std::vector<T> matU(lM * K), matV(K * N);
  LIBRARY_CHECK(cudaMemcpy(matU.data(), dB, lM * K * sizeof(T), cudaMemcpyDeviceToHost));
  LIBRARY_CHECK(cudaMemcpy(matV.data(), &dV[col_start * N], K * N * sizeof(T), cudaMemcpyDeviceToHost));

  LIBRARY_CHECK(cudaMemcpy(dA, matA.data(), lM * N * sizeof(T), cudaMemcpyHostToDevice));
  LIBRARY_CHECK(ncclAllReduce(d_stats, d_stats, 1, ncclDouble, ncclMin, comm, stream));
  LIBRARY_CHECK(cudaStreamSynchronize(stream));
  double kernel_time = 0., rep_time = 0., comm_time = 0.;
  for (int32_t run = 0; run < kernel_runs; ++run) {
    LIBRARY_CHECK(cudaEventRecord(start, stream));

    LIBRARY_CHECK(vendor_gram(blas, N, lM, dA, lM, dV));
    LIBRARY_CHECK(cudaEventRecord(cstart, stream));
    LIBRARY_CHECK(ncclAllReduce(dV, dV, int64_t(sizeof(T) / sizeof(double)) * N * N, ncclDouble, ncclSum, comm, stream));
    LIBRARY_CHECK(cudaEventRecord(cstop, stream));
    LIBRARY_CHECK(cusolverDnXsyevd(solver, params, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER,
      N, vendor_type<T>, dV, N, CUDA_R_64F, dS, vendor_type<T>, evd_work_device, workspaceInBytesOnDevice, evd_work_host, workspaceInBytesOnHost, info));
    LIBRARY_CHECK(cudaEventRecord(stop, stream));

    LIBRARY_CHECK(ncclAllReduce(d_stats, d_stats, 1, ncclDouble, ncclMin, comm, stream));
    LIBRARY_CHECK(cudaStreamSynchronize(stream));
    float total_ms = 0.f, comm_ms = 0.f, evd_ms = 0.f;
    LIBRARY_CHECK(cudaEventElapsedTime(&total_ms, start, stop));
    LIBRARY_CHECK(cudaEventElapsedTime(&comm_ms, cstart, cstop));
    LIBRARY_CHECK(cudaEventElapsedTime(&evd_ms, cstop, stop));
    kernel_time += total_ms;
    comm_time += comm_ms;
    rep_time += evd_ms;
    check_solver_info(info, stream, "SYEVD/HEEVD");
  }

  stats = {kernel_time, rep_time, comm_time,
    vendor_check_answer_svd(lM, N, K, matU.data(), lM, matV.data(), N, matA.data(), lM),
    vendor_fnorm(lM, N, matA.data(), lM)};
  LIBRARY_CHECK(cudaMemcpy(d_stats, stats.data(), sizeof(stats), cudaMemcpyHostToDevice));
  LIBRARY_CHECK(ncclAllReduce(d_stats, d_stats, stats.size(), ncclDouble, ncclSum, comm, stream));
  LIBRARY_CHECK(cudaStreamSynchronize(stream));
  LIBRARY_CHECK(cudaMemcpy(stats.data(), d_stats, sizeof(stats), cudaMemcpyDeviceToHost));
  const double samples = double(tile_m) * kernel_runs;
  kernel_time = stats[0] / samples;
  rep_time = stats[1] / samples;
  comm_time = stats[2] / samples;
  const double err = stats[4] == 0. ? std::numeric_limits<double>::quiet_NaN() : std::sqrt(stats[3] / stats[4]);

  LIBRARY_CHECK(cudaFree(info));
  LIBRARY_CHECK(cudaFree(d_stats));
  LIBRARY_CHECK(cudaEventDestroy(start));
  LIBRARY_CHECK(cudaEventDestroy(stop));
  LIBRARY_CHECK(cudaEventDestroy(cstart));
  LIBRARY_CHECK(cudaEventDestroy(cstop));
  LIBRARY_CHECK(cudaStreamDestroy(stream));
  LIBRARY_CHECK(cublasDestroy(blas));
  LIBRARY_CHECK(cusolverDnDestroy(solver));
  LIBRARY_CHECK(cusolverDnDestroyParams(params));
  LIBRARY_CHECK(ncclCommDestroy(comm));

  LIBRARY_CHECK(cudaFree(dA));
  LIBRARY_CHECK(cudaFree(dV));
  LIBRARY_CHECK(cudaFree(dB));
  LIBRARY_CHECK(cudaFree(dS));
  LIBRARY_CHECK(cudaFree(evd_work_device));
  std::free(evd_work_host);

  const double m = double(gM), n = double(N);
  const double scalar_factor = vendor_flop_factor<T>;
  const double gram_flops = scalar_factor * m * n * (n + 1.);
  // One full eigensolve for the global problem. Model dense reduction and
  // backtransformation, plus real tridiagonal merges without deflation.
  const double evd_flops = ((10. / 3.) * scalar_factor + 4. / 3.) * n * n * n;
  const double flops = gram_flops + evd_flops;
  const double gflops = 1.e-6 * flops / kernel_time;
  printf("%c-GRAM-EVD#%d [M=%ld,N=%ld,K=%ld] [kernel=%s] [err=%.12le] "
    "[kernel_time=%lf ms] [replicate=%lf ms] [comm=%lf ms] [flops=%.6le] [%lf GFlops]\n",
    vendor_precision<T>, grid_row, gM, N, K, kernel.name(), err, kernel_time, rep_time, comm_time, flops, gflops);

  LIBRARY_CHECK(cudaGetLastError());
}

int32_t main(int32_t argc, char* argv[]) try {
  MPI_Init(&argc, &argv);
  char precision = 'D';
  int64_t gM = 2048, N = 2048, K = 1500, mb = 512;
  matrix_kernel::Kernel kernel;
  parseBenchmarkArguments(argc, argv, benchmarkPrecision(precision, "DZ"), benchmarkKernel(kernel),
    benchmarkDimension("M", gM), benchmarkDimension("N", N),
    benchmarkDimension("K", K), benchmarkDimension("mb", mb));
  switch (precision) {
    case 'D': run<double>(gM, N, K, mb, kernel); break;
    case 'Z': run<std::complex<double>>(gM, N, K, mb, kernel); break;
    default: throw std::invalid_argument("Supported precisions: data=D or data=Z");
  }
  MPI_Finalize();
  return 0;
} catch (const std::exception& error) {
  std::cerr << error.what() << std::endl;
  MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  return EXIT_FAILURE;
}
