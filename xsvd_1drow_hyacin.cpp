
#include <hyacin_common.hpp>
#include <iostream>

template <class T, class R> inline void run(char precision, double eps, int64_t gM, int64_t N, int64_t K, int64_t mb, int32_t grid_row, int32_t tile_m, ncclUniqueId id, const matrix_kernel::Kernel& kernel) {
  int64_t lM = mb * (gM / (mb * tile_m));
  lM += std::max(int64_t(0), std::min(mb, gM - lM * tile_m - mb * grid_row));

  std::vector<T> matA(lM * N);
  matrix_generator<T>(gM, N).generate_block(mb, 512, &matA[0], lM, kernel, grid_row, 0, tile_m, 1);

  T* dA = nullptr, *dV = nullptr; R* dS = nullptr;
  LIBRARY_CHECK(cudaMalloc((void**)(&dA), lM * N * sizeof(T)));
  LIBRARY_CHECK(cudaMalloc((void**)(&dV), K * N * sizeof(T)));
  LIBRARY_CHECK(cudaMalloc((void**)(&dS), K * sizeof(R)));
  LIBRARY_CHECK(cudaMemcpy(dA, matA.data(), lM * N * sizeof(T), cudaMemcpyHostToDevice));
  std::array<double, 5> stats{};
  double* d_stats = nullptr;
  LIBRARY_CHECK(cudaMalloc(&d_stats, sizeof(stats)));

  hyacinHandle_t handle{};
  ncclComm_t comm;

  LIBRARY_CHECK(ncclCommInitRank(&comm, tile_m, id, grid_row));
  hyacinCreate(&handle); handle.ncclComm = comm;

  int32_t rank = hyacinTsvdFitSegmentN(&handle, eps, 'N', lM, N, K, dA, lM, dS, dV, N, gM, hyacin_prec<T>());
  hyacinSync_TimerSegments(&handle, nullptr, 0);

  LIBRARY_CHECK(cudaMemsetAsync(d_stats, 0, sizeof(double), handle.cudaStream));
  LIBRARY_CHECK(ncclAllReduce(d_stats, d_stats, 1, ncclDouble, ncclMin, comm, handle.cudaStream));
  LIBRARY_CHECK(cudaStreamSynchronize(handle.cudaStream));
  for (int32_t run = 0; run < kernel_runs; ++run)
    rank = hyacinTsvdFitSegmentN(&handle, eps, 'N', lM, N, K, dA, lM, dS, dV, N, gM, hyacin_prec<T>());

  double segment_ms[3]{ 'D', 'R', 'C' }; hyacinSync_TimerSegments(&handle, segment_ms, 3);
  double kernel_time = segment_ms[0] + segment_ms[1] + segment_ms[2], rep_time = segment_ms[1], comm_time = segment_ms[2];
  stats = {kernel_time, rep_time, comm_time,
    hyacin_check_norm_fp64<T>(&handle, 'N', lM, N, dA, lM, rank, dV, N),
    hyacin_check_norm_fp64<T>(&handle, 'N', lM, N, dA, lM, 0, nullptr, 0)};
  LIBRARY_CHECK(cudaMemcpy(d_stats, stats.data(), sizeof(stats), cudaMemcpyHostToDevice));
  LIBRARY_CHECK(ncclAllReduce(d_stats, d_stats, stats.size(), ncclDouble, ncclSum, comm, handle.cudaStream));
  LIBRARY_CHECK(cudaStreamSynchronize(handle.cudaStream));
  LIBRARY_CHECK(cudaMemcpy(stats.data(), d_stats, sizeof(stats), cudaMemcpyDeviceToHost));
  const double samples = double(tile_m) * kernel_runs;
  kernel_time = stats[0] / samples;
  rep_time = stats[1] / samples;
  comm_time = stats[2] / samples;
  const double err = stats[4] == 0. ? std::numeric_limits<double>::quiet_NaN() : std::sqrt(stats[3] / stats[4]);

  hyacinDestroy(&handle);
  LIBRARY_CHECK(ncclCommDestroy(comm));
  std::vector<R> vecS(K);
  LIBRARY_CHECK(cudaMemcpy(vecS.data(), dS, K * sizeof(R), cudaMemcpyDeviceToHost));
  LIBRARY_CHECK(cudaFree(dA)); LIBRARY_CHECK(cudaFree(dS)); LIBRARY_CHECK(cudaFree(dV)); LIBRARY_CHECK(cudaFree(d_stats));

  // Global equivalent work, divided by the already averaged per-run time.
  const double flops = randomized_svd_flops(double(gM), double(N), double(rank), 0., benchmark_flop_factor<T>);

  printf("%c-SVD#%d [M=%ld,N=%ld,K=%ld] [kernel=%s] [eps=%.1le] [err=%.12le] [rank=%d] [kernel_time=%lf ms] [replicate=%lf ms] [comm=%lf ms] [flops=%.6le] [%lf GFlops]\n",
    precision, grid_row, gM, N, K, kernel.name(), eps, err, rank, kernel_time, rep_time, comm_time, flops, (1.e-6 * flops) / kernel_time);
}

int32_t main(int32_t argc, char* argv[]) try {
  MPI_Init(&argc, &argv);
  char precision = 'D';
  int64_t gM = 2048, N = 2048, K = 2048, mb = 512;
  double eps = 1.e-12;

  matrix_kernel::Kernel kernel;
  parseBenchmarkArguments(argc, argv, benchmarkPrecision(precision, "DSHZCJ"), benchmarkKernel(kernel),
    benchmarkDimension("M", gM), benchmarkDimension("N", N),
    benchmarkOption("eps", eps, 0.), benchmarkDimension("K", K),
    benchmarkDimension("mb", mb),
    parse_hyacin_environment_argument);
  set_hyacin_environment("HYACIN_CREATE_TIMER", "1");

  int32_t world_rank, world_size, local_rank; ncclUniqueId id;
  bootstrap_mpi(world_rank, local_rank, world_size, id);

  switch(precision) {
    case 'D': run<double, double>(precision, eps, gM, N, K, mb, world_rank, world_size, id, kernel); break;
    case 'S': run<float, float>(precision, eps, gM, N, K, mb, world_rank, world_size, id, kernel); break;
    case 'H': run<__half, __half>(precision, eps, gM, N, K, mb, world_rank, world_size, id, kernel); break;
    case 'Z': run<cuDoubleComplex, double>(precision, eps, gM, N, K, mb, world_rank, world_size, id, kernel); break;
    case 'C': run<cuComplex, float>(precision, eps, gM, N, K, mb, world_rank, world_size, id, kernel); break;
    case 'J': run<__half2, __half>(precision, eps, gM, N, K, mb, world_rank, world_size, id, kernel); break;
    default: throw std::invalid_argument("Supported precisions: data=D, S, H, Z, C or J");
  }

  LIBRARY_CHECK(cudaGetLastError());
  MPI_Finalize();
  return 0;
}

catch (const std::exception& error) {
  fprintf(stderr, "%s\n", error.what());
  MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  return EXIT_FAILURE;
}
