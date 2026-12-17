
#include <hyacin_common.hpp>
#include <iostream>

template <class T, class R> inline void run(char precision, double eps, int64_t M, int64_t N, int64_t K, const matrix_kernel::Kernel& kernel) {
  std::vector<T> matA(M * N);
  matrix_generator<T>(M, N).generate_block(512, 512, &matA[0], M, kernel);

  T* dA = nullptr, *dV = nullptr; R* dS = nullptr;
  LIBRARY_CHECK(cudaMalloc((void**)(&dA), M * N * sizeof(T)));
  LIBRARY_CHECK(cudaMalloc((void**)(&dV), N * K * sizeof(T)));
  LIBRARY_CHECK(cudaMalloc((void**)(&dS), K * sizeof(R)));
  LIBRARY_CHECK(cudaMemcpy(dA, matA.data(), M * N * sizeof(T), cudaMemcpyHostToDevice));

  hyacinHandle_t handle{};
  hyacinCreate(&handle); handle.logger = stdout;
  int32_t rank = hyacinTsvdFitSegmentN(&handle, eps, 'N', M, N, K, dA, M, dS, dV, N, M, hyacin_prec<T>());
  hyacinSync_TimerSegments(&handle, nullptr, 0); handle.logger = nullptr;

  for (int32_t run = 0; run < kernel_runs; ++run)
    rank = hyacinTsvdFitSegmentN(&handle, eps, 'N', M, N, K, dA, M, dS, dV, N, M, hyacin_prec<T>());

  double segment_ms[2]{ 'D', 'R' }; hyacinSync_TimerSegments(&handle, segment_ms, 2);
  double norm = hyacin_check_norm_fp64<T>(&handle, 'N', M, N, dA, M, 0, nullptr, 0);
  double err = norm == 0. ? std::numeric_limits<double>::quiet_NaN() : std::sqrt(hyacin_check_norm_fp64<T>(&handle, 'N', M, N, dA, M, rank, dV, N) / norm);
  double kernel_time = segment_ms[0] + segment_ms[1];
  hyacinDestroy(&handle);
  std::vector<R> vecS(K);
  LIBRARY_CHECK(cudaMemcpy(vecS.data(), dS, K * sizeof(R), cudaMemcpyDeviceToHost));
  LIBRARY_CHECK(cudaFree(dA)); LIBRARY_CHECK(cudaFree(dS)); LIBRARY_CHECK(cudaFree(dV));

  kernel_time /= double(kernel_runs);
  const double flops = randomized_svd_flops(double(M), double(N), double(rank), 0., benchmark_flop_factor<T>);
  const double distribute_time = segment_ms[0] / double(kernel_runs), replicate_time = segment_ms[1] / double(kernel_runs);

  printf("%c-SVD [M=%ld,N=%ld,K=%ld] [kernel=%s] [eps=%.1le] [err=%.12le] [rank=%d] [kernel_time=%lf ms] [gram(dist)_time=%lf ms] [rrfac(replicate)_time=%lf ms] [flops=%.6le] [%lf GFlops]\n",
    precision, M, N, K, kernel.name(), eps, err, rank, kernel_time, distribute_time, replicate_time, flops, (1.e-6 * flops) / kernel_time);
}

int32_t main(int32_t argc, char* argv[]) try {
  char precision = 'D';
  int64_t M = 2048, N = 2048, K = 2048;
  double eps = 1.e-12;

  matrix_kernel::Kernel kernel;
  parseBenchmarkArguments(argc, argv, benchmarkPrecision(precision, "DSHZCJ"), benchmarkKernel(kernel),
    benchmarkDimension("M", M), benchmarkDimension("N", N),
    benchmarkOption("eps", eps, 0.), benchmarkDimension("K", K),
    parse_hyacin_environment_argument);
  set_hyacin_environment("HYACIN_CREATE_TIMER", "1");

  LIBRARY_CHECK(cudaSetDevice(0));
  LIBRARY_CHECK(cudaDeviceReset());

  switch(precision) {
    case 'D': run<double, double>(precision, eps, M, N, K, kernel); break;
    case 'S': run<float, float>(precision, eps, M, N, K, kernel); break;
    case 'H': run<__half, __half>(precision, eps, M, N, K, kernel); break;
    case 'Z': run<cuDoubleComplex, double>(precision, eps, M, N, K, kernel); break;
    case 'C': run<cuComplex, float>(precision, eps, M, N, K, kernel); break;
    case 'J': run<__half2, __half>(precision, eps, M, N, K, kernel); break;
    default: break;
  }

  LIBRARY_CHECK(cudaGetLastError());
  return 0;
}

catch (const std::exception& error) {
  fprintf(stderr, "%s\n", error.what());
  return EXIT_FAILURE;
}
