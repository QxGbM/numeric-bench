
#include <hyacin_common.hpp>
#include <iostream>

template <class T> inline void run(char precision, double eps, int64_t M, int64_t N, const matrix_kernel::Kernel& kernel) {
  std::vector<T> matA(M * N);
  std::vector<int32_t> ipiv(N);
  matrix_generator<T>(M, N).generate_block(512, 512, &matA[0], M, kernel);

  T* dA = nullptr, *dX = nullptr; int32_t* jpvt = nullptr;
  LIBRARY_CHECK(cudaMalloc((void**)(&dA), M * N * sizeof(T)));
  LIBRARY_CHECK(cudaMalloc((void**)(&dX), N * N * sizeof(T)));
  LIBRARY_CHECK(cudaMalloc((void**)(&jpvt), N * sizeof(int32_t)));
  LIBRARY_CHECK(cudaMemcpy(dA, matA.data(), M * N * sizeof(T), cudaMemcpyHostToDevice));

  hyacinHandle_t handle{};
  hyacinCreate(&handle);
  int32_t rank = hyacinInterpolateFit(&handle, eps, 'N', M, N, N, dA, M, jpvt, dX, N, M, hyacin_prec<T>());
  hyacinSync_TimerSegments(&handle, nullptr, 0);

  for (int32_t run = 0; run < kernel_runs; ++run)
    rank = hyacinInterpolateFit(&handle, eps, 'N', M, N, N, dA, M, jpvt, dX, N, M, hyacin_prec<T>());

  double segment_ms[2]{ 'D', 'R' }; hyacinSync_TimerSegments(&handle, segment_ms, 2);
  double norm = hyacin_check_norm_fp64<T>(&handle, 'N', M, N, dA, M, 0, nullptr, 0);
  double err = norm == 0. ? std::numeric_limits<double>::quiet_NaN() : std::sqrt(hyacin_check_norm_fp64<T>(&handle, 'N', M, N, dA, M, rank, dX, N) / norm);
  double kernel_time = segment_ms[0] + segment_ms[1];
  hyacinDestroy(&handle);

  LIBRARY_CHECK(cudaFree(dA));
  LIBRARY_CHECK(cudaFree(dX));
  LIBRARY_CHECK(cudaFree(jpvt));

  kernel_time /= double(kernel_runs);
  const double flops = interpolative_flops(double(M), double(N), double(rank), benchmark_flop_factor<T>);

  printf("%c-LRA [M=%ld,N=%ld] [kernel=%s] [eps=%.1le] [err=%.12le] [rank=%d] [kernel_time=%lf ms] [flops=%.6le] [%lf GFlops]\n",
    precision, M, N, kernel.name(), eps, err, rank, kernel_time, flops, (1.e-6 * flops) / kernel_time);
}

int32_t main(int32_t argc, char* argv[]) try {
  char precision = 'D';
  int64_t M = 2048, N = 2048;
  double eps = 1.e-12;

  matrix_kernel::Kernel kernel;
  parseBenchmarkArguments(argc, argv, benchmarkPrecision(precision, "DSHZCJ"), benchmarkKernel(kernel),
    benchmarkDimension("M", M), benchmarkDimension("N", N),
    benchmarkOption("eps", eps, 0.),
    parse_hyacin_environment_argument);
  set_hyacin_environment("HYACIN_CREATE_TIMER", "1");

  LIBRARY_CHECK(cudaSetDevice(0));
  LIBRARY_CHECK(cudaDeviceReset());

  switch(precision) {
    case 'D': run<double>(precision, eps, M, N, kernel); break;
    case 'S': run<float>(precision, eps, M, N, kernel); break;
    case 'H': run<__half>(precision, eps, M, N, kernel); break;
    case 'Z': run<cuDoubleComplex>(precision, eps, M, N, kernel); break;
    case 'C': run<cuComplex>(precision, eps, M, N, kernel); break;
    case 'J': run<__half2>(precision, eps, M, N, kernel); break;
    default: break;
  }

  LIBRARY_CHECK(cudaGetLastError());
  return 0;
}

catch (const std::exception& error) {
  fprintf(stderr, "%s\n", error.what());
  return EXIT_FAILURE;
}
