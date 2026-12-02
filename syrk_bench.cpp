
#include <hyacin_common.hpp>
#include <iostream>

template <class T>
void syrk_hyac(const hyacinHandle_t* handle, double eps, int32_t M, int32_t N, const T* A, int32_t lda, T* R, int32_t ldr) {
  int32_t batch = handle->GramSegmentK <= 0 ? M : std::min(handle->GramSegmentK, M);
  std::div_t divM = std::div(M, batch); int32_t batches = divM.quot + int32_t(0 < divM.rem), lastM = 0 < divM.rem ? divM.rem : batch;
  hyacinPrecision_t Atype = hyacin_prec<T>();
  int32_t* vexp = nullptr, u, cPanels, lPanels; uint64_t strideC;
  LIBRARY_CHECK(cudaMallocFromPoolAsync((void**)&vexp, uint64_t(2) * uint64_t(N) * sizeof(int32_t), handle->mempool, handle->cudaStream));
  hyacinXherkBatchInit(handle, eps, M, N, Atype, &u, &cPanels, &lPanels, &strideC);
  hyacinXquantizeScaleBatch(handle, batches, batch, lastM, N, Atype, A, lda, u, vexp);

  uint64_t* C = nullptr; LIBRARY_CHECK(cudaMallocFromPoolAsync((void**)&C, uint64_t(cPanels) * uint64_t(lPanels) * strideC * sizeof(uint64_t), handle->mempool, handle->cudaStream));
  hyacinXherkBatch(handle, batches, batch, lastM, N, Atype, A, lda, u, vexp, 0, lPanels, C);

  hyacinXdequantize(handle, N, lPanels, C, vexp, Atype, R, ldr);
  LIBRARY_CHECK(cudaFreeAsync(vexp, handle->cudaStream)); LIBRARY_CHECK(cudaFreeAsync(C, handle->cudaStream));
}

template <class T> inline void run(char precision, double eps, int64_t M, int64_t N, const matrix_kernel::Kernel& kernel) {
  std::vector<T> matA(M * N);
  matrix_generator<T>(M, N).generate_block(512, 512, &matA[0], M, kernel);

  T* dA = nullptr, * dX = nullptr;
  LIBRARY_CHECK(cudaMalloc((void**)(&dA), M * N * sizeof(T)));
  LIBRARY_CHECK(cudaMalloc((void**)(&dX), N * N * sizeof(T)));
  LIBRARY_CHECK(cudaMemcpy(dA, matA.data(), M * N * sizeof(T), cudaMemcpyHostToDevice));

  hyacinHandle_t handle{};
  hyacinCreate(&handle);

  syrk_hyac(&handle, eps, M, N, dA, M, dX, N);
  hyacinSync_TimerSegments(&handle, nullptr, 0);

  for (int32_t run = 0; run < kernel_runs; ++run)
    syrk_hyac(&handle, eps, M, N, dA, M, dX, N);

  double segment_ms[2]{ 'D', 'R' }; hyacinSync_TimerSegments(&handle, segment_ms, 2);
  double kernel_time = segment_ms[0] + segment_ms[1];
  hyacinDestroy(&handle);
  LIBRARY_CHECK(cudaFree(dA));
  LIBRARY_CHECK(cudaFree(dX));

  kernel_time /= double(kernel_runs);
  uint64_t flops = uint64_t(N + 1) * uint64_t(N) * uint64_t(M);
  if constexpr(std::is_same_v<T, std::complex<double>> || std::is_same_v<T, std::complex<float>> || std::is_same_v<T, __half2>) { flops *= uint64_t(4); }

  printf("%c-SYRK [M=%ld,N=%ld] [kernel=%s] [eps=%.1le] [kernel_time=%lf ms] [flops=%.6le] [%lf TFlops]\n",
    precision, M, N, kernel.name(), eps, kernel_time, double(flops), (1.e-9 * double(flops)) / kernel_time);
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
    case 'Z': run<std::complex<double>>(precision, eps, M, N, kernel); break;
    case 'C': run<std::complex<float>>(precision, eps, M, N, kernel); break;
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
