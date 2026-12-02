
#include <vendor_common.hpp>
#include <iostream>

template <class T>
int32_t run(int64_t M, int64_t N, double eps, const matrix_kernel::Kernel& kernel) {
  if (M <= 0 || N <= 0 || eps < 0. || !std::isfinite(eps)) throw std::invalid_argument("Require M,N > 0 and finite eps >= 0");
  N = std::min(M, N);

  LIBRARY_CHECK(cudaSetDevice(0));

  cudaStream_t stream;
  LIBRARY_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamDefault));

  cublasHandle_t blas;
  LIBRARY_CHECK(cublasCreate(&blas));
  LIBRARY_CHECK(cublasSetStream(blas, stream));

  cusolverDnHandle_t solver;
  LIBRARY_CHECK(cusolverDnCreate(&solver));
  LIBRARY_CHECK(cusolverDnSetStream(solver, stream));

  cusolverDnParams_t params;
  LIBRARY_CHECK(cusolverDnCreateParams(&params));

  cudaEvent_t start, stop;
  LIBRARY_CHECK(cudaEventCreate(&start));
  LIBRARY_CHECK(cudaEventCreate(&stop));

  std::vector<T> matA(M * N, 0.);
  matrix_generator<T>(M, N).generate_block(512, 512, &matA[0], M, kernel);

  T* dA = nullptr, *dU = nullptr, *dV = nullptr;
  double* dS = nullptr; int* info = nullptr;
  LIBRARY_CHECK(cudaMalloc((void**)(&dA), M * N * sizeof(T)));
  LIBRARY_CHECK(cudaMalloc((void**)(&dU), M * N * sizeof(T)));
  LIBRARY_CHECK(cudaMalloc((void**)(&dV), N * N * sizeof(T)));
  LIBRARY_CHECK(cudaMalloc((void**)(&dS), N * sizeof(double)));
  LIBRARY_CHECK(cudaMalloc((void**)(&info), sizeof(int)));
  LIBRARY_CHECK(cudaMemcpy(dA, matA.data(), M * N * sizeof(T), cudaMemcpyHostToDevice));

  size_t workspaceInBytesOnDevice, workspaceInBytesOnHost;
  LIBRARY_CHECK(cusolverDnXgesvd_bufferSize(solver, params, 'N', 'S', M, N,
    vendor_type<T>, dA, M, CUDA_R_64F, dS, vendor_type<T>, nullptr, M, vendor_type<T>, dV, N, vendor_type<T>, &workspaceInBytesOnDevice, &workspaceInBytesOnHost));

  void* hWork = std::malloc(workspaceInBytesOnHost), *dWork;
  if (workspaceInBytesOnHost && !hWork) throw std::bad_alloc();
  LIBRARY_CHECK(cudaMalloc(&dWork, workspaceInBytesOnDevice));

  LIBRARY_CHECK(cusolverDnXgesvd(solver, params, 'N', 'S', M, N,
    vendor_type<T>, dA, M, CUDA_R_64F, dS, vendor_type<T>, nullptr, M, vendor_type<T>, dV, N, vendor_type<T>, dWork, workspaceInBytesOnDevice, hWork, workspaceInBytesOnHost, info));
  check_solver_info(info, stream, "GESVD");

  std::vector<double> S(N);
  LIBRARY_CHECK(cudaMemcpy(S.data(), dS, N * sizeof(double), cudaMemcpyDeviceToHost));
  std::transform_inclusive_scan(S.rbegin(), S.rend(), S.rbegin(), std::plus<double>(), [](double x) { return x * x; });
  int64_t rank = 0;
  if (std::numeric_limits<double>::min() <= S[0]) { double s0 = S[0] * std::pow(eps, 2); rank = std::distance(&S[0], std::find_if(&S[0], &S[N], [=](double s) { return s < s0; })); }

  LIBRARY_CHECK(cudaMemcpy(dA, matA.data(), M * N * sizeof(T), cudaMemcpyHostToDevice));
  double norm = 0., err = 0.; T minus_one(-1.), one(1.), zero(0.);
  LIBRARY_CHECK(vendor_norm(blas, M * N, dA, int64_t(1), &norm));
  LIBRARY_CHECK(vendor_gemm(blas, CUBLAS_OP_N, CUBLAS_OP_C, M, rank, N, &one, dA, M, dV, N, &zero, dU, M));
  LIBRARY_CHECK(vendor_gemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, M, N, rank, &minus_one, dU, M, dV, N, &one, dA, M));
  LIBRARY_CHECK(vendor_norm(blas, M * N, dA, int64_t(1), &err));
  LIBRARY_CHECK(cudaMemcpy(dA, matA.data(), M * N * sizeof(T), cudaMemcpyHostToDevice));
  err = norm == 0. ? 0. : err / norm;

  double kernel_time = 0.;
  for (int32_t run = 0; run < kernel_runs; ++run) {
    LIBRARY_CHECK(cudaMemcpyAsync(dA, matA.data(), M * N * sizeof(T), cudaMemcpyHostToDevice, stream));
    LIBRARY_CHECK(cudaEventRecord(start, stream));
    LIBRARY_CHECK(cusolverDnXgesvd(solver, params, 'N', 'S', M, N,
    vendor_type<T>, dA, M, CUDA_R_64F, dS, vendor_type<T>, nullptr, M, vendor_type<T>, dV, N, vendor_type<T>, dWork, workspaceInBytesOnDevice, hWork, workspaceInBytesOnHost, info));
    LIBRARY_CHECK(cudaEventRecord(stop, stream));
    check_solver_info(info, stream, "GESVD");
    float milliseconds = 0.f;
    LIBRARY_CHECK(cudaEventElapsedTime(&milliseconds, start, stop));
    kernel_time += milliseconds;
  }
  kernel_time /= double(kernel_runs);
  const double flops = gesvd_right_flops(double(M), double(N), vendor_flop_factor<T>);
  printf("CUSOLVER-%cGESVD [M=%ld,N=%ld] [kernel=%s] [err=%.12le] [rank=%ld] [kernel_time=%lf ms] [%lf GFlops]\n",
    vendor_precision<T>, M, N, kernel.name(), err, rank, kernel_time, (1.e-6 * double(flops)) / kernel_time);

  LIBRARY_CHECK(cudaEventDestroy(start));
  LIBRARY_CHECK(cudaEventDestroy(stop));
  LIBRARY_CHECK(cudaFree(dA));
  LIBRARY_CHECK(cudaFree(dU));
  LIBRARY_CHECK(cudaFree(dV));
  LIBRARY_CHECK(cudaFree(dS));
  LIBRARY_CHECK(cudaFree(info));
  LIBRARY_CHECK(cudaFree(dWork));
  std::free(hWork);
  LIBRARY_CHECK(cudaStreamDestroy(stream));
  LIBRARY_CHECK(cublasDestroy(blas));
  LIBRARY_CHECK(cusolverDnDestroyParams(params));
  LIBRARY_CHECK(cusolverDnDestroy(solver));

  LIBRARY_CHECK(cudaGetLastError());
  return 0;
}

int32_t main(int32_t argc, char* argv[]) try {
  char precision = 'D';
  int64_t M = 2048, N = 2048;
  double eps = 1.e-12;
  matrix_kernel::Kernel kernel;
  parseBenchmarkArguments(argc, argv, benchmarkPrecision(precision, "DZ"), benchmarkKernel(kernel),
    benchmarkDimension("M", M), benchmarkDimension("N", N),
    benchmarkOption("eps", eps, 0.));
  switch (precision) {
    case 'D': return run<double>(M, N, eps, kernel);
    case 'Z': return run<std::complex<double>>(M, N, eps, kernel);
    default: throw std::invalid_argument("Supported precisions: data=D or data=Z");
  }
} catch (const std::exception& error) {
  std::cerr << error.what() << std::endl;
  return EXIT_FAILURE;
}
