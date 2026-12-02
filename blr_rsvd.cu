#include <blr_commons.hpp>

namespace {

struct RsvdOptions {
  int rank = 200;
  int oversampling = 0;
  int powerIterations = 0;
};

template <class T>
class BlockedDenseCustom : public BlockedDense<T> {
  using Base = BlockedDense<T>;
  using DeviceScalar = BlrDeviceScalar<T>;
  static constexpr auto dataType = blrComplex<T> ? CUDA_C_64F : CUDA_R_64F;

  struct Workspace {
    thrust::device_vector<DeviceScalar> input, u, v;
    SvdValues<T> singularValues;
    thrust::device_vector<unsigned char> deviceWork;
    std::vector<unsigned char> hostWork;
    thrust::device_vector<int> info{1};
  };

  const RsvdOptions options;
  cusolverDnParams_t params = nullptr;

  int fitRank(int rows, int cols) const {
    const long long elements = static_cast<long long>(rows) * cols;
    const int storageRank = (elements - 1) / (static_cast<long long>(rows) + cols);
    return std::min({options.rank, storageRank, std::min(rows, cols) - options.oversampling - 1});
  }

  void factorize(int rows, int cols, int rank, Workspace& work) const {
    work.u.resize(static_cast<std::size_t>(rows) * rank);
    work.v.resize(static_cast<std::size_t>(cols) * rank);
    work.singularValues.device.resize(std::min(rows, cols));
    work.singularValues.host.resize(rank);

    auto* input = deviceData(work.input);
    auto* s = deviceData(work.singularValues.device);
    auto* u = deviceData(work.u);
    auto* v = deviceData(work.v);
    std::size_t deviceBytes = 0, hostBytes = 0;
    checkSolver(cusolverDnXgesvdr_bufferSize(this->solver, params, 'S', 'S', rows, cols, rank,
      options.oversampling, options.powerIterations, dataType, input, rows, CUDA_R_64F, s,
      dataType, u, rows, dataType, v, cols, dataType, &deviceBytes, &hostBytes),
      "cusolverDnXgesvdr_bufferSize");
    work.deviceWork.resize(deviceBytes);
    work.hostWork.resize(hostBytes);
    auto* info = deviceData(work.info);
    checkSolver(cusolverDnXgesvdr(this->solver, params, 'S', 'S', rows, cols, rank,
      options.oversampling, options.powerIterations, dataType, input, rows, CUDA_R_64F, s,
      dataType, u, rows, dataType, v, cols, dataType, deviceData(work.deviceWork), deviceBytes,
      work.hostWork.data(), hostBytes, info), "cusolverDnXgesvdr");

    int infoHost = 0;
    checkCuda(cudaMemcpyAsync(&infoHost, info, sizeof(infoHost), cudaMemcpyDeviceToHost, this->stream));
    copyToHost(work.singularValues.host.data(), s, rank * sizeof(double), this->stream);
    if (infoHost != 0)
      throw std::runtime_error("cuSOLVER GESVDR returned info " + std::to_string(infoHost));
  }

public:
  BlockedDenseCustom(std::int32_t tileRows, std::int32_t tileCols, std::int32_t localCells,
                     std::int32_t leafCells, cublasHandle_t blas, cusolverDnHandle_t solver,
                     cudaStream_t stream, const RsvdOptions& options)
    : Base(tileRows, tileCols, localCells, leafCells, blas, solver, stream), options(options) {
    checkSolver(cusolverDnCreateParams(&params), "cusolverDnCreateParams");
  }

  ~BlockedDenseCustom() override { cusolverDnDestroyParams(params); }
  BlockedDenseCustom(const BlockedDenseCustom&) = delete;
  BlockedDenseCustom& operator=(const BlockedDenseCustom&) = delete;

  void reportOptions() const {
    blr_report::field("Rank cap", options.rank);
    blr_report::field("Oversampling", options.oversampling);
    blr_report::field("Power iterations", options.powerIterations);
  }

  double svdFlops(int rows, int cols, int storedRank, double tolerance) const {
    // A zero stored rank comes from a zero-norm tile, which bypasses GESVDR.
    if (storedRank == 0 || tolerance == 0. || fitRank(rows, cols) <= 0) return 0.;
    return blrGesvdFlops<T>(rows, cols);
  }

protected:
  BLR<T> toBLRImpl(const std::vector<long long>& leafOffsets, long long firstCell, double tolerance) override {
    Workspace work;
    return this->toBLRWith(leafOffsets, firstCell, tolerance,
      [&](int rows, int cols, const DeviceScalar* tile, double eps) {
        const int fullRank = std::min(rows, cols);
        const long long elements = static_cast<long long>(rows) * cols;
        // Pack the unpadded tile and preserve the original for dense fallback.
        work.input.resize(elements);
        auto* input = deviceData(work.input);
        copyRectangle(input, rows, tile, this->tile_rows, rows, cols, cudaMemcpyDeviceToDevice, this->stream);
        double norm = 0.;
        if constexpr (blrComplex<T>)
          checkBlas(cublasDznrm2_64(this->blas, elements, input, 1, &norm));
        else
          checkBlas(cublasDnrm2_64(this->blas, elements, input, 1, &norm));
        if (!std::isfinite(norm)) throw std::runtime_error("Nonfinite BLR tile norm");
        if (norm == 0.) return 0;
        if (eps == 0.) return fullRank;

        const int rank = fitRank(rows, cols);
        if (rank <= 0) return fullRank;
        factorize(rows, cols, rank, work);

        return rsvdMeetsTolerance(norm, work.singularValues.host.data(), rank, eps) ? rank : fullRank;
      },
      [&](int rows, int cols, int rank, const DeviceScalar*, DeviceScalar* left, DeviceScalar* right) {
        scaleSvdColumns(this->blas, rows, rank, deviceData(work.u), left, work.singularValues, this->stream);
        copyDevice(right, deviceData(work.v), static_cast<std::size_t>(cols) * rank, this->stream);
      });
  }
};

}  // namespace

int main(int argc, char* argv[]) try {
  MPI_Init(&argc, &argv);
  RsvdOptions rsvd;
  const auto options = parseBlrArguments(argc, argv,
    {{"K", rsvd.rank}, {"oversampling", rsvd.oversampling}, {"piters", rsvd.powerIterations}});
  if (rsvd.rank <= 0 || rsvd.oversampling < 0 || rsvd.powerIterations < 0)
    throw std::invalid_argument("RSVD requires positive K and nonnegative oversampling and piters");
  const char* benchmark = "BLR cuSOLVER RSVD";
  const bool passed = options.data == 'D'
    ? runBlrBenchmark<BlockedDenseCustom<double>>(options, benchmark, rsvd)
    : runBlrBenchmark<BlockedDenseCustom<std::complex<double>>>(options, benchmark, rsvd);
  MPI_Finalize();
  return passed ? EXIT_SUCCESS : EXIT_FAILURE;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  MPI_Abort(MPI_COMM_WORLD, 1);
  return 1;
}
