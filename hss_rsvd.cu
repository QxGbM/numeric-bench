#include <hss_common.hpp>

namespace {

template <class T>
class DenseMatrixCustom : public DenseMatrix<T> {
  using Base = DenseMatrix<T>;
  using DeviceScalar = HssDeviceScalar<T>;
  using Base::blas;
  using Base::compressWith;
  using Base::solver;
  cusolverDnParams_t params = nullptr;
  const int leafRank;
  int levelFromLeaves = 0;

  struct Workspace {
    thrust::device_vector<DeviceScalar> input, left;
    thrust::device_vector<double> singularValues;
    thrust::device_vector<unsigned char> deviceWork;
    thrust::device_vector<int> info;
    std::vector<unsigned char> hostWork;

    Workspace() : info(1) {}
    Workspace(const Workspace&) = delete;
    Workspace& operator=(const Workspace&) = delete;
  };

public:
  using Base::stream;

  int K;
  const int oversampling, power_iters;
  const double alpha, beta, gamma;

  DenseMatrixCustom(long long localM, long long N, ncclComm_t ncclPrime, ncclComm_t ncclSub,
                    cublasHandle_t blas, cusolverDnHandle_t solver, cudaStream_t stream,
                    int rank_leaves = 200, int oversampling = 0, int power_iters = 0,
                    std::optional<double> beta = std::nullopt, double gamma = 0.)
    : Base(localM, N, ncclPrime, ncclSub, blas, solver, stream),
      leafRank(rank_leaves), K(rank_leaves),
      oversampling(oversampling), power_iters(power_iters), alpha(double(rank_leaves) - gamma),
      beta(beta.value_or(0.15 * rank_leaves)), gamma(gamma) {
    if (!std::isfinite(this->beta) || !std::isfinite(gamma))
      throw std::invalid_argument("RSVD requires finite beta and gamma");
    CUSOLVER_CHECK(cusolverDnCreateParams(&params));
  }

  ~DenseMatrixCustom() override { cusolverDnDestroyParams(params); }
  DenseMatrixCustom(const DenseMatrixCustom&) = delete;
  DenseMatrixCustom& operator=(const DenseMatrixCustom&) = delete;

  void iterateTolerance() override {
    ++levelFromLeaves;
    // Use alpha + gamma = leafRank to evaluate the model from the leaf rank.
    const double rank = leafRank + beta * levelFromLeaves + gamma * (std::ldexp(1., levelFromLeaves) - 1.);
    // Treat values within floating-point roundoff of an integer as that integer.
    const double roundoff = 8. * std::numeric_limits<double>::epsilon() * std::max(1., std::abs(rank));
    const double next = std::ceil(rank - roundoff);
    if (!std::isfinite(next) || next < 1. || next > double(std::numeric_limits<int>::max()))
      throw std::overflow_error("Iterated RSVD rank must fit a positive int");
    K = static_cast<int>(next);
  }

  double svdFlops(long long rows, long long cols) const override {
    return hssGesvdFlops<T>(rows, cols);
  }

protected:
  void compressImpl(std::vector<long long>& recipe, std::vector<T>& basis,
                    ncclComm_t ncclPrime, ncclComm_t ncclSub) override {
    if (K <= 0 || oversampling < 0 || power_iters < 0)
      throw std::invalid_argument("RSVD requires positive K and nonnegative oversampling/power_iters");
    // Deliberately do not consult DenseMatrix::eps or read the singular values.
    std::unique_ptr<Workspace> scratch;
    compressWith(recipe, basis, ncclPrime, ncclSub,
      [&](int rows, int cols, DeviceScalar* block, thrust::device_vector<DeviceScalar>& deviceBasis) {
        if (static_cast<long long>(K) + oversampling >= std::min(rows, cols))
          throw std::invalid_argument("RSVD requires K + oversampling < min(block rows, block cols); K=" +
            std::to_string(K) + ", oversampling=" + std::to_string(oversampling) +
            ", rows=" + std::to_string(rows) + ", cols=" + std::to_string(cols));
        if (!scratch) scratch = std::make_unique<Workspace>();
        auto& work = *scratch;
        // GESVDR overwrites its input; preserve A for the A*V product.
        work.input.resize(static_cast<size_t>(rows) * cols);
        copyDevice(deviceData(work.input), block, work.input.size(), stream);
        work.singularValues.resize(std::min(rows, cols)); // API output storage; values are never read.
        work.left.resize(static_cast<size_t>(rows) * K);
        const auto offset = deviceBasis.size();
        deviceBasis.resize(offset + static_cast<size_t>(cols) * K);
        auto* right = deviceData(deviceBasis) + offset;
        size_t deviceBytes = 0, hostBytes = 0;
        CUSOLVER_CHECK(cusolverDnXgesvdr_bufferSize(solver, params, 'N', 'S', rows, cols, K,
          oversampling, power_iters, hssCudaType<T>, deviceData(work.input), rows,
          CUDA_R_64F, deviceData(work.singularValues), hssCudaType<T>, nullptr, rows,
          hssCudaType<T>, right, cols, hssCudaType<T>, &deviceBytes, &hostBytes));
        work.deviceWork.resize(deviceBytes);
        work.hostWork.resize(hostBytes);
        CUSOLVER_CHECK(cusolverDnXgesvdr(solver, params, 'N', 'S', rows, cols, K,
          oversampling, power_iters, hssCudaType<T>, deviceData(work.input), rows,
          CUDA_R_64F, deviceData(work.singularValues), hssCudaType<T>, nullptr, rows,
          hssCudaType<T>, right, cols, hssCudaType<T>, deviceData(work.deviceWork), deviceBytes,
          work.hostWork.data(), hostBytes, deviceData(work.info)));
        int info = 0;
        copyToHost(&info, deviceData(work.info), sizeof(info), stream);
        if (info != 0) throw std::runtime_error("cusolverDnXgesvdr returned info=" + std::to_string(info));
        multiplyRightBasis(blas, rows, cols, K, block, right, deviceData(work.left));
        copyDevice(block, deviceData(work.left), work.left.size(), stream);
        return K; // Fixed rank, independent of the (potentially inaccurate) S.
      });
  }
};

template <class T>
static void runBenchmark(long long Nbody, long long leaf_size, int rank_leaves, int oversampling,
                         int power_iters, std::optional<double> beta, double gamma, const std::string& csvPath, const matrix_kernel::Kernel& kernel) {
  runHssBenchmark<DenseMatrixCustom<T>>("HSS cuSOLVER RSVD", Nbody, leaf_size, csvPath, kernel,
    [](DenseMatrixCustom<T>&) {},
    [rank_leaves](const DenseMatrixCustom<T>& matrix) {
      hss_report::field("Leaf rank", rank_leaves);
      hss_report::field("Final rank parameter", matrix.K);
      hss_report::field("Oversampling", matrix.oversampling);
      hss_report::field("Power iterations", matrix.power_iters);
      hss_report::field("Alpha", matrix.alpha);
      hss_report::field("Beta", matrix.beta);
      hss_report::field("Gamma", matrix.gamma);
    }, rank_leaves, oversampling, power_iters, beta, gamma);
}

static void runBenchmark(int argc, char* argv[]) {
  long long Nbody = 2048, leaf_size = 512;
  int rank_leaves = 200, oversampling = 0, power_iters = 0;
  std::optional<double> beta;
  double gamma = 0.;
  std::string csvPath;
  matrix_kernel::Kernel kernel;
  const char precision = parseHssArguments(argc, argv, csvPath, kernel,
    hssOption("N", Nbody), hssOption("leaf_size", leaf_size), hssOption("K", rank_leaves), hssOption("oversampling", oversampling),
    hssOption("piters", power_iters), hssOption("beta", beta), hssOption("gamma", gamma));
  if (rank_leaves <= 0 || oversampling < 0 || power_iters < 0)
    throw std::invalid_argument("Require positive K and nonnegative oversampling and piters");
  if ((beta && !std::isfinite(*beta)) || !std::isfinite(gamma))
    throw std::invalid_argument("Require finite beta and gamma");
  if (precision == 'D') runBenchmark<double>(Nbody, leaf_size, rank_leaves, oversampling, power_iters, beta, gamma, csvPath, kernel);
  else runBenchmark<std::complex<double>>(Nbody, leaf_size, rank_leaves, oversampling, power_iters, beta, gamma, csvPath, kernel);
}

} // namespace

int main(int argc, char* argv[]) try {
  MPI_Init(&argc, &argv);
  runBenchmark(argc, argv);
  MPI_Finalize();
  return 0;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  MPI_Abort(MPI_COMM_WORLD, 1);
  return 1;
}
