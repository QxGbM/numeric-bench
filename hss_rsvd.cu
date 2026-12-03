#include <hss_common.hpp>

#include <array>

namespace {

static std::array<double, 3> readRankConfig(const std::string& path) {
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  std::array<double, 3> coefficients{};
  if (rank == 0) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("Cannot open RSVD config: " + path);
    constexpr std::array<std::string_view, 3> keys{"K", "beta", "gamma"};
    std::array<bool, 3> seen{};
    const auto trim = [](std::string_view value) {
      constexpr std::string_view whitespace = " \t\r";
      const auto first = value.find_first_not_of(whitespace);
      return first == std::string_view::npos ? std::string_view{} :
        value.substr(first, value.find_last_not_of(whitespace) - first + 1);
    };
    std::string line;
    while (std::getline(input, line)) {
      const auto entry = trim(std::string_view(line).substr(0, line.find('#')));
      if (entry.empty()) continue;
      const auto equals = entry.find('=');
      const auto key = trim(entry.substr(0, equals));
      const auto found = std::find(keys.begin(), keys.end(), key);
      if (equals == std::string_view::npos || found == keys.end())
        throw std::invalid_argument("Invalid entry in RSVD config " + path + ": " + line);
      const auto index = static_cast<size_t>(found - keys.begin());
      if (seen[index])
        throw std::invalid_argument("Duplicate key in RSVD config " + path + ": " + std::string(key));
      const auto value = trim(entry.substr(equals + 1));
      if (key == "K") {
        int leafRank;
        parseHssValue(value, leafRank);
        coefficients[index] = leafRank; // An int fits exactly in the broadcast's double array.
      } else {
        parseHssValue(value, coefficients[index]);
      }
      seen[index] = true;
    }
    if (input.bad()) throw std::runtime_error("Cannot read RSVD config: " + path);
    if (std::find(seen.begin(), seen.end(), false) != seen.end())
      throw std::invalid_argument("RSVD config requires K, beta, and gamma: " + path);
  }
  MPI_Bcast(coefficients.data(), coefficients.size(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
  return coefficients;
}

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
  int oversampling = 0, power_iters = 0;
  std::optional<int> leafRankOption;
  std::optional<double> beta, gammaOption;
  std::string csvPath, configPath;
  matrix_kernel::Kernel kernel;
  const char precision = parseHssArguments(argc, argv, csvPath, kernel,
    hssOption("N", Nbody), hssOption("leaf_size", leaf_size), hssOption("K", leafRankOption), hssOption("oversampling", oversampling),
    hssOption("piters", power_iters), hssOption("beta", beta), hssOption("gamma", gammaOption), hssOption("config", configPath));
  int rank_leaves = leafRankOption.value_or(200);
  double gamma = gammaOption.value_or(0.);
  if (!configPath.empty()) {
    if (leafRankOption || beta || gammaOption)
      throw std::invalid_argument("Use config= without K=, beta=, or gamma=");
    const auto [configK, configBeta, configGamma] = readRankConfig(configPath);
    rank_leaves = static_cast<int>(configK);
    beta = configBeta;
    gamma = configGamma;
  }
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
