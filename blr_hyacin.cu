#include <blr_commons.hpp>
#include <hyacin.h>

namespace {

template <class T>
class BlockedDenseCustom : public BlockedDense<T> {
  using Base = BlockedDense<T>;
  using DeviceScalar = BlrDeviceScalar<T>;
  hyacinHandle_t handle{};

public:
  BlockedDenseCustom(std::int32_t tileRows, std::int32_t tileCols, std::int32_t localCells,
                     std::int32_t leafCells, cublasHandle_t blas, cusolverDnHandle_t solver,
                     cudaStream_t stream)
    : Base(tileRows, tileCols, localCells, leafCells, blas, solver, stream) {
    handle.cudaStream = stream;
    handle.cublasHandle = blas;
    handle.cusolverHandle = solver;
    // Each rank compresses its own tiles locally.
    handle.ncclComm = nullptr;
    try {
      hyacinCreate(&handle);
    } catch (...) {
      hyacinDestroy(&handle);
      throw;
    }
    if (handle.cudaStream != stream || handle.cublasHandle != blas || handle.cusolverHandle != solver) {
      hyacinDestroy(&handle);
      throw std::runtime_error("Hyacin replaced the borrowed BLR stream or library handles");
    }
  }

  ~BlockedDenseCustom() override { hyacinDestroy(&handle); }
  BlockedDenseCustom(const BlockedDenseCustom&) = delete;
  BlockedDenseCustom& operator=(const BlockedDenseCustom&) = delete;

protected:
  BLR<T> toBLRImpl(const std::vector<long long>& leafOffsets, long long firstCell, double tolerance) override {
    thrust::device_vector<double> singularValues;
    thrust::device_vector<DeviceScalar> basis;
    auto result = this->toBLRWith(leafOffsets, firstCell, tolerance,
      [&](int rows, int cols, const DeviceScalar* tile, double eps) {
        const int fullRank = std::min(rows, cols);
        singularValues.resize(fullRank);
        basis.resize(static_cast<std::size_t>(cols) * fullRank);
        return hyacinTsvdFitSegmentN(&handle, eps, 'N', rows, cols, fullRank, tile, this->tile_rows,
          deviceData(singularValues), deviceData(basis), cols, rows, blrComplex<T> ? HYACIN_F64_COMPLEX : HYACIN_F64);
      },
      [&](int rows, int cols, int rank, const DeviceScalar* tile, DeviceScalar* left,
          DeviceScalar* right) {
        const auto* v = deviceData(basis);
        if constexpr (blrComplex<T>) {
          const cuDoubleComplex one = make_cuDoubleComplex(1., 0.), zero{};
          checkBlas(cublasZgemm(this->blas, CUBLAS_OP_N, CUBLAS_OP_N, rows, rank, cols, &one,
                                tile, this->tile_rows, v, cols, &zero, left, rows));
        } else {
          const double one = 1., zero = 0.;
          checkBlas(cublasDgemm(this->blas, CUBLAS_OP_N, CUBLAS_OP_N, rows, rank, cols, &one,
                                tile, this->tile_rows, v, cols, &zero, left, rows));
        }
        copyDevice(right, v, static_cast<std::size_t>(cols) * rank, this->stream);
      });
    hyacinSync_TimerSegments(&handle, nullptr, 0);
    return result;
  }
};

}  // namespace

int main(int argc, char* argv[]) try {
  MPI_Init(&argc, &argv);
  const bool passed = runBenchmark<BlockedDenseCustom>(argc, argv, "BLR Hyacin");
  MPI_Finalize();
  return passed ? EXIT_SUCCESS : EXIT_FAILURE;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  MPI_Abort(MPI_COMM_WORLD, 1);
  return 1;
}
