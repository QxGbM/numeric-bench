#include <blr_commons.hpp>
#include <kblas.h>

namespace {

static inline void checkKblas(int status, const char* operation) {
  if (status != KBLAS_Success)
    throw std::runtime_error(std::string(operation) + ": " + kblasGetErrorString(status) +
                             " (status " + std::to_string(status) + ")");
}

class BlockedDenseCustom : public BlockedDense<double> {
  struct Workspace {
    thrust::device_vector<double> input, u, v, s, deviceNorms;
    std::vector<double> singularValues, norms;
  };

  const int rankCap;
  kblasHandle_t handle = nullptr;
  kblasRandState_t state = nullptr;

  int batchRank(double eps) const {
    const int storageRank = (checkedInt(tileSize()) - 1) / (tile_rows + tile_cols);
    return eps > 0. ? std::min(rankCap, storageRank) : 0;
  }

  void storeDense(BLR<double>& result, std::size_t index, int rows, int cols, const double* tile) const {
    result.dims[index] = {rows, cols, std::min(rows, cols)};
    auto& dense = result.U[index];
    dense.resize(static_cast<std::size_t>(rows) * cols);
    copyRectangle(deviceData(dense), rows, tile, tile_rows, rows, cols, cudaMemcpyDeviceToDevice, stream);
  }

  void compressBatch(BLR<double>& result, const std::vector<long long>& offsets, long long firstCell,
                     std::size_t begin, int count, int rank, double eps, Workspace& work) const {
    const int strideA = checkedInt(tileSize());
    const int strideU = tile_rows * rank, strideV = tile_cols * rank;
    const int strideS = std::min(tile_rows, tile_cols);
    const auto* tiles = deviceData(A) + begin * strideA;

    // Include the zero padding in each norm so all batch members have the same shape.
    // Queue the norms on the device and download them together.
    const auto normBlas = kblasGetCublasHandle(handle);
    checkBlas(cublasSetPointerMode(normBlas, CUBLAS_POINTER_MODE_DEVICE));
    for (int b = 0; b < count; ++b)
      checkBlas(cublasDnrm2(normBlas, strideA, tiles + static_cast<std::size_t>(b) * strideA,
                            1, deviceData(work.deviceNorms) + b));
    checkBlas(cublasSetPointerMode(normBlas, CUBLAS_POINTER_MODE_HOST));
    checkCuda(cudaMemcpyAsync(work.norms.data(), deviceData(work.deviceNorms), count * sizeof(double),
                              cudaMemcpyDeviceToHost, stream));

    if (rank > 0) {
      // Factor a copy and keep the original tiles available for dense fallback.
      auto* input = deviceData(work.input);
      copyDevice(input, tiles, static_cast<std::size_t>(count) * strideA, stream);
      checkKblas(kblasDsvd_full_batch_strided(handle, tile_rows, tile_cols, rank,
        input, tile_rows, strideA, deviceData(work.s), strideS, deviceData(work.u), tile_rows, strideU,
        deviceData(work.v), tile_cols, strideV, SVD_random, state, count), "kblasDsvd_full_batch_strided");
      copyToHost(work.singularValues.data(), deviceData(work.s),
                 static_cast<std::size_t>(count) * strideS * sizeof(double), stream);
    } else {
      checkCuda(cudaStreamSynchronize(stream));
    }

    for (int b = 0; b < count; ++b) {
      const std::size_t index = begin + b;
      const long long row = firstCell + index / gridN;
      const int col = index % gridN;
      const int rows = checkedInt(offsets[row + 1] - offsets[row]);
      const int cols = checkedInt(offsets[col + 1] - offsets[col]);
      const double norm = work.norms[b];
      if (!std::isfinite(norm)) throw std::runtime_error("Nonfinite BLR tile norm");
      if (norm == 0.) {
        result.dims[index] = {rows, cols, 0};
        continue;
      }
      if (rank == 0 || (static_cast<long long>(rows) + cols) * rank >= static_cast<long long>(rows) * cols ||
          !rsvdMeetsTolerance(norm, work.singularValues.data() + static_cast<std::size_t>(b) * strideS, rank, eps)) {
        storeDense(result, index, rows, cols, tiles + static_cast<std::size_t>(b) * strideA);
        continue;
      }

      // KBLAS returns U and A^T*U, with the singular values already absorbed in the right factor.
      result.dims[index] = {rows, cols, rank};
      auto& u = result.U[index];
      auto& v = result.V[index];
      u.resize(static_cast<std::size_t>(rows) * rank);
      v.resize(static_cast<std::size_t>(cols) * rank);
      copyRectangle(deviceData(u), rows, deviceData(work.u) + static_cast<std::size_t>(b) * strideU,
                    tile_rows, rows, rank, cudaMemcpyDeviceToDevice, stream);
      copyRectangle(deviceData(v), cols, deviceData(work.v) + static_cast<std::size_t>(b) * strideV,
                    tile_cols, cols, rank, cudaMemcpyDeviceToDevice, stream);
    }
    checkCuda(cudaStreamSynchronize(stream));
  }

public:
  BlockedDenseCustom(int tileRows, int tileCols, int localCells, int leafCells,
                     cublasHandle_t blas, cusolverDnHandle_t solver, cudaStream_t stream, int rank)
    : BlockedDense(tileRows, tileCols, localCells, leafCells, blas, solver, stream), rankCap(rank) {
    checkKblas(kblasCreate(&handle), "kblasCreate");
    try {
      kblasSetStream(handle, stream);
      checkCuda(cudaGetLastError());
      checkKblas(kblasInitRandState(handle, &state, 32768, 0), "kblasInitRandState");
    } catch (...) {
      if (state) kblasDestroyRandState(state);
      kblasDestroy(&handle);
      throw;
    }
  }

  ~BlockedDenseCustom() override {
    kblasDestroyRandState(state);
    kblasDestroy(&handle);
  }

  BlockedDenseCustom(const BlockedDenseCustom&) = delete;
  BlockedDenseCustom& operator=(const BlockedDenseCustom&) = delete;

  void reportOptions() const { blr_report::field("Rank cap", rankCap); }

  double svdFlops(int, int, int, double tolerance) const {
    return batchRank(tolerance) > 0 ? blrGesvdFlops<double>(tile_rows, tile_cols) : 0.;
  }

  BLR<double> toBLR(const std::vector<long long>& offsets, long long firstCell, double eps) override {
    if (gridM > 0 && A.empty())
      throw std::logic_error("BlockedDense tile storage has already been consumed");
    if (!std::isfinite(eps) || eps < 0.)
      throw std::invalid_argument("SVD tolerance must be finite and nonnegative");

    BLR<double> result(gridM, gridN, blas, stream);
    if (gridM == 0) return result;

    // Rank must save storage on the padded shape. Check actual dimensions before storing factors.
    const int strideA = checkedInt(tileSize());
    const int rank = batchRank(eps);
    const int maxBatch = gridM > 1 ? gridN : std::max(firstCell, gridN - 1 - firstCell);
    Workspace work;
    work.deviceNorms.resize(maxBatch);
    work.norms.resize(maxBatch);
    const bool usesRsvd = maxBatch > 0 && rank > 0;
    if (usesRsvd) {
      // KBLAS uses int offsets for some strides and workspace intermediates.
      const long long sketchElements = (tile_rows + 2LL * tile_cols + rank + 1) * rank;
      checkedInt(static_cast<long long>(strideA) * maxBatch);
      checkedInt(sketchElements * maxBatch);
      kblasDsvd_full_batch_wsquery(handle, tile_rows, tile_cols, rank, maxBatch, SVD_random);
      checkKblas(kblasAllocateWorkspace(handle), "kblasAllocateWorkspace");
      work.input.resize(static_cast<std::size_t>(strideA) * maxBatch);
      work.u.resize(static_cast<std::size_t>(tile_rows) * rank * maxBatch);
      work.v.resize(static_cast<std::size_t>(tile_cols) * rank * maxBatch);
      const auto singularCount = static_cast<std::size_t>(std::min(tile_rows, tile_cols)) * maxBatch;
      work.s.resize(singularCount);
      work.singularValues.resize(singularCount);
    }

    std::size_t diagonal = firstCell;
    const std::size_t diagonalStride = static_cast<std::size_t>(gridN) + 1;
    for (std::size_t begin = 0; begin < result.dims.size();) {
      if (begin == diagonal) {
        const int rows = checkedInt(offsets[firstCell + begin / gridN + 1] - offsets[firstCell + begin / gridN]);
        storeDense(result, begin, rows, rows, deviceData(A) + begin * strideA);
        ++begin;
        diagonal += diagonalStride;
      } else {
        const std::size_t end = std::min(diagonal, result.dims.size());
        compressBatch(result, offsets, firstCell, begin, checkedInt(end - begin), rank, eps, work);
        begin = end;
      }
    }
    checkCuda(cudaStreamSynchronize(stream));
    if (usesRsvd) checkKblas(kblasFreeWorkspace(handle), "kblasFreeWorkspace");
    thrust::device_vector<double>{}.swap(A);
    return result;
  }
};

}  // namespace

int main(int argc, char* argv[]) try {
  MPI_Init(&argc, &argv);
  int rank = 200;
  BlrOptions defaults;
  defaults.data = 'D';
  defaults.eps = 1e-6;
  const auto options = parseBlrArguments(argc, argv, {{"K", rank}}, defaults);
  if (options.data != 'D') throw std::invalid_argument("KBLAS BLR requires real FP64 (data=D)");
  if (options.leafSize > 1024) throw std::invalid_argument("KBLAS BLR requires leaf_size <= 1024");
  if (options.n > 0 && options.n <= std::numeric_limits<int>::max() && options.leafSize > 0) {
    // The shared tree treats leaf_size as a target, so actual leaves can be larger.
    const long long leaves = 1LL << blrTreeLevels(options.n, options.leafSize);
    if ((options.n + leaves - 1) / leaves > 1024)
      throw std::invalid_argument("KBLAS FP64 batched QR requires actual tile dimensions <= 1024; lower leaf_size");
  }
  if (rank <= 0) throw std::invalid_argument("KBLAS BLR requires positive K");
  const bool passed = runBlrBenchmark<BlockedDenseCustom>(options, "BLR KBLAS RSVD", rank);
  MPI_Finalize();
  return passed ? EXIT_SUCCESS : EXIT_FAILURE;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  MPI_Abort(MPI_COMM_WORLD, 1);
  return 1;
}
