#pragma once

#include <matrix_kernel.hpp>

#include <cublas_v2.h>
#include <cuda_runtime_api.h>
#include <cusolverDn.h>
#include <mpi.h>
#include <thrust/device_ptr.h>
#include <thrust/device_vector.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <iomanip>
#include <initializer_list>
#include <iostream>
#include <sstream>
#include <iterator>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace blr_report {

template <class... Values>
static inline void field(std::string_view label, const Values&... values) {
  std::cout << std::left << std::setw(22) << label << std::right << ": ";
  (std::cout << ... << values) << '\n';
}

static inline void problem(std::string_view benchmark, int ranks, long long order, long long leafSize, char data,
                           const char* kernel) {
  field("Benchmark", benchmark);
  field("MPI ranks", ranks);
  field("Matrix order", order);
  field("Leaf size", leafSize);
  field("Data", data);
  field("Kernel", kernel);
}

template <class ReportOptions>
static inline void results(double tolerance, ReportOptions reportOptions, long long leafCells,
                           long long minCellsPerRank, long long maxCellsPerRank, long long compressedTiles,
                           unsigned long long stored, unsigned long long dense, double error,
                           double constructionTime, double compressionTime, double compressedMatvecTime, double denseMatvecTime,
                           double totalSvdFlops, double maxRankSvdFlops) {
  std::ostringstream storagePercent;
  storagePercent << std::fixed << std::setprecision(2) << 100. * stored / dense;
  field("SVD tolerance", tolerance);
  reportOptions();
  field("Leaf cells", leafCells);
  field("Leaf cells per rank", minCellsPerRank, '-', maxCellsPerRank);
  field("Compressed tiles", compressedTiles, " / ", leafCells * leafCells);
  field("Scalars stored", stored, " / ", dense, " (", storagePercent.str(), "%)");
  field("Matvec relative err", error);
  field("Construction time (s)", constructionTime);
  field("Compression max (s)", compressionTime);
  field("Compressed matvec (s)", compressedMatvecTime);
  field("Dense matvec (s)", denseMatvecTime);
  field("GESVD-equiv FLOPs sum", totalSvdFlops);
  field("GESVD-equiv FLOPs max", maxRankSvdFlops);
}

}  // namespace blr_report

// Both complex types store two adjacent doubles in real, imaginary order.
static_assert(sizeof(std::complex<double>) == sizeof(cuDoubleComplex));
static_assert(sizeof(cuDoubleComplex) == 2 * sizeof(double));

template <class T>
constexpr bool blrComplex = std::is_same_v<T, std::complex<double>>;

// Two thin bases (JOBU=O/S, JOBVT=S). Use the cheaper Golub-Reinsch reference
// path of direct bidiagonalization or QR followed by SVD of R.
template <class T>
static inline double blrGesvdFlops(int rows, int cols) {
  const double m = std::max(rows, cols), n = std::min(rows, cols);
  const double scalarFactor = blrComplex<T> ? 4. : 1.;
  const double mn2 = m * n * n, n3 = n * n * n;
  return scalarFactor * std::min(12. * mn2 + (16. / 3.) * n3, 6. * mn2 + 16. * n3);
}

template <class T>
using BlrDeviceScalar = std::conditional_t<blrComplex<T>, cuDoubleComplex, double>;

template <class T>
static inline T* deviceData(thrust::device_vector<T>& data) {
  return thrust::raw_pointer_cast(data.data());
}

template <class T>
static inline const T* deviceData(const thrust::device_vector<T>& data) {
  return thrust::raw_pointer_cast(data.data());
}

static inline int checkedInt(long long n) {
  if (n < 0 || n > std::numeric_limits<int>::max())
    throw std::overflow_error("Dense matrix dimension exceeds the library's int range");
  return static_cast<int>(n);
}

// Compare the estimated Frobenius tail against the original tile norm.
static inline bool rsvdMeetsTolerance(double norm, const double* singularValues, int rank, double eps) {
  long double captured = 0.;
  for (int i = 0; i < rank; ++i) {
    const double s = singularValues[i];
    if (!std::isfinite(s) || s < 0.) throw std::runtime_error("Invalid RSVD singular value");
    const long double scaled = static_cast<long double>(s) / norm;
    captured += scaled * scaled;
  }
  return std::sqrt(std::max(0.L, 1.L - captured)) <= eps;
}

static inline void checkCuda(cudaError_t status) {
  if (status != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(status));
}

static inline void checkBlas(cublasStatus_t status) {
  if (status != CUBLAS_STATUS_SUCCESS)
    throw std::runtime_error(cublasGetStatusString(status));
}

static inline void checkSolver(cusolverStatus_t status, const char* operation) {
  if (status != CUSOLVER_STATUS_SUCCESS)
    throw std::runtime_error(std::string(operation) + " failed with status " + std::to_string(status));
}

static inline void copyToHost(void* dst, const void* src, size_t bytes, cudaStream_t stream) {
  if (bytes == 0) return;
  checkCuda(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, stream));
  checkCuda(cudaStreamSynchronize(stream));
}

template <class T>
static inline void copyDevice(T* dst, const T* src, size_t count, cudaStream_t stream) {
  if (count > 0 && dst != src)
    checkCuda(cudaMemcpyAsync(dst, src, count * sizeof(T), cudaMemcpyDeviceToDevice, stream));
}

template <class Dst, class Src>
static inline void copyRectangle(Dst* dst, long long dstStride, const Src* src, long long srcStride,
                                 long long rows, long long cols, cudaMemcpyKind kind, cudaStream_t stream) {
  static_assert(sizeof(Dst) == sizeof(Src));
  checkCuda(cudaMemcpy2DAsync(dst, dstStride * sizeof(Dst), src, srcStride * sizeof(Src),
                             rows * sizeof(Dst), cols, kind, stream));
}

template <class T>
static inline void copyTileToHost(T* dst, const BlrDeviceScalar<T>* src, int rows, int cols,
                                 int srcStride, cudaStream_t stream) {
  copyRectangle(dst, rows, src, srcStride, rows, cols, cudaMemcpyDeviceToHost, stream);
}

template <class DeviceScalar>
static inline void adjointBlock(cublasHandle_t blas, const DeviceScalar* src,
                                long long rows, long long cols, long long srcStride,
                                DeviceScalar* dst, long long dstStride) {
  if constexpr (std::is_same_v<DeviceScalar, double>) {
    const double one = 1., zero = 0.;
    checkBlas(cublasDgeam_64(blas, CUBLAS_OP_T, CUBLAS_OP_N, cols, rows, &one, src, srcStride,
                             &zero, dst, dstStride, dst, dstStride));
  } else {
    const cuDoubleComplex one = make_cuDoubleComplex(1., 0.), zero{};
    checkBlas(cublasZgeam_64(blas, CUBLAS_OP_C, CUBLAS_OP_N, cols, rows, &one, src, srcStride,
                             &zero, dst, dstStride, dst, dstStride));
  }
}

// Apply a matrix or its adjoint. The output is accumulated when add is true.
template <class DeviceScalar>
static inline void tileGemv(cublasHandle_t blas, bool adjoint, int rows, int cols, int lda,
                            const DeviceScalar* tile, const DeviceScalar* x, DeviceScalar* y, bool add) {
  if constexpr (std::is_same_v<DeviceScalar, double>) {
    const double one = 1., beta = add ? 1. : 0.;
    checkBlas(cublasDgemv(blas, adjoint ? CUBLAS_OP_T : CUBLAS_OP_N, rows, cols,
                          &one, tile, lda, x, 1, &beta, y, 1));
  } else {
    const cuDoubleComplex one = make_cuDoubleComplex(1., 0.), beta = add ? one : cuDoubleComplex{};
    checkBlas(cublasZgemv(blas, adjoint ? CUBLAS_OP_C : CUBLAS_OP_N, rows, cols,
                          &one, tile, lda, x, 1, &beta, y, 1));
  }
}

extern "C" void dgemv_(const char*, const int*, const int*, const double*, const double*,
                        const int*, const double*, const int*, const double*, double*, const int*) noexcept;
extern "C" void zgemv_(const char*, const int*, const int*, const std::complex<double>*, const std::complex<double>*,
                        const int*, const std::complex<double>*, const int*, const std::complex<double>*,
                        std::complex<double>*, const int*) noexcept;

template <class T>
static inline void hostTileGemv(bool adjoint, int rows, int cols, const T* tile, const T* x, T* y, bool add) {
  const char op = adjoint ? (blrComplex<T> ? 'C' : 'T') : 'N';
  const int inc = 1;
  const T one(1.), beta(add ? 1. : 0.);
  if constexpr (blrComplex<T>)
    zgemv_(&op, &rows, &cols, &one, tile, &rows, x, &inc, &beta, y, &inc);
  else
    dgemv_(&op, &rows, &cols, &one, tile, &rows, x, &inc, &beta, y, &inc);
}

template <class T>
struct SvdValues {
  using DeviceScalar = BlrDeviceScalar<T>;
  thrust::device_vector<double> device;
  std::vector<double> host;
  thrust::device_vector<DeviceScalar> diagonal;
  std::vector<T> diagonalHost;
};

template <class T>
struct SvdWorkspace {
  thrust::device_vector<BlrDeviceScalar<T>> vh, work;
  thrust::device_vector<int> info;
  SvdValues<T> singularValues;
  std::vector<double> tails;

  SvdWorkspace() : info(1) {}
};

// GESVD overwrites input with the left singular vectors of the packed m-by-n matrix.
template <class T>
static inline void factorizeSvd(cusolverDnHandle_t solver, int m, int n, BlrDeviceScalar<T>* input,
                                SvdWorkspace<T>& scratch, cudaStream_t stream) {
  int lwork = 0;
  if constexpr (blrComplex<T>)
    checkSolver(cusolverDnZgesvd_bufferSize(solver, m, n, &lwork), "cusolverDnZgesvd_bufferSize");
  else
    checkSolver(cusolverDnDgesvd_bufferSize(solver, m, n, &lwork), "cusolverDnDgesvd_bufferSize");

  scratch.vh.resize(static_cast<size_t>(n) * n);
  scratch.work.resize(lwork);
  scratch.singularValues.device.resize(n);
  scratch.singularValues.host.resize(n);
  auto* s = deviceData(scratch.singularValues.device);
  auto* vh = deviceData(scratch.vh);
  auto* work = deviceData(scratch.work);
  auto* infoDevice = deviceData(scratch.info);
  if constexpr (blrComplex<T>)
    checkSolver(cusolverDnZgesvd(solver, 'O', 'S', m, n, input, m, s, nullptr, 1, vh, n,
                                 work, lwork, nullptr, infoDevice), "cusolverDnZgesvd");
  else
    checkSolver(cusolverDnDgesvd(solver, 'O', 'S', m, n, input, m, s, nullptr, 1, vh, n,
                                 work, lwork, nullptr, infoDevice), "cusolverDnDgesvd");

  int info;
  checkCuda(cudaMemcpyAsync(&info, infoDevice, sizeof(info), cudaMemcpyDeviceToHost, stream));
  copyToHost(scratch.singularValues.host.data(), s, n * sizeof(double), stream);
  if (info != 0)
    throw std::runtime_error("cuSOLVER GESVD returned info " + std::to_string(info));
}

template <class T>
static inline void scaleSvdColumns(cublasHandle_t blas, int rows, int rank, const BlrDeviceScalar<T>* input,
                                   BlrDeviceScalar<T>* output, SvdValues<T>& values, cudaStream_t stream) {
  if constexpr (blrComplex<T>) {
    values.diagonalHost.assign(values.host.begin(), values.host.begin() + rank);
    values.diagonal.resize(rank);
    auto* diagonal = deviceData(values.diagonal);
    checkCuda(cudaMemcpyAsync(diagonal, values.diagonalHost.data(), rank * sizeof(BlrDeviceScalar<T>),
                              cudaMemcpyHostToDevice, stream));
    checkBlas(cublasZdgmm(blas, CUBLAS_SIDE_RIGHT, rows, rank, input, rows, diagonal, 1, output, rows));
  } else {
    checkBlas(cublasDdgmm(blas, CUBLAS_SIDE_RIGHT, rows, rank, input, rows,
                          deviceData(values.device), 1, output, rows));
  }
}

template <class T>
class BLR {
public:
  const std::int32_t gridM, gridN;
  std::vector<std::array<std::int32_t, 3>> dims;
  // Tiles are U * V^H. Dense tiles occupy only the U buffer.
  std::vector<std::size_t> UPrefixes, VPrefixes;
  std::vector<T> U, V;

  BLR(std::int32_t localCells, std::int32_t leafCells);
  void recordTile(std::size_t index, int rows, int cols, int rank);
  void matVec(const std::vector<long long>& leafOffsets, long long firstCell,
              const T* x, T* localY) const;
};

// Reuse packed device storage for consecutive off-diagonal tiles.
template <class T>
class BlrFactorBatch {
  using DeviceScalar = BlrDeviceScalar<T>;
  BLR<T>& result;
  cudaStream_t stream;
  thrust::device_vector<DeviceScalar> u, v;

  DeviceScalar* append(thrust::device_vector<DeviceScalar>& buffer, std::size_t offset, std::size_t end) {
    if (offset == end) return nullptr;
    if (end > buffer.size()) {
      // Finish queued writes before Thrust can move the packed data.
      checkCuda(cudaStreamSynchronize(stream));
      buffer.resize(std::max(end, buffer.size() + buffer.size() / 2), thrust::no_init);
    }
    return deviceData(buffer) + offset;
  }

  void download(std::vector<T>& host, const thrust::device_vector<DeviceScalar>& packed, std::size_t end) const {
    const std::size_t begin = host.size();
    if (begin == end) return;
    host.resize(end);
    checkCuda(cudaMemcpyAsync(host.data() + begin, deviceData(packed), (end - begin) * sizeof(T),
                              cudaMemcpyDeviceToHost, stream));
  }

public:
  BlrFactorBatch(BLR<T>& result, cudaStream_t stream) : result(result), stream(stream) {}

  std::pair<DeviceScalar*, DeviceScalar*> append(std::size_t index, int rows, int cols, int rank) {
    result.recordTile(index, rows, cols, rank);
    const auto uBegin = result.U.size(), vBegin = result.V.size();
    return {append(u, result.UPrefixes[index] - uBegin, result.UPrefixes[index + 1] - uBegin),
            append(v, result.VPrefixes[index] - vBegin, result.VPrefixes[index + 1] - vBegin)};
  }

  void download(std::size_t end) const {
    download(result.U, u, result.UPrefixes[end]);
    download(result.V, v, result.VPrefixes[end]);
    checkCuda(cudaStreamSynchronize(stream));
  }
};

template <class T>
class BlockedDense {
public:
  using Scalar = T;
  using DeviceScalar = BlrDeviceScalar<T>;
  static_assert(std::is_same_v<T, double> || blrComplex<T>);

  const std::int32_t tile_rows, tile_cols, gridM, gridN;
  // Zero-padded column-major tiles, stored in tile-row order with gridN tiles per row.
  thrust::device_vector<DeviceScalar> A;

  // The caller owns the handles and keeps cuBLAS and cuSOLVER bound to the stream.
  BlockedDense(std::int32_t tileRows, std::int32_t tileCols, std::int32_t localCells, std::int32_t leafCells,
               cublasHandle_t blas, cusolverDnHandle_t solver, cudaStream_t stream);
  std::size_t tileSize() const;
  void matVec(const std::vector<long long>& leafOffsets, long long firstCell,
              const T* x, T* localY) const;
  // Consumes the dense tile storage after building the BLR matrix.
  BLR<T> toBLR(const std::vector<long long>& leafOffsets, long long firstCell, double tolerance);
  double compressionTime() const { return compressionSeconds; }
  double svdFlops(int rows, int cols, int, double) const { return blrGesvdFlops<T>(rows, cols); }
  virtual ~BlockedDense() = default;
  void reportOptions() const {}

protected:
  virtual BLR<T> toBLRImpl(const std::vector<long long>& leafOffsets, long long firstCell, double tolerance);
  // The first callback fits a tile; the second stores factors only if they save space.
  template <class FitTile, class StoreFactors>
  BLR<T> toBLRWith(const std::vector<long long>& leafOffsets, long long firstCell, double tolerance,
                FitTile fitTile, StoreFactors storeFactors);
  template <class PackBatch>
  BLR<T> toBLRByBatch(const std::vector<long long>& leafOffsets, long long firstCell, double tolerance,
                      PackBatch packBatch);
  const cublasHandle_t blas;
  const cusolverDnHandle_t solver;
  const cudaStream_t stream;
  double compressionSeconds = 0.;
};

template <class T>
BLR<T>::BLR(std::int32_t localCells, std::int32_t leafCells)
  : gridM(localCells), gridN(leafCells), dims(static_cast<std::size_t>(gridM) * gridN),
    UPrefixes(dims.size() + 1), VPrefixes(dims.size() + 1) {}

template <class T>
void BLR<T>::recordTile(std::size_t index, int rows, int cols, int rank) {
  dims[index] = {rows, cols, rank};
  const bool dense = rank == std::min(rows, cols);
  UPrefixes[index + 1] = UPrefixes[index] + static_cast<std::size_t>(rows) * (dense ? cols : rank);
  VPrefixes[index + 1] = VPrefixes[index] + (dense ? 0 : static_cast<std::size_t>(cols) * rank);
}

template <class T>
void BLR<T>::matVec(const std::vector<long long>& leafOffsets, long long firstCell,
                 const T* x, T* localY) const {
  if (gridM == 0) return;

  int maxRank = 0;
  for (const auto& [rows, cols, rank] : dims)
    if (rank < std::min(rows, cols))
      maxRank = std::max(maxRank, rank);

  const long long firstRow = leafOffsets[firstCell];
  std::vector<T> intermediate(maxRank);
  std::fill_n(localY, leafOffsets[firstCell + gridM] - firstRow, T{});

  std::size_t index = 0;
  for (int i = 0; i < gridM; ++i) {
    auto* y = localY + (leafOffsets[firstCell + i] - firstRow);
    for (int j = 0; j < gridN; ++j, ++index) {
      const auto [rows, cols, rank] = dims[index];
      if (rank == 0) continue;

      const auto* blockX = x + leafOffsets[j];
      const auto* left = U.data() + UPrefixes[index];
      if (rank == std::min(rows, cols)) {
        hostTileGemv(false, rows, cols, left, blockX, y, true);
      } else {
        auto* tmp = intermediate.data();
        hostTileGemv(true, cols, rank, V.data() + VPrefixes[index], blockX, tmp, false);
        hostTileGemv(false, rows, rank, left, tmp, y, true);
      }
    }
  }
}

template <class T>
BlockedDense<T>::BlockedDense(std::int32_t tileRows, std::int32_t tileCols, std::int32_t localCells,
                           std::int32_t leafCells, cublasHandle_t blas, cusolverDnHandle_t solver, cudaStream_t stream)
  : tile_rows(tileRows), tile_cols(tileCols), gridM(localCells), gridN(leafCells),
    A(tileSize() * gridN * gridM, DeviceScalar{}), blas(blas), solver(solver), stream(stream) {}

template <class T>
std::size_t BlockedDense<T>::tileSize() const {
  return static_cast<std::size_t>(tile_rows) * tile_cols;
}

template <class T>
void BlockedDense<T>::matVec(const std::vector<long long>& leafOffsets, long long firstCell,
                         const T* x, T* localY) const {
  if (gridM == 0) return;
  if (A.empty())
    throw std::logic_error("BlockedDense tile storage has already been consumed");

  const long long firstRow = leafOffsets[firstCell];
  thrust::device_vector<DeviceScalar> deviceX(leafOffsets.back());
  thrust::device_vector<DeviceScalar> deviceY(leafOffsets[firstCell + gridM] - firstRow);
  checkCuda(cudaMemcpyAsync(deviceData(deviceX), x, deviceX.size() * sizeof(DeviceScalar),
                            cudaMemcpyHostToDevice, stream));

  const auto* tile = deviceData(A);
  for (int i = 0; i < gridM; ++i) {
    const long long start = leafOffsets[firstCell + i];
    const int rows = checkedInt(leafOffsets[firstCell + i + 1] - start);
    auto* y = deviceData(deviceY) + (start - firstRow);
    for (int j = 0; j < gridN; ++j, tile += tileSize()) {
      const int cols = checkedInt(leafOffsets[j + 1] - leafOffsets[j]);
      tileGemv(blas, false, rows, cols, tile_rows, tile, deviceData(deviceX) + leafOffsets[j], y, j != 0);
    }
  }
  copyToHost(localY, deviceData(deviceY), deviceY.size() * sizeof(DeviceScalar), stream);
}

template <class T>
template <class PackBatch>
BLR<T> BlockedDense<T>::toBLRByBatch(const std::vector<long long>& leafOffsets, long long firstCell, double tolerance,
                                    PackBatch packBatch) {
  if (gridM > 0 && A.empty())
    throw std::logic_error("BlockedDense tile storage has already been consumed");
  if (!std::isfinite(tolerance) || tolerance < 0.)
    throw std::invalid_argument("SVD tolerance must be finite and nonnegative");

  BLR<T> result(gridM, gridN);
  if (gridM == 0) return result;

  BlrFactorBatch<T> batch(result, stream);
  std::size_t diagonal = firstCell;
  const std::size_t diagonalStride = static_cast<std::size_t>(gridN) + 1;
  for (std::size_t begin = 0; begin < result.dims.size();) {
    if (begin == diagonal) {
      const long long row = firstCell + begin / gridN;
      const int rows = checkedInt(leafOffsets[row + 1] - leafOffsets[row]);
      result.recordTile(begin, rows, rows, rows);
      result.U.resize(result.UPrefixes[begin + 1]);
      copyTileToHost(result.U.data() + result.UPrefixes[begin],
                     deviceData(A) + begin * tileSize(), rows, rows, tile_rows, stream);
      checkCuda(cudaStreamSynchronize(stream));
      ++begin;
      diagonal += diagonalStride;
    } else {
      const std::size_t end = std::min(diagonal, result.dims.size());
      packBatch(batch, begin, end);
      batch.download(end);
      begin = end;
    }
  }
  thrust::device_vector<DeviceScalar>{}.swap(A);
  return result;
}

template <class T>
template <class FitTile, class StoreFactors>
BLR<T> BlockedDense<T>::toBLRWith(const std::vector<long long>& leafOffsets, long long firstCell, double tolerance,
                                 FitTile fitTile, StoreFactors storeFactors) {
  return toBLRByBatch(leafOffsets, firstCell, tolerance,
    [&](BlrFactorBatch<T>& batch, std::size_t begin, std::size_t end) {
      const auto* tile = deviceData(A) + begin * tileSize();
      for (std::size_t index = begin; index < end; ++index, tile += tileSize()) {
        const long long globalRow = firstCell + index / gridN;
        const int j = index % gridN;
        const int rows = checkedInt(leafOffsets[globalRow + 1] - leafOffsets[globalRow]);
        const int cols = checkedInt(leafOffsets[j + 1] - leafOffsets[j]);
        const int fullRank = std::min(rows, cols);
        const std::size_t denseSize = static_cast<std::size_t>(rows) * cols;
        int rank = fitTile(rows, cols, tile, tolerance);
        if (rank < 0 || rank > fullRank)
          throw std::runtime_error("BLR backend returned a rank outside [0, min(M,N)]");
        if ((static_cast<std::size_t>(rows) + cols) * rank >= denseSize)
          rank = fullRank;

        const auto [left, right] = batch.append(index, rows, cols, rank);
        if (rank == fullRank) {
          copyRectangle(left, rows, tile, tile_rows, rows, cols, cudaMemcpyDeviceToDevice, stream);
        } else if (rank > 0) {
          storeFactors(rows, cols, rank, tile, left, right);
          // The next fit can resize or overwrite this tile's workspace.
          checkCuda(cudaStreamSynchronize(stream));
        }
      }
    });
}

template <class T>
BLR<T> BlockedDense<T>::toBLR(const std::vector<long long>& leafOffsets, long long firstCell, double tolerance) {
  checkCuda(cudaStreamSynchronize(stream));
  const double start = MPI_Wtime();
  auto result = toBLRImpl(leafOffsets, firstCell, tolerance);
  checkCuda(cudaStreamSynchronize(stream));
  compressionSeconds += MPI_Wtime() - start;
  return result;
}

template <class T>
BLR<T> BlockedDense<T>::toBLRImpl(const std::vector<long long>& leafOffsets, long long firstCell, double tolerance) {
  thrust::device_vector<DeviceScalar> svdInput;
  SvdWorkspace<T> scratch;
  return toBLRWith(leafOffsets, firstCell, tolerance,
    [&](int rows, int cols, const DeviceScalar* tile, double eps) {
      const int fullRank = std::min(rows, cols);
      // GESVD requires m >= n, so factor a wide tile through its adjoint.
      svdInput.resize(static_cast<std::size_t>(rows) * cols);
      auto* input = deviceData(svdInput);
      if (rows < cols)
        adjointBlock(blas, tile, rows, cols, tile_rows, input, cols);
      else
        copyRectangle(input, rows, tile, tile_rows, rows, cols, cudaMemcpyDeviceToDevice, stream);
      factorizeSvd(solver, std::max(rows, cols), fullRank, input, scratch, stream);

      const auto& singularValues = scratch.singularValues.host;
      const double scale = singularValues.front();
      int rank = 0;
      if (scale > 0.) {
        auto& tails = scratch.tails;
        tails.resize(fullRank);
        std::transform_inclusive_scan(singularValues.rbegin(), singularValues.rend(), tails.rbegin(),
                                      std::plus<double>(), [scale](double value) {
          const double normalized = value / scale;
          return normalized * normalized;
        });
        const double total = tails.front();
        rank = static_cast<int>(std::find_if(tails.begin(), tails.end(), [total, eps](double tail) {
          return std::sqrt(tail / total) <= eps;
        }) - tails.begin());
      }
      return rank;
    },
    [&](int rows, int cols, int rank, const DeviceScalar*, DeviceScalar* left, DeviceScalar* right) {
      const int fullRank = std::min(rows, cols);
      const auto* vh = deviceData(scratch.vh);
      const auto* input = deviceData(svdInput);
      if (rows < cols) {
        // A^H = U_w S V_w^H, so the BLR factors for A are V_w S and U_w.
        adjointBlock(blas, vh, rank, rows, fullRank, left, rows);
        scaleSvdColumns(blas, rows, rank, left, left, scratch.singularValues, stream);
        copyDevice(right, input, static_cast<std::size_t>(cols) * rank, stream);
      } else {
        scaleSvdColumns(blas, rows, rank, input, left, scratch.singularValues, stream);
        adjointBlock(blas, vh, rank, cols, fullRank, right, cols);
      }
    });
}

struct Cell {
  std::array<long long, 2> N{};
  std::array<double, 3> R{};
};

using Point = std::array<double, 3>;

static inline void mesh_sphere(Point* bodies, long long nbodies) {
  const double phi = 2.39996322972865332223, m_pi2 = 6.28318530717958647693; // golden angle in radians, 2 * M_PI
  const double step = 2. / std::max(1LL, nbodies - 1);
  for (long long i = 0; i < nbodies; ++i) {
    double di = std::fmod(phi * double(i), m_pi2);
    double x = 1. - (step * double(i));  // x goes from -r to r.
    double radius = std::sqrt(1. - std::min(1., x * x)); // radius at x
    bodies[i] = {x, radius * std::cos(di), radius * std::sin(di)};
  }
}

template <class T, class Evaluate>
static inline void gen_matrix(const Evaluate& evaluate, long long m, long long n,
                              const Point* bi, const Point* bj, T* Aij) {
  for (long long j = 0; j < n; ++j)
    for (long long i = 0; i < m; ++i) {
      const double diff_x = bi[i][0] - bj[j][0];
      const double diff_y = bi[i][1] - bj[j][1];
      const double diff_z = bi[i][2] - bj[j][2];
      const double xy2 = std::fma(diff_y, diff_y, diff_x * diff_x);
      const double distance = std::sqrt(std::fma(diff_z, diff_z, xy2));
      if constexpr (std::is_same_v<T, double>)
        Aij[i + j * m] = matrix_kernel::evaluateReal(evaluate, distance);
      else
        Aij[i + j * m] = evaluate(distance);
    }
}

static inline void cellBounds(const Point* begin, const Point* end, Point& radii) {
  for (int axis = 0; axis < 3; ++axis) {
    const auto bounds = std::minmax_element(begin, end,
      [axis](const Point& a, const Point& b) { return a[axis] < b[axis]; });
    const double min = (*bounds.first)[axis];
    const double max = (*bounds.second)[axis];
    radii[axis] = (min == 0. && max == 0.) ? 0. : (max - min) * 0.5 + 1.e-8;
  }
}

static inline void buildBinaryTree(Cell* cells, Point* bodies, long long nbodies, long long levels) {
  cells[0].N = {0, nbodies};
  cellBounds(bodies, bodies + nbodies, cells[0].R);

  const long long firstLeaf = (1LL << levels) - 1;
  for (long long i = 0; i < firstLeaf; ++i) {
    Cell& cell = cells[i];
    const auto axis = std::max_element(cell.R.begin(), cell.R.end()) - cell.R.begin();
    const auto [begin, end] = cell.N;
    std::sort(bodies + begin, bodies + end,
      [axis](const Point& a, const Point& b) { return a[axis] < b[axis]; });

    const long long mid = begin + (end - begin) / 2;
    const long long left = 2 * i + 1;
    cells[left].N = {begin, mid};
    cells[left + 1].N = {mid, end};
    cellBounds(bodies + begin, bodies + mid, cells[left].R);
    cellBounds(bodies + mid, bodies + end, cells[left + 1].R);
  }
}

static inline void selectCudaDevice(MPI_Comm world) {
  MPI_Comm local;
  MPI_Comm_split_type(world, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &local);
  int rank;
  MPI_Comm_rank(local, &rank);
  MPI_Comm_free(&local);

  int deviceCount;
  checkCuda(cudaGetDeviceCount(&deviceCount));
  if (deviceCount == 0)
    throw std::runtime_error("No visible CUDA devices");
  checkCuda(cudaSetDevice(rank % deviceCount));
}

struct BlrOptions {
  long long n = 2048, leafSize = 512;
  double eps = 1e-10;
  char data = 'Z';
  matrix_kernel::Kernel kernel;
};

static inline long long blrTreeLevels(long long order, long long leafSize) {
  long long levels = 0;
  for (long long count = order / leafSize; count > 1; count /= 2)
    ++levels;
  return levels;
}

static inline BlrOptions parseBlrArguments(int argc, char* argv[],
                                          std::initializer_list<std::pair<std::string_view, int&>> extra = {},
                                          BlrOptions options = {}) {
  const std::array<std::string_view, 3> keys{"N", "leaf_size", "eps"};
  std::size_t positional = 0;
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    if (options.kernel.parseArgument(arg)) continue;
    const auto equals = arg.find('=');
    if (equals == std::string_view::npos && positional == keys.size())
      throw std::invalid_argument("Too many positional BLR arguments");
    const auto key = equals == std::string_view::npos ? keys[positional++] : arg.substr(0, equals);
    const std::string value(equals == std::string_view::npos ? arg : arg.substr(equals + 1));
    std::size_t consumed = 0;
    if (key == "N") options.n = std::stoll(value, &consumed);
    else if (key == "leaf_size") options.leafSize = std::stoll(value, &consumed);
    else if (key == "eps") options.eps = std::stod(value, &consumed);
    else if (key == "data") {
      if (value != "D" && value != "Z") throw std::invalid_argument("Supported BLR precisions: data=D or data=Z");
      options.data = value.front();
      continue;
    } else {
      const auto match = std::find_if(extra.begin(), extra.end(),
        [key](const auto& option) { return key == option.first; });
      if (match == extra.end())
        throw std::invalid_argument("Unknown BLR argument: " + std::string(arg));
      match->second = std::stoi(value, &consumed);
    }
    if (consumed != value.size()) throw std::invalid_argument("Invalid numeric argument: " + value);
  }
  return options;
}

template <class Matrix, class... BackendArgs>
static inline bool runBlrBenchmark(const BlrOptions& options, std::string_view benchmark,
                                   const BackendArgs&... backendArgs) {
  using T = typename Matrix::Scalar;
  const long long Nbody = options.n;
  long long leaf_size = options.leafSize;
  const double tolerance = options.eps;
  if (Nbody <= 0 || Nbody > std::numeric_limits<int>::max() || leaf_size <= 0)
    throw std::invalid_argument("Matrix order must fit in a positive int and leaf size must be positive");
  if (!std::isfinite(tolerance) || tolerance < 0.)
    throw std::invalid_argument("SVD tolerance must be finite and nonnegative");

  leaf_size = Nbody < leaf_size ? Nbody : leaf_size;
  const long long levels = blrTreeLevels(Nbody, leaf_size);
  long long Nleaf = (long long)1 << levels;
  long long ncells = Nleaf + Nleaf - 1;

  const MPI_Comm world = MPI_COMM_WORLD;
  int mpi_rank, mpi_size;
  MPI_Comm_rank(world, &mpi_rank);
  MPI_Comm_size(world, &mpi_size);
  selectCudaDevice(world);

  cudaStream_t streamHandle;
  checkCuda(cudaStreamCreateWithFlags(&streamHandle, cudaStreamNonBlocking));
  const std::unique_ptr<std::remove_pointer_t<cudaStream_t>, decltype(&cudaStreamDestroy)>
      stream(streamHandle, cudaStreamDestroy);

  cublasHandle_t blasHandle;
  checkBlas(cublasCreate(&blasHandle));
  const std::unique_ptr<std::remove_pointer_t<cublasHandle_t>, decltype(&cublasDestroy)>
      blas(blasHandle, cublasDestroy);
  checkBlas(cublasSetStream(blas.get(), stream.get()));

  cusolverDnHandle_t solverHandle;
  checkSolver(cusolverDnCreate(&solverHandle), "cusolverDnCreate");
  const std::unique_ptr<std::remove_pointer_t<cusolverDnHandle_t>, decltype(&cusolverDnDestroy)>
      solver(solverHandle, cusolverDnDestroy);
  checkSolver(cusolverDnSetStream(solver.get(), stream.get()), "cusolverDnSetStream");

  std::vector<Point> body(Nbody);
  std::vector<T> Xbody(Nbody);
  std::vector<Cell> cells(ncells);

  mesh_sphere(body.data(), Nbody);
  buildBinaryTree(cells.data(), body.data(), Nbody, levels);
  const Cell* leaves = cells.data() + (Nleaf - 1);

  const long long cellsPerRank = Nleaf / mpi_size;
  const long long remainder = Nleaf % mpi_size;
  const long long localCellBegin = mpi_rank * cellsPerRank + std::min<long long>(mpi_rank, remainder);
  const long long localCellCount = cellsPerRank + (mpi_rank < remainder);
  const long long localCellEnd = localCellBegin + localCellCount;

  std::vector<long long> leafOffsets(Nleaf + 1);
  std::int32_t tileRows = 0, tileCols = 0;
  for (long long j = 0; j < Nleaf; ++j) {
    const auto [begin, end] = leaves[j].N;
    leafOffsets[j] = begin;
    const auto bodyCount = static_cast<std::int32_t>(end - begin);
    tileCols = std::max(tileCols, bodyCount);
    if (j >= localCellBegin && j < localCellEnd)
      tileRows = std::max(tileRows, bodyCount);
  }
  leafOffsets.back() = Nbody;
  const long long localRowBegin = leafOffsets[localCellBegin];
  const long long localRowEnd = leafOffsets[localCellEnd];
  const long long localRowCount = localRowEnd - localRowBegin;

  std::mt19937_64 gen;
  std::uniform_real_distribution<double> uniform_dist(0., 1.);
  std::generate(Xbody.begin(), Xbody.end(), [&]() {
    if constexpr (blrComplex<T>) return T(uniform_dist(gen), uniform_dist(gen));
    else return uniform_dist(gen);
  });

  std::vector<T> blockedY(localRowCount), blrY(localRowCount);

  Matrix blockedA(tileRows, tileCols, localCellCount, Nleaf, blas.get(), solver.get(), stream.get(), backendArgs...);
  auto* tile = deviceData(blockedA.A);
  std::vector<T> hostTile(blockedA.tileSize());
  for (long long i = localCellBegin; i < localCellEnd; ++i) {
    const long long rows = leafOffsets[i + 1] - leafOffsets[i];
    for (long long j = 0; j < Nleaf; ++j, tile += blockedA.tileSize()) {
      const long long cols = leafOffsets[j + 1] - leafOffsets[j];
      gen_matrix(options.kernel, rows, cols, body.data() + leafOffsets[i], body.data() + leafOffsets[j],
                 hostTile.data());
      copyRectangle(tile, blockedA.tile_rows, hostTile.data(), rows, rows, cols, cudaMemcpyHostToDevice, stream.get());
      checkCuda(cudaStreamSynchronize(stream.get()));
    }
  }
  MPI_Barrier(world);
  const double blockedStart = MPI_Wtime();
  blockedA.matVec(leafOffsets, localCellBegin, Xbody.data(), blockedY.data());
  const double blockedTime = MPI_Wtime() - blockedStart;

  MPI_Barrier(world);
  const double compressionStart = MPI_Wtime();
  const BLR<T> blr = blockedA.toBLR(leafOffsets, localCellBegin, tolerance);
  const double compressionTime = MPI_Wtime() - compressionStart;

  MPI_Barrier(world);
  const double blrStart = MPI_Wtime();
  blr.matVec(leafOffsets, localCellBegin, Xbody.data(), blrY.data());
  const double blrTime = MPI_Wtime() - blrStart;

  double norms[2] = {};
  for (long long i = 0; i < localRowCount; ++i) {
    norms[0] += std::norm(blrY[i] - blockedY[i]);
    norms[1] += std::norm(blockedY[i]);
  }
  MPI_Allreduce(MPI_IN_PLACE, norms, 2, MPI_DOUBLE, MPI_SUM, world);
  const double error = norms[1] == 0. ? std::sqrt(norms[0]) : std::sqrt(norms[0] / norms[1]);

  long long localStats[2] = {0, static_cast<long long>(blr.U.size() + blr.V.size())};
  double localSvdFlops = 0.;
  for (std::size_t index = 0; index < blr.dims.size(); ++index) {
    const auto [rows, cols, rank] = blr.dims[index];
    localStats[0] += rank < std::min(rows, cols);
    if (localCellBegin + static_cast<long long>(index / blr.gridN) != static_cast<long long>(index % blr.gridN))
      localSvdFlops += blockedA.svdFlops(rows, cols, rank, tolerance);
  }
  long long stats[2];
  MPI_Reduce(localStats, stats, 2, MPI_LONG_LONG, MPI_SUM, 0, world);

  double totalSvdFlops = 0.;
  MPI_Reduce(&localSvdFlops, &totalSvdFlops, 1, MPI_DOUBLE, MPI_SUM, 0, world);
  const double localMaxima[] = {blockedTime, compressionTime, blrTime, localSvdFlops, blockedA.compressionTime()};
  double maxima[5];
  MPI_Reduce(localMaxima, maxima, 5, MPI_DOUBLE, MPI_MAX, 0, world);

  if (mpi_rank == 0) {
    const long long denseScalars = Nbody * Nbody;
    blr_report::problem(benchmark, mpi_size, Nbody, leaf_size, options.data, options.kernel.name());
    blr_report::results(tolerance, [&] { blockedA.reportOptions(); }, Nleaf,
                        cellsPerRank, cellsPerRank + (remainder != 0), stats[0], stats[1], denseScalars,
                        error, maxima[1], maxima[4], maxima[2], maxima[0], totalSvdFlops, maxima[3]);
  }

  return std::isfinite(error);
}

template <template <class> class Matrix>
static inline bool runBenchmark(int argc, char* argv[], std::string_view benchmark) {
  const auto options = parseBlrArguments(argc, argv);
  if (options.data == 'D') return runBlrBenchmark<Matrix<double>>(options, benchmark);
  return runBlrBenchmark<Matrix<std::complex<double>>>(options, benchmark);
}
