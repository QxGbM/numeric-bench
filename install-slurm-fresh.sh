#!/bin/bash -l
#SBATCH --job-name=hyacin-setup # Job name
#SBATCH --time=01:00:00         # Time limit
#SBATCH --gpus=2                # Number of GPUs
#SBATCH --ntasks=2              # Number of processes 
set -euf

module load nvhpc-hpcx/26.11
export WORK_DIR="${WORK_DIR:-$HOME/gb200_experiments}"
export TARGET_SM="${TARGET_SM:-100}"
export MAKE_FLAGS="${MAKE_FLAGS:--j}"

mkdir -p -- "$WORK_DIR"
WORK_DIR=$(CDPATH= cd -- "$WORK_DIR" && pwd -P)
install_prefix="$WORK_DIR/cmake_install"
host_compiler=$(command -v "${CUDAHOSTCXX:-nvc++}")

build_and_install() (
  source_dir=$1
  build_dir="$source_dir/build"
  cmake -S "$source_dir" -B "$build_dir" -G "Unix Makefiles" \
    -DCMAKE_BUILD_TYPE="Release" \
    -DCMAKE_INSTALL_PREFIX="$install_prefix" \
    -DCMAKE_PREFIX_PATH="$install_prefix" \
    -DCMAKE_CXX_COMPILER="$host_compiler" \
    -DCMAKE_CUDA_HOST_COMPILER="$host_compiler" \
    -DCMAKE_CUDA_ARCHITECTURES="$TARGET_SM"
  # Split MAKE_FLAGS on whitespace without expanding filename patterns.
  set -- $MAKE_FLAGS
  make -C "$build_dir" "$@"
  cmake --install "$build_dir"
  rm -rf -- "$source_dir"
)

python3 -m venv "$WORK_DIR/venv"
$WORK_DIR/venv/bin/pip3 install numpy matplotlib

hyacin_dir="$WORK_DIR/hyacinth"
mkdir -- "$hyacin_dir"
git clone https://github.com/QxGbM/hyacinth.git "$hyacin_dir"
build_and_install "$hyacin_dir"

magma_dir="$WORK_DIR/magma-2.10.0"
mkdir -- "$magma_dir"
magma_archive="$magma_dir/magma-2.10.0.tar.gz"
curl --fail --location --output "$magma_archive" \
  https://icl.utk.edu/projectsfiles/magma/downloads/magma-2.10.0.tar.gz
tar -xzf "$magma_archive" --strip-components=1 -C "$magma_dir"
rm -- "$magma_archive"
build_and_install "$magma_dir"

export MAGMA_DIR="$install_prefix"
kblas_dir="$WORK_DIR/kblas-gpu"
mkdir -- "$kblas_dir"
git clone https://github.com/ecrc/kblas-gpu.git "$kblas_dir"
build_and_install "$kblas_dir"

printf 'Dependencies installed in %s\n' "$install_prefix"
benches_dir="$WORK_DIR/numeric-bench"
mkdir -- "$benches_dir"
git clone https://github.com/QxGbM/numeric-bench.git "$benches_dir"
benches_build_dir="$benches_dir/build"
cmake -S "$benches_dir" -B "$benches_build_dir" -G "Unix Makefiles" \
  -DCMAKE_BUILD_TYPE="Release" \
  -DCMAKE_INSTALL_PREFIX="$install_prefix" \
  -DCMAKE_PREFIX_PATH="$install_prefix" \
  -DCMAKE_CXX_COMPILER="$host_compiler" \
  -DCMAKE_CUDA_HOST_COMPILER="$host_compiler" \
  -DCMAKE_CUDA_ARCHITECTURES="$TARGET_SM"

set -- $MAKE_FLAGS
make -C "$benches_build_dir" "$@"

mpiexec "$benches_build_dir/bootstrap_check.app"
ctest --test-dir "$benches_build_dir" --output-on-failure

set +euf
