#include <iostream>
#include <vector>
#include <algorithm>
#include <cstring>
#include <cstdlib>
#include <stdexcept>
#include <immintrin.h>
#include <omp.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>

using namespace nvcuda;

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err__ = (call);                                            \
        if (err__ != cudaSuccess) {                                            \
            std::cerr << "CUDA error: " << cudaGetErrorString(err__)           \
                      << " at " << __FILE__ << ":" << __LINE__ << std::endl;   \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

namespace Engine {

static constexpr int BLOCK = 16;
static constexpr float ZERO_EPS = 1e-12f;

// ============================================================
// ALIGNED HOST ALLOCATION
// ============================================================

template <typename T>
T* aligned_alloc_64(std::size_t count) {
    if (count == 0) return nullptr;
    void* p = nullptr;
    if (posix_memalign(&p, 64, count * sizeof(T)) != 0) return nullptr;
    std::memset(p, 0, count * sizeof(T));
    return static_cast<T*>(p);
}

template <typename T>
void aligned_free_64(T* p) {
    std::free(p);
}

// ============================================================
// BSR MATRIX (host)
// ============================================================

struct BSRMatrix {
    int rows = 0;
    int cols = 0;
    int block = BLOCK;
    int block_rows = 0;
    int block_cols = 0;
    int nnz_blocks = 0;

    float* values = nullptr;   // nnz_blocks * block * block
    int* col_indices = nullptr;
    int* row_ptr = nullptr;

    BSRMatrix() = default;

    BSRMatrix(int r, int c, int b = BLOCK)
        : rows(r), cols(c), block(b) {
        block_rows = (rows + block - 1) / block;
        block_cols = (cols + block - 1) / block;
        row_ptr = new int[block_rows + 1]();
    }

    BSRMatrix(const BSRMatrix&) = delete;
    BSRMatrix& operator=(const BSRMatrix&) = delete;

    BSRMatrix(BSRMatrix&& other) noexcept {
        *this = std::move(other);
    }

    BSRMatrix& operator=(BSRMatrix&& other) noexcept {
        if (this != &other) {
            release();
            rows = other.rows;
            cols = other.cols;
            block = other.block;
            block_rows = other.block_rows;
            block_cols = other.block_cols;
            nnz_blocks = other.nnz_blocks;
            values = other.values;
            col_indices = other.col_indices;
            row_ptr = other.row_ptr;

            other.rows = other.cols = other.block_rows = other.block_cols = other.nnz_blocks = 0;
            other.values = nullptr;
            other.col_indices = nullptr;
            other.row_ptr = nullptr;
        }
        return *this;
    }

    ~BSRMatrix() {
        release();
    }

    void release() {
        aligned_free_64(values);
        delete[] col_indices;
        delete[] row_ptr;
        values = nullptr;
        col_indices = nullptr;
        row_ptr = nullptr;
    }

    float block_density() const {
        const float total_blocks = static_cast<float>(block_rows) * static_cast<float>(block_cols);
        return total_blocks > 0.0f ? static_cast<float>(nnz_blocks) / total_blocks : 0.0f;
    }
};

// ============================================================
// DEVICE STORAGE
// ============================================================

struct DeviceBSRFloat {
    float* values = nullptr;
    int* col_indices = nullptr;
    int* row_ptr = nullptr;
    bool ready = false;

    void release() {
        if (values) CUDA_CHECK(cudaFree(values));
        if (col_indices) CUDA_CHECK(cudaFree(col_indices));
        if (row_ptr) CUDA_CHECK(cudaFree(row_ptr));
        values = nullptr;
        col_indices = nullptr;
        row_ptr = nullptr;
        ready = false;
    }

    ~DeviceBSRFloat() {
        release();
    }
};

struct DeviceBSRHalf {
    half* values = nullptr;
    int* col_indices = nullptr;
    int* row_ptr = nullptr;
    bool ready = false;

    void release() {
        if (values) CUDA_CHECK(cudaFree(values));
        if (col_indices) CUDA_CHECK(cudaFree(col_indices));
        if (row_ptr) CUDA_CHECK(cudaFree(row_ptr));
        values = nullptr;
        col_indices = nullptr;
        row_ptr = nullptr;
        ready = false;
    }

    ~DeviceBSRHalf() {
        release();
    }
};

// ============================================================
// UTILS
// ============================================================

inline bool gpu_available() {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    return (err == cudaSuccess && count > 0);
}

inline float compute_element_sparsity(const float* dense, int rows, int cols) {
    std::size_t nonzero = 0;
    const std::size_t total = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
    for (std::size_t i = 0; i < total; ++i) {
        if (std::abs(dense[i]) > ZERO_EPS) ++nonzero;
    }
    return 1.0f - static_cast<float>(nonzero) / static_cast<float>(total);
}

inline float hsum512_ps(__m512 v) {
#if defined(__AVX512F__)
    __m256 lo = _mm512_castps512_ps256(v);
    __m256 hi = _mm512_extractf32x8_ps(v, 1);
    __m256 s = _mm256_add_ps(lo, hi);
    __m128 lo2 = _mm256_castps256_ps128(s);
    __m128 hi2 = _mm256_extractf128_ps(s, 1);
    __m128 s2 = _mm_add_ps(lo2, hi2);
    s2 = _mm_hadd_ps(s2, s2);
    s2 = _mm_hadd_ps(s2, s2);
    return _mm_cvtss_f32(s2);
#else
    alignas(64) float tmp[16];
    _mm512_store_ps(tmp, v);
    float sum = 0.0f;
    for (int i = 0; i < 16; ++i) sum += tmp[i];
    return sum;
#endif
}

// ============================================================
// DENSE -> BSR(16x16)
// ============================================================

BSRMatrix compress_dense_to_bsr(const float* dense, int rows, int cols, int block = BLOCK) {
    if (block != BLOCK) {
        throw std::runtime_error("This implementation is fixed to BLOCK=16.");
    }

    BSRMatrix bsr(rows, cols, block);

    std::vector<float> values_tmp;
    std::vector<int> col_tmp;

    values_tmp.reserve((rows * cols) / 4);

    for (int br = 0; br < bsr.block_rows; ++br) {
        bsr.row_ptr[br] = static_cast<int>(col_tmp.size());

        for (int bc = 0; bc < bsr.block_cols; ++bc) {
            bool active = false;

            for (int r = 0; r < block && !active; ++r) {
                for (int c = 0; c < block; ++c) {
                    const int rr = br * block + r;
                    const int cc = bc * block + c;
                    if (rr < rows && cc < cols && std::abs(dense[rr * cols + cc]) > ZERO_EPS) {
                        active = true;
                        break;
                    }
                }
            }

            if (!active) continue;

            col_tmp.push_back(bc);

            for (int r = 0; r < block; ++r) {
                for (int c = 0; c < block; ++c) {
                    const int rr = br * block + r;
                    const int cc = bc * block + c;
                    if (rr < rows && cc < cols) {
                        values_tmp.push_back(dense[rr * cols + cc]);
                    } else {
                        values_tmp.push_back(0.0f);
                    }
                }
            }
        }
    }

    bsr.row_ptr[bsr.block_rows] = static_cast<int>(col_tmp.size());
    bsr.nnz_blocks = static_cast<int>(col_tmp.size());

    bsr.values = aligned_alloc_64<float>(values_tmp.size());
    bsr.col_indices = new int[col_tmp.size()];

    if (!bsr.values) {
        throw std::runtime_error("aligned_alloc_64 failed for BSR values.");
    }

    std::copy(values_tmp.begin(), values_tmp.end(), bsr.values);
    std::copy(col_tmp.begin(), col_tmp.end(), bsr.col_indices);

    return bsr;
}

// ============================================================
// CPU AVX-512 SPMV
// y = A * x
// ============================================================

void cpu_spmv_avx512(const BSRMatrix& A, const float* x, float* y) {
    if (A.block != BLOCK) {
        throw std::runtime_error("cpu_spmv_avx512 requires BLOCK=16.");
    }

#pragma omp parallel for
    for (int br = 0; br < A.block_rows; ++br) {
        alignas(64) float y_local[BLOCK] = {0.0f};

        for (int id = A.row_ptr[br]; id < A.row_ptr[br + 1]; ++id) {
            const int bc = A.col_indices[id];
            const float* block = &A.values[static_cast<std::size_t>(id) * BLOCK * BLOCK];
            const float* x_block = x + static_cast<std::size_t>(bc) * BLOCK;

            _mm_prefetch(reinterpret_cast<const char*>(block + BLOCK * BLOCK), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(x_block + BLOCK), _MM_HINT_T0);

#if defined(__AVX512F__)
            const __m512 x_vec = _mm512_load_ps(x_block);

            for (int r = 0; r < BLOCK; ++r) {
                const __m512 a_row = _mm512_load_ps(block + r * BLOCK);
                const __m512 acc = _mm512_mul_ps(a_row, x_vec);
                y_local[r] += hsum512_ps(acc);
            }
#else
            for (int r = 0; r < BLOCK; ++r) {
                float sum = 0.0f;
                for (int c = 0; c < BLOCK; ++c) {
                    sum += block[r * BLOCK + c] * x_block[c];
                }
                y_local[r] += sum;
            }
#endif
        }

        for (int r = 0; r < BLOCK; ++r) {
            const int row = br * BLOCK + r;
            if (row < A.rows) y[row] = y_local[r];
        }
    }
}

// ============================================================
// CPU REFERENCE SPMM16
// Y = A * X, X is rows x 16, Y is rows x 16
// ============================================================

void cpu_spmm16_reference(const BSRMatrix& A, const float* X, float* Y, int rhs_cols = 16) {
    if (rhs_cols != 16) {
        throw std::runtime_error("cpu_spmm16_reference requires rhs_cols=16.");
    }

#pragma omp parallel for
    for (int br = 0; br < A.block_rows; ++br) {
        alignas(64) float y_tile[BLOCK][16];
        std::memset(y_tile, 0, sizeof(y_tile));

        for (int id = A.row_ptr[br]; id < A.row_ptr[br + 1]; ++id) {
            const int bc = A.col_indices[id];
            const float* block = &A.values[static_cast<std::size_t>(id) * BLOCK * BLOCK];
            const float* x_tile = X + static_cast<std::size_t>(bc) * BLOCK * rhs_cols;

            for (int r = 0; r < BLOCK; ++r) {
                for (int k = 0; k < BLOCK; ++k) {
                    const float a = block[r * BLOCK + k];
                    const float* x_row = x_tile + k * rhs_cols;
                    for (int j = 0; j < rhs_cols; ++j) {
                        y_tile[r][j] += a * x_row[j];
                    }
                }
            }
        }

        for (int r = 0; r < BLOCK; ++r) {
            const int row = br * BLOCK + r;
            if (row < A.rows) {
                std::memcpy(Y + static_cast<std::size_t>(row) * rhs_cols, y_tile[r], rhs_cols * sizeof(float));
            }
        }
    }
}

// ============================================================
// GPU CUDA SPMV KERNEL
// one thread-block per BSR block-row
// threads 0..15 compute output rows
// ============================================================

__global__ void bsr_spmv_cuda_kernel(
    const float* __restrict__ values,
    const int* __restrict__ col_indices,
    const int* __restrict__ row_ptr,
    const float* __restrict__ x,
    float* __restrict__ y,
    int block_rows,
    int rows)
{
    const int br = blockIdx.x;
    const int lane = threadIdx.x;

    if (br >= block_rows) return;

    __shared__ float sx[BLOCK];

    float acc = 0.0f;
    const int global_row = br * BLOCK + lane;

    for (int id = row_ptr[br]; id < row_ptr[br + 1]; ++id) {
        const int bc = col_indices[id];
        const float* block = values + static_cast<std::size_t>(id) * BLOCK * BLOCK;

        if (lane < BLOCK) {
            sx[lane] = x[bc * BLOCK + lane];
        }
        __syncthreads();

        if (lane < BLOCK && global_row < rows) {
            const float* row = block + lane * BLOCK;
#pragma unroll
            for (int c = 0; c < BLOCK; ++c) {
                acc += row[c] * sx[c];
            }
        }
        __syncthreads();
    }

    if (lane < BLOCK && global_row < rows) {
        y[global_row] = acc;
    }
}

// ============================================================
// GPU WMMA SPMM16 KERNEL
// Y = A * X, where X is N x 16
// one warp per BSR block-row
// A tile: 16x16 sparse block
// X tile: 16x16 dense tile
// ============================================================

__global__ void bsr_spmm16_wmma_kernel(
    const half* __restrict__ values,
    const int* __restrict__ col_indices,
    const int* __restrict__ row_ptr,
    const half* __restrict__ X,
    float* __restrict__ Y,
    int block_rows,
    int rhs_cols)
{
#if (__CUDA_ARCH__ >= 700)
    const int br = blockIdx.x;
    if (br >= block_rows) return;

    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;

    wmma::fill_fragment(c_frag, 0.0f);

    for (int id = row_ptr[br]; id < row_ptr[br + 1]; ++id) {
        const int bc = col_indices[id];

        const half* a_ptr = values + static_cast<std::size_t>(id) * BLOCK * BLOCK;
        const half* b_ptr = X + static_cast<std::size_t>(bc) * BLOCK * rhs_cols;

        wmma::load_matrix_sync(a_frag, a_ptr, BLOCK);
        wmma::load_matrix_sync(b_frag, b_ptr, rhs_cols);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
    }

    float* y_ptr = Y + static_cast<std::size_t>(br) * BLOCK * rhs_cols;
    wmma::store_matrix_sync(y_ptr, c_frag, rhs_cols, wmma::mem_row_major);
#endif
}

// ============================================================
// GPU EXECUTORS
// ============================================================

void upload_bsr_float(const BSRMatrix& A, DeviceBSRFloat& dA) {
    dA.release();

    const std::size_t values_count = static_cast<std::size_t>(A.nnz_blocks) * BLOCK * BLOCK;

    CUDA_CHECK(cudaMalloc(&dA.values, values_count * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dA.col_indices, A.nnz_blocks * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&dA.row_ptr, (A.block_rows + 1) * sizeof(int)));

    CUDA_CHECK(cudaMemcpy(dA.values, A.values, values_count * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dA.col_indices, A.col_indices, A.nnz_blocks * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dA.row_ptr, A.row_ptr, (A.block_rows + 1) * sizeof(int), cudaMemcpyHostToDevice));

    dA.ready = true;
}

void upload_bsr_half(const BSRMatrix& A, DeviceBSRHalf& dA) {
    dA.release();

    const std::size_t values_count = static_cast<std::size_t>(A.nnz_blocks) * BLOCK * BLOCK;
    std::vector<half> h_half(values_count);

    for (std::size_t i = 0; i < values_count; ++i) {
        h_half[i] = __float2half(A.values[i]);
    }

    CUDA_CHECK(cudaMalloc(&dA.values, values_count * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&dA.col_indices, A.nnz_blocks * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&dA.row_ptr, (A.block_rows + 1) * sizeof(int)));

    CUDA_CHECK(cudaMemcpy(dA.values, h_half.data(), values_count * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dA.col_indices, A.col_indices, A.nnz_blocks * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dA.row_ptr, A.row_ptr, (A.block_rows + 1) * sizeof(int), cudaMemcpyHostToDevice));

    dA.ready = true;
}

void gpu_spmv_cuda(
    const BSRMatrix& A,
    const DeviceBSRFloat& dA,
    const float* hx,
    float* hy)
{
    if (!dA.ready) {
        throw std::runtime_error("gpu_spmv_cuda: device BSR float not uploaded.");
    }

    float* dx = nullptr;
    float* dy = nullptr;

    CUDA_CHECK(cudaMalloc(&dx, A.cols * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dy, A.rows * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(dx, hx, A.cols * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(dy, 0, A.rows * sizeof(float)));

    bsr_spmv_cuda_kernel<<<A.block_rows, 32>>>(dA.values, dA.col_indices, dA.row_ptr, dx, dy, A.block_rows, A.rows);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(hy, dy, A.rows * sizeof(float), cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(dx));
    CUDA_CHECK(cudaFree(dy));
}

void gpu_spmm16_wmma(
    const BSRMatrix& A,
    const DeviceBSRHalf& dA,
    const float* hX,
    float* hY,
    int rhs_cols = 16)
{
    if (rhs_cols != 16) {
        throw std::runtime_error("gpu_spmm16_wmma requires rhs_cols=16.");
    }
    if (!dA.ready) {
        throw std::runtime_error("gpu_spmm16_wmma: device BSR half not uploaded.");
    }

    const int padded_rows = A.block_rows * BLOCK;

    std::vector<half> hX_half(static_cast<std::size_t>(padded_rows) * rhs_cols);
    for (int r = 0; r < padded_rows; ++r) {
        for (int c = 0; c < rhs_cols; ++c) {
            float v = (r < A.cols) ? hX[static_cast<std::size_t>(r) * rhs_cols + c] : 0.0f;
            hX_half[static_cast<std::size_t>(r) * rhs_cols + c] = __float2half(v);
        }
    }

    half* dX = nullptr;
    float* dY = nullptr;

    CUDA_CHECK(cudaMalloc(&dX, static_cast<std::size_t>(padded_rows) * rhs_cols * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&dY, static_cast<std::size_t>(padded_rows) * rhs_cols * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(dX, hX_half.data(), static_cast<std::size_t>(padded_rows) * rhs_cols * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(dY, 0, static_cast<std::size_t>(padded_rows) * rhs_cols * sizeof(float)));

    bsr_spmm16_wmma_kernel<<<A.block_rows, 32>>>(dA.values, dA.col_indices, dA.row_ptr, dX, dY, A.block_rows, rhs_cols);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> hY_padded(static_cast<std::size_t>(padded_rows) * rhs_cols);
    CUDA_CHECK(cudaMemcpy(hY_padded.data(), dY, static_cast<std::size_t>(padded_rows) * rhs_cols * sizeof(float), cudaMemcpyDeviceToHost));

    for (int r = 0; r < A.rows; ++r) {
        std::memcpy(hY + static_cast<std::size_t>(r) * rhs_cols,
                    hY_padded.data() + static_cast<std::size_t>(r) * rhs_cols,
                    rhs_cols * sizeof(float));
    }

    CUDA_CHECK(cudaFree(dX));
    CUDA_CHECK(cudaFree(dY));
}

// ============================================================
// ADAPTIVE ACCELERATOR
// ============================================================

enum class Backend {
    CPU_AVX512_SPMV,
    GPU_CUDA_SPMV,
    CPU_REFERENCE_SPMM16,
    GPU_WMMA_SPMM16
};

class HybridSparseAccelerator {
public:
    explicit HybridSparseAccelerator(const float* dense, int rows, int cols)
        : rows_(rows), cols_(cols) {

        if (rows_ <= 0 || cols_ <= 0) {
            throw std::runtime_error("Invalid matrix size.");
        }
        if ((rows_ % BLOCK) != 0 || (cols_ % BLOCK) != 0) {
            std::cerr << "Warning: matrix is not a multiple of 16, internal BSR padding will be used.\n";
        }

        sparsity_ = compute_element_sparsity(dense, rows_, cols_);
        host_bsr_ = compress_dense_to_bsr(dense, rows_, cols_, BLOCK);

        has_gpu_ = gpu_available();
        if (has_gpu_) {
            upload_bsr_float(host_bsr_, d_bsr_float_);
            upload_bsr_half(host_bsr_, d_bsr_half_);
        }
    }

    ~HybridSparseAccelerator() = default;

    HybridSparseAccelerator(const HybridSparseAccelerator&) = delete;
    HybridSparseAccelerator& operator=(const HybridSparseAccelerator&) = delete;

    float sparsity() const { return sparsity_; }
    float block_density() const { return host_bsr_.block_density(); }

    Backend choose_backend(int rhs_cols) const {
        // SPMV: vector
        if (rhs_cols == 1) {
            if (!has_gpu_) return Backend::CPU_AVX512_SPMV;

            // Heuristic:
            // - small matrices: CPU
            // - very sparse & larger matrices: GPU sparse kernel
            // - denser block occupancy: CPU AVX-512
            if (rows_ < 512) return Backend::CPU_AVX512_SPMV;
            if (host_bsr_.block_density() < 0.20f) return Backend::GPU_CUDA_SPMV;
            return Backend::CPU_AVX512_SPMV;
        }

        // SPMM16: inference batch tile
        if (rhs_cols == 16) {
            if (has_gpu_) return Backend::GPU_WMMA_SPMM16;
            return Backend::CPU_REFERENCE_SPMM16;
        }

        return Backend::CPU_REFERENCE_SPMM16;
    }

    void spmv(const float* x, float* y) const {
        Backend b = choose_backend(1);

        switch (b) {
            case Backend::CPU_AVX512_SPMV:
                std::cout << "[dispatch] CPU AVX-512 SpMV\n";
                cpu_spmv_avx512(host_bsr_, x, y);
                break;

            case Backend::GPU_CUDA_SPMV:
                std::cout << "[dispatch] GPU CUDA SpMV\n";
                gpu_spmv_cuda(host_bsr_, d_bsr_float_, x, y);
                break;

            default:
                throw std::runtime_error("Invalid backend for spmv.");
        }
    }

    void spmm16(const float* X, float* Y) const {
        Backend b = choose_backend(16);

        switch (b) {
            case Backend::GPU_WMMA_SPMM16:
                std::cout << "[dispatch] GPU Tensor Core WMMA SpMM16\n";
                gpu_spmm16_wmma(host_bsr_, d_bsr_half_, X, Y, 16);
                break;

            case Backend::CPU_REFERENCE_SPMM16:
                std::cout << "[dispatch] CPU reference SpMM16\n";
                cpu_spmm16_reference(host_bsr_, X, Y, 16);
                break;

            default:
                throw std::runtime_error("Invalid backend for spmm16.");
        }
    }

private:
    int rows_ = 0;
    int cols_ = 0;
    float sparsity_ = 0.0f;
    bool has_gpu_ = false;

    BSRMatrix host_bsr_;
    DeviceBSRFloat d_bsr_float_;
    DeviceBSRHalf d_bsr_half_;
};

} // namespace Engine

// ============================================================
// DEMO MAIN
// ============================================================

int main() {
    try {
        const int N = 512;

        std::cout << "Hybrid Sparse Accelerator\n";
        std::cout << "Matrix: " << N << " x " << N << "\n";
        std::cout << "BSR block size: 16 x 16\n";

        // Dense matrix
        std::vector<float> dense(static_cast<std::size_t>(N) * N, 0.0f);

        // Example sparse pattern
        for (int i = 0; i < N; i += 16) {
            dense[static_cast<std::size_t>(i) * N + i] = 2.0f;
            if (i + 1 < N) dense[static_cast<std::size_t>(i + 1) * N + i] = 0.5f;
            if (i + 2 < N && i + 8 < N) dense[static_cast<std::size_t>(i + 2) * N + (i + 8)] = 1.25f;
        }

        Engine::HybridSparseAccelerator accel(dense.data(), N, N);

        std::cout << "Element sparsity: " << accel.sparsity() * 100.0f << "%\n";
        std::cout << "Block density: " << accel.block_density() * 100.0f << "%\n";

        // ----------------------------
        // 1) SpMV
        // ----------------------------
        float* x = Engine::aligned_alloc_64<float>(N);
        float* y = Engine::aligned_alloc_64<float>(N);

        for (int i = 0; i < N; ++i) x[i] = 1.0f;

        double t0 = omp_get_wtime();
        accel.spmv(x, y);
        double t1 = omp_get_wtime();

        std::cout << "SpMV time: " << (t1 - t0) * 1000.0 << " ms\n";
        std::cout << "SpMV sample y[0] = " << y[0] << "\n";

        // ----------------------------
        // 2) SpMM16 (Tensor Core path)
        // X is N x 16
        // ----------------------------
        std::vector<float> X(static_cast<std::size_t>(N) * 16, 0.0f);
        std::vector<float> Y(static_cast<std::size_t>(N) * 16, 0.0f);

        for (int r = 0; r < N; ++r) {
            for (int c = 0; c < 16; ++c) {
                X[static_cast<std::size_t>(r) * 16 + c] = 1.0f + 0.01f * c;
            }
        }

        double t2 = omp_get_wtime();
        accel.spmm16(X.data(), Y.data());
        double t3 = omp_get_wtime();

        std::cout << "SpMM16 time: " << (t3 - t2) * 1000.0 << " ms\n";
        std::cout << "SpMM16 sample Y[0,0] = " << Y[0] << "\n";

        Engine::aligned_free_64(x);
        Engine::aligned_free_64(y);

        return 0;
    }
    catch (const std::exception& e) {
        std::cerr << "Fatal error: " << e.what() << std::endl;
        return 1;
    }
}