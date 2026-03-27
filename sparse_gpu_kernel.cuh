#pragma once
// sparse_gpu_kernel.cuh
// CUDA kernelləri — BlockSparseMatrix üçün GPU dəstəyi

#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

// ==================== CUDA XƏTA YOXLAMASI ====================
inline void cuda_check(cudaError_t err, const char *file, int line) {
    if (err != cudaSuccess) {
        throw std::runtime_error(
            std::string("[CUDA] ") + cudaGetErrorString(err) +
            " at " + file + ":" + std::to_string(line));
    }
}
#define CUDA_CHECK(x) cuda_check((x), __FILE__, __LINE__)

// ==================== GPU BLOK STRUKTURU ====================
// GPU-ya göndərmək üçün düz (flat) format
// Hər blokun məlumatı ardıcıl yaddaşda saxlanır
struct GpuBlockMeta {
    int row_offset;   // matris sətir başlanğıcı
    int col_offset;   // matris sütun başlanğıcı
    int actual_rows;  // həqiqi blok sətir sayı
    int actual_cols;  // həqiqi blok sütun sayı
    int data_offset;  // data massivindəki mövqe
};

// ==================== CUDA KERNEL ====================
// Hər CUDA thread bloku → bir seyrek matris bloku
// Shared memory: x vektorunun lazımi hissəsini yükləyir
// atomicAdd: y nəticəsinə thread-safe yazır

template <typename T>
__global__ void sparse_spmv_kernel(
    const GpuBlockMeta *__restrict__ meta,   // blok metadata
    const T             *__restrict__ data,  // bütün blokların datası
    const T             *__restrict__ x,     // giriş vektoru
          T             *             y,     // nəticə vektoru
    int num_blocks)
{
    // Hər thread bloku bir matris blokunu idarə edir
    int bid = blockIdx.x;
    if (bid >= num_blocks) return;

    const GpuBlockMeta &blk = meta[bid];
    const T *blk_data = data + blk.data_offset;

    // Shared memory: bu blok üçün x vektorunun sütun hissəsi
    extern __shared__ char smem[];
    T *x_shared = reinterpret_cast<T*>(smem);

    // x-i shared memory-yə yüklə (kooperativ)
    for (int j = threadIdx.x; j < blk.actual_cols; j += blockDim.x) {
        x_shared[j] = x[blk.col_offset + j];
    }
    __syncthreads();

    // Hər thread bir sətri hesablayır
    for (int i = threadIdx.x; i < blk.actual_rows; i += blockDim.x) {
        T sum = T{0};
        const T *row = blk_data + i * blk.actual_cols;

        // Sütun üzrə dot product
        #pragma unroll 4
        for (int j = 0; j < blk.actual_cols; ++j) {
            sum += row[j] * x_shared[j];
        }

        // Nəticəni global y-ə atomik əlavə et
        // (müxtəlif bloklar eyni sətirə yaza bilər)
        if constexpr (std::is_same_v<T, float>) {
            atomicAdd(&y[blk.row_offset + i], sum);
        } else {
            // double üçün atomicAdd — compute capability 6.0+
            atomicAdd((double*)&y[blk.row_offset + i], (double)sum);
        }
    }
}

// ==================== GPU YADDAŞ İDARƏÇİSİ ====================
// RAII ilə GPU yaddaşını idarə edir — sızma olmur
template <typename T>
class GpuBuffer {
private:
    T     *ptr_   = nullptr;
    size_t count_ = 0;

public:
    GpuBuffer() = default;

    explicit GpuBuffer(size_t count) : count_(count) {
        if (count > 0)
            CUDA_CHECK(cudaMalloc(&ptr_, count * sizeof(T)));
    }

    ~GpuBuffer() noexcept {
        if (ptr_) cudaFree(ptr_);
    }

    // Köçürmə yoxdur — bu yaddaş unikaldır
    GpuBuffer(const GpuBuffer&) = delete;
    GpuBuffer& operator=(const GpuBuffer&) = delete;

    GpuBuffer(GpuBuffer&& o) noexcept : ptr_(o.ptr_), count_(o.count_) {
        o.ptr_ = nullptr; o.count_ = 0;
    }

    void upload(const T *host_src, size_t count) {
        CUDA_CHECK(cudaMemcpy(ptr_, host_src,
                              count * sizeof(T), cudaMemcpyHostToDevice));
    }

    void download(T *host_dst, size_t count) const {
        CUDA_CHECK(cudaMemcpy(host_dst, ptr_,
                              count * sizeof(T), cudaMemcpyDeviceToHost));
    }

    void zero() {
        CUDA_CHECK(cudaMemset(ptr_, 0, count_ * sizeof(T)));
    }

    T*     get()   const noexcept { return ptr_; }
    size_t count() const noexcept { return count_; }
};

// ==================== GPU KONTEKSTI ====================
// Bir dəfə qurulur, dəfələrlə istifadə edilir
template <typename T>
class GpuSparseContext {
private:
    GpuBuffer<GpuBlockMeta> d_meta_;
    GpuBuffer<T>            d_data_;
    GpuBuffer<T>            d_x_;
    GpuBuffer<T>            d_y_;
    size_t                  num_blocks_;
    size_t                  rows_;
    size_t                  cols_;
    size_t                  block_size_;

public:
    GpuSparseContext() = default;

    // Blok məlumatlarını GPU-ya yüklə
    void upload_matrix(const std::vector<GpuBlockMeta> &meta,
                       const std::vector<T>            &data,
                       size_t rows, size_t cols, size_t block_size) {
        num_blocks_ = meta.size();
        rows_       = rows;
        cols_       = cols;
        block_size_ = block_size;

        d_meta_ = GpuBuffer<GpuBlockMeta>(num_blocks_);
        d_data_ = GpuBuffer<T>(data.size());
        d_x_    = GpuBuffer<T>(cols);
        d_y_    = GpuBuffer<T>(rows);

        d_meta_.upload(meta.data(), meta.size());
        d_data_.upload(data.data(), data.size());
    }

    // SpMV: y = A·x  (GPU-da)
    std::vector<T> multiply(const std::vector<T> &x) {
        if (x.size() != cols_)
            throw std::invalid_argument("Vektor ölçüsü uyğun gəlmir");

        // x-i GPU-ya yüklə
        d_x_.upload(x.data(), x.size());

        // y-i sıfırla
        d_y_.zero();

        // Kernel parametrləri
        const int threads_per_block = 32;  // warp ölçüsü
        const int grid_size = static_cast<int>(num_blocks_);
        const size_t shared_mem = block_size_ * sizeof(T);

        sparse_spmv_kernel<T><<<grid_size, threads_per_block, shared_mem>>>(
            d_meta_.get(),
            d_data_.get(),
            d_x_.get(),
            d_y_.get(),
            static_cast<int>(num_blocks_));

        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        // Nəticəni host-a gətir
        std::vector<T> result(rows_);
        d_y_.download(result.data(), rows_);
        return result;
    }
};

// ==================== GPU MÖVCUDLUQ YOXLAMASI ====================
inline bool gpu_available() {
    int device_count = 0;
    cudaError_t err = cudaGetDeviceCount(&device_count);
    if (err != cudaSuccess) return false;
    return device_count > 0;
}

inline void print_gpu_info() {
    int device_count = 0;
    cudaGetDeviceCount(&device_count);
    for (int i = 0; i < device_count; ++i) {
        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, i);
        std::cout << "  GPU " << i << ": " << prop.name << "\n";
        std::cout << "    Compute: " << prop.major << "." << prop.minor << "\n";
        std::cout << "    VRAM: " << prop.totalGlobalMem / (1024*1024) << " MB\n";
        std::cout << "    SM sayı: " << prop.multiProcessorCount << "\n";
    }
}

#endif // __CUDACC__
