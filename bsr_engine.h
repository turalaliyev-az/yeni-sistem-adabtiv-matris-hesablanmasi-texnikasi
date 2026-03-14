#pragma once
// ==================== SHARED BSR ENGINE HEADER ====================
// həm host (.cpp) həm də CUDA (.cu) tərəfindən include edilir.

#include <cstdint>
#include <cstdlib>
#include <algorithm>
#include <vector>

// ==================== 1. FLOAT BSR MATRIX ====================
template <typename T>
struct BSRMatrix {
    size_t rows, cols;   // blok sayı (8x8 bloklara görə)
    size_t nnz_blocks;
    T      *values;      // 32-byte aligned (hər blok 64 element)
    int    *col_indices;
    int    *row_ptr;

    BSRMatrix(size_t r, size_t c)
        : rows(r / 8), cols(c / 8), nnz_blocks(0),
          values(nullptr), col_indices(nullptr)
    {
        row_ptr = new int[rows + 1]();
    }
    BSRMatrix(const BSRMatrix &) = delete;
    BSRMatrix &operator=(const BSRMatrix &) = delete;
    BSRMatrix(BSRMatrix &&o)
        : rows(o.rows), cols(o.cols), nnz_blocks(o.nnz_blocks),
          values(o.values), col_indices(o.col_indices), row_ptr(o.row_ptr)
    { o.values = nullptr; o.col_indices = nullptr; o.row_ptr = nullptr; }
};

// ==================== 2. INT8 QUANTIZED BSR (sənin metod) ====================
// float32 → int8_t: 4x yaddaş azalması
// formula: real_val ≈ int8_val * scale   (per-block scale)
struct BSRMatrixQ {
    size_t  rows, cols, nnz_blocks;
    int8_t  *values;     // quantized: int8_t [-127..+127]  (float32-nin 1/4-i)
    float   *scales;     // per-block dequantization scale
    int     *col_indices;
    int     *row_ptr;

    BSRMatrixQ() : rows(0), cols(0), nnz_blocks(0),
                   values(nullptr), scales(nullptr),
                   col_indices(nullptr), row_ptr(nullptr) {}
    BSRMatrixQ(const BSRMatrixQ &) = delete;
    BSRMatrixQ &operator=(const BSRMatrixQ &) = delete;
    BSRMatrixQ(BSRMatrixQ &&o)
        : rows(o.rows), cols(o.cols), nnz_blocks(o.nnz_blocks),
          values(o.values), scales(o.scales),
          col_indices(o.col_indices), row_ptr(o.row_ptr)
    { o.values=nullptr; o.scales=nullptr; o.col_indices=nullptr; o.row_ptr=nullptr; }
};

// ==================== ENGINE NAMESPACE DECLARATIONS ====================
namespace Engine {

// Yaddaş
float  *allocate_aligned(size_t size);

// Phase 1: DENSE BUFFER OLMADAN birbaşa BSR generate et
//   density: hər blokun aktiv olma ehtimalı (0.0 - 1.0)
BSRMatrix<float> generate_sparse_bsr(size_t R, size_t C, float density = 0.15f);

// Phase 2: Float BSR → Int8 Quantized BSR  (sənin metod)
BSRMatrixQ quantize_bsr(const BSRMatrix<float> &A);

// CPU SpMV kernelləri
void execute_cpu_avx2_f32 (const BSRMatrix<float>  &A, const float *x, float *y);
void execute_cpu_avx2_int8(const BSRMatrixQ        &A, const float *x, float *y);

// Köhnə compress funksiyası (kiçik N üçün saxlanılır)
BSRMatrix<float> compress(int R, int C, const float *dense);

} // namespace Engine
