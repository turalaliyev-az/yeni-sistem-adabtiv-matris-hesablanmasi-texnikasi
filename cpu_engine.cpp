// ==================== CPU ENGINE: AVX2 + FMA + INT8 QUANTIZATION ====================
// YALNIZ g++ ilə kompilyasiya edilir — immintrin.h burada təhlükəsizdir.

#include "bsr_engine.h"

#include <immintrin.h>   // AVX2 + FMA
#include <omp.h>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <climits>
#include <algorithm>
#include <numeric>

namespace Engine {

// ============================================================
// UTILITY
// ============================================================

float *allocate_aligned(size_t size) {
    if (size == 0) return nullptr;
    void *ptr = nullptr;
    if (posix_memalign(&ptr, 32, size * sizeof(float)) != 0)
        return nullptr;
    return reinterpret_cast<float *>(ptr);
}

// ============================================================
// PHASE 1: DIRECT BSR GENERATION — dense buffer YOX
// Yaddaş: O(nnz_blocks × 64) — N=50000, 15% → ~350 MB
// ============================================================
BSRMatrix<float> generate_sparse_bsr(size_t R, size_t C, float density) {
    BSRMatrix<float> bsr(R, C);

    std::vector<float> v_tmp;
    std::vector<int>   c_tmp;
    v_tmp.reserve((size_t)(bsr.rows * bsr.cols * density * 64 * 1.2));
    c_tmp.reserve((size_t)(bsr.rows * bsr.cols * density * 1.2));

    // density → int threshold (rand() % 1000 < threshold)
    int threshold = (int)(density * 1000.0f);

    for (size_t i = 0; i < bsr.rows; ++i) {
        bsr.row_ptr[i] = (int)c_tmp.size();
        for (size_t j = 0; j < bsr.cols; ++j) {
            // Dense buffer olmadan: ehtimal yoxlaması
            if (rand() % 1000 < threshold) {
                c_tmp.push_back((int)j);
                // 8x8 = 64 float blok dəyəri birbaşa generate
                for (int k = 0; k < 64; ++k)
                    v_tmp.push_back(((rand() % 200) - 100) * 0.01f); // [-1, +1]
            }
        }
    }
    bsr.row_ptr[bsr.rows] = (int)c_tmp.size();
    bsr.nnz_blocks         = c_tmp.size();

    // Hizalanmış yaddaşa köçür
    bsr.values      = allocate_aligned(v_tmp.size());
    bsr.col_indices = new int[c_tmp.size() + 1];
    std::copy(v_tmp.begin(), v_tmp.end(), bsr.values);
    std::copy(c_tmp.begin(), c_tmp.end(), bsr.col_indices);
    return bsr;
}

// ============================================================
// Köhnə compress (kiçik N üçün saxlanılır)
// ============================================================
BSRMatrix<float> compress(int R, int C, const float *dense) {
    BSRMatrix<float> bsr(R, C);
    std::vector<float> v_tmp;
    std::vector<int>   c_tmp;

    for (int i = 0; i < (int)bsr.rows; ++i) {
        bsr.row_ptr[i] = (int)c_tmp.size();
        for (int j = 0; j < (int)bsr.cols; ++j) {
            bool active = false;
            for (int r = 0; r < 8 && !active; ++r)
                for (int c = 0; c < 8 && !active; ++c)
                    if (dense[(i * 8 + r) * C + (j * 8 + c)] != 0.f)
                        active = true;
            if (active) {
                c_tmp.push_back(j);
                for (int r = 0; r < 8; ++r)
                    for (int c = 0; c < 8; ++c)
                        v_tmp.push_back(dense[(i * 8 + r) * C + (j * 8 + c)]);
            }
        }
    }
    bsr.row_ptr[bsr.rows] = (int)c_tmp.size();
    bsr.nnz_blocks         = c_tmp.size();
    bsr.values      = allocate_aligned(v_tmp.size());
    bsr.col_indices = new int[c_tmp.size() + 1];
    std::copy(v_tmp.begin(), v_tmp.end(), bsr.values);
    std::copy(c_tmp.begin(), c_tmp.end(), bsr.col_indices);
    return bsr;
}

// ============================================================
// PHASE 2a: FLOAT32 → INT8 QUANTIZATION (sənin metod)
// Per-block scale: max_abs / 127  →  int8 = round(val / scale)
// Yaddaş: 4x azalır (64 float = 256 byte  →  64 int8 = 64 byte)
// ============================================================
BSRMatrixQ quantize_bsr(const BSRMatrix<float> &A) {
    BSRMatrixQ Q;
    Q.rows        = A.rows;
    Q.cols        = A.cols;
    Q.nnz_blocks  = A.nnz_blocks;
    Q.row_ptr     = new int[A.rows + 1];
    Q.col_indices = new int[A.nnz_blocks + 1];
    Q.values      = new int8_t[A.nnz_blocks * 64];
    Q.scales      = new float [A.nnz_blocks];

    std::copy(A.row_ptr,     A.row_ptr     + A.rows + 1,    Q.row_ptr);
    std::copy(A.col_indices, A.col_indices + A.nnz_blocks,  Q.col_indices);

    for (size_t b = 0; b < A.nnz_blocks; ++b) {
        const float *src = A.values + b * 64;

        // Per-block max_abs → scale
        float max_abs = 1e-9f;
        for (int k = 0; k < 64; ++k)
            max_abs = std::max(max_abs, std::abs(src[k]));

        float scale   = max_abs / 127.0f;
        Q.scales[b]   = scale;

        // Quantize: float → int8
        int8_t *dst = Q.values + b * 64;
        for (int k = 0; k < 64; ++k) {
            int v = (int)std::round(src[k] / scale);
            // clamp [-127, +127]
            if (v >  127) v =  127;
            if (v < -127) v = -127;
            dst[k] = (int8_t)v;
        }
    }
    return Q;
}

// ============================================================
// PHASE 2b: FLOAT32 AVX2 SpMV   (müqayisə üçün)
// ============================================================
void execute_cpu_avx2_f32(const BSRMatrix<float> &A,
                          const float *x, float *y) {
#pragma omp parallel for schedule(dynamic)
    for (int i = 0; i < (int)A.rows; ++i) {
        __m256 y_acc = _mm256_setzero_ps();
        for (int j = A.row_ptr[i]; j < A.row_ptr[i + 1]; ++j) {
            __m256 x_vec = _mm256_loadu_ps(x + A.col_indices[j] * 8);
            for (int r = 0; r < 8; ++r) {
                __m256 row_v = _mm256_loadu_ps(&A.values[j * 64 + r * 8]);
                // dot(row_v, x_vec) → y_acc[r]
                __m256 prod = _mm256_mul_ps(row_v, x_vec);
                __m128 lo   = _mm256_castps256_ps128(prod);
                __m128 hi   = _mm256_extractf128_ps(prod, 1);
                __m128 s4   = _mm_add_ps(lo, hi);
                __m128 s2   = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
                __m128 s1   = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
                ((float *)(&y_acc))[r] += _mm_cvtss_f32(s1);
            }
        }
        __m256 cur = _mm256_loadu_ps(y + i * 8);
        _mm256_storeu_ps(y + i * 8, _mm256_add_ps(cur, y_acc));
    }
}

// ============================================================
// PHASE 2c: INT8 QUANTIZED AVX2 SpMV (sənin metod)
// int8 dəyərləri yüklə → float-a çevir (scale) → AVX2 fmadd
// ============================================================
void execute_cpu_avx2_int8(const BSRMatrixQ &A,
                           const float *x, float *y) {
#pragma omp parallel for schedule(dynamic)
    for (int i = 0; i < (int)A.rows; ++i) {
        __m256 y_acc = _mm256_setzero_ps();
        for (int j = A.row_ptr[i]; j < A.row_ptr[i + 1]; ++j) {
            float scale        = A.scales[j];
            const int8_t *blk  = A.values + j * 64;
            __m256 x_vec       = _mm256_loadu_ps(x + A.col_indices[j] * 8);

            for (int r = 0; r < 8; ++r) {
                // int8 × 8 → float × 8  (dequantize on-the-fly)
                const int8_t *row_i8 = blk + r * 8;
                __m128i q8 = _mm_loadl_epi64((const __m128i *)row_i8); // 8×int8
                __m128i q16 = _mm_cvtepi8_epi16(q8);    // 8×int16
                __m128i q32_lo = _mm_cvtepi16_epi32(q16);
                __m128i q32_hi = _mm_cvtepi16_epi32(_mm_srli_si128(q16, 8));
                __m128 f_lo = _mm_mul_ps(_mm_cvtepi32_ps(q32_lo),
                                         _mm_set1_ps(scale));
                __m128 f_hi = _mm_mul_ps(_mm_cvtepi32_ps(q32_hi),
                                         _mm_set1_ps(scale));
                __m256 row_f = _mm256_set_m128(f_hi, f_lo); // 8×float

                // dot(row_f, x_vec) → scalar → y_acc[r]
                __m256 prod = _mm256_mul_ps(row_f, x_vec);
                __m128 lo   = _mm256_castps256_ps128(prod);
                __m128 hi   = _mm256_extractf128_ps(prod, 1);
                __m128 s4   = _mm_add_ps(lo, hi);
                __m128 s2   = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
                __m128 s1   = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
                ((float *)(&y_acc))[r] += _mm_cvtss_f32(s1);
            }
        }
        __m256 cur = _mm256_loadu_ps(y + i * 8);
        _mm256_storeu_ps(y + i * 8, _mm256_add_ps(cur, y_acc));
    }
}

} // namespace Engine
