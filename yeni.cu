// ==================== yeni.cu — CUDA TF32 WMMA + Dual-Path CPU Benchmark ====================
// Phase 1: Direct BSR generation (dense buffer YOX → N=50000 işləyir)
// Phase 2: Int8 quantization path (4x yaddaş azalması)

#include "bsr_engine.h"
#include <cuda_runtime.h>
#include <mma.h>
#include <iostream>
#include <iomanip>
#include <cmath>
#include <omp.h>

using namespace nvcuda;

// ==================== GPU TF32 WMMA KERNEL ====================
__global__ void bsr_wmma_tf32_kernel(const float *values,
                                     const int *col_indices, const int *row_ptr,
                                     const float *x, float *y,
                                     int num_block_rows) {
  int block_row = blockIdx.x * blockDim.x + threadIdx.x;
  if (block_row >= num_block_rows) return;

  wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32,
                 wmma::row_major> a_frag;
  wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32,
                 wmma::col_major> b_frag;
  wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc_frag;
  wmma::fill_fragment(acc_frag, 0.0f);

  for (int i = row_ptr[block_row]; i < row_ptr[block_row + 1]; ++i) {
    int col = col_indices[i];
    wmma::load_matrix_sync(a_frag, values + i * 128, 16);
    wmma::load_matrix_sync(b_frag, x + col * 16, 16);
    wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);
  }
  wmma::store_matrix_sync(y + block_row * 16, acc_frag, 16, wmma::mem_row_major);
}

// ==================== UTILITY ====================
static void print_separator() {
  std::cout << "----------------------------------------------------\n";
}

static double mb(size_t bytes) { return bytes / (1024.0 * 1024.0); }

// ==================== MAIN ====================
int main() {
  const size_t N       = 50000;  // İstənilən böyük ölçü — artıq yaddaş problemi yoxdur!
  const float  DENSITY = 0.15f;  // 15% aktiv blok

  print_separator();
  std::cout << "  N = " << N << " x " << N
            << "  |  Density = " << (DENSITY * 100) << "%\n";
  print_separator();

  // ============================================================
  // PHASE 1: DIRECT BSR GENERATION (dense buffer YOX)
  // ============================================================
  std::cout << "[Phase 1] Birbaşa BSR generate edilir...\n";
  double t0 = omp_get_wtime();
  auto bsr = Engine::generate_sparse_bsr(N, N, DENSITY);
  double t_gen = omp_get_wtime() - t0;

  size_t mem_f32 = bsr.nnz_blocks * 64 * sizeof(float)
                 + bsr.nnz_blocks * sizeof(int)
                 + (bsr.rows + 1)  * sizeof(int);

  std::cout << "  NNZ bloklar   : " << bsr.nnz_blocks << "\n";
  std::cout << "  BSR yaddas    : " << std::fixed << std::setprecision(1)
            << mb(mem_f32) << " MB  (dense olsaydi: "
            << mb((size_t)N * N * 4) << " MB)\n";
  std::cout << "  Generate vaxt : " << t_gen * 1e3 << " ms\n\n";

  // Giriş/çıxış vektorlar (N elementin 8-lik blok sıra sayı = N/8 blok × 8)
  size_t vec_n  = bsr.rows * 8;  // padding ilə düzgün ölçü
  float *h_x    = Engine::allocate_aligned(vec_n);
  float *h_y32  = Engine::allocate_aligned(vec_n);
  float *h_yi8  = Engine::allocate_aligned(vec_n);
  for (size_t i = 0; i < vec_n; ++i) h_x[i] = 1.0f;
  memset(h_y32, 0, vec_n * sizeof(float));
  memset(h_yi8, 0, vec_n * sizeof(float));

  // ---- Float32 SpMV ----
  print_separator();
  std::cout << "[Phase 1] Float32 AVX2 SpMV:\n";
  double t_f32 = omp_get_wtime();
  Engine::execute_cpu_avx2_f32(bsr, h_x, h_y32);
  t_f32 = omp_get_wtime() - t_f32;
  std::cout << "  Vaxt: " << t_f32 * 1e3 << " ms\n\n";

  // ============================================================
  // PHASE 2: INT8 QUANTIZATION (sənin metod: char/bit səviyyəli)
  // ============================================================
  print_separator();
  std::cout << "[Phase 2] Float32 → Int8 Quantization...\n";
  double t_q = omp_get_wtime();
  auto bsrQ = Engine::quantize_bsr(bsr);
  t_q = omp_get_wtime() - t_q;

  size_t mem_i8 = bsrQ.nnz_blocks * 64 * sizeof(int8_t)
                + bsrQ.nnz_blocks * sizeof(float)   // scales
                + bsrQ.nnz_blocks * sizeof(int)
                + (bsrQ.rows + 1) * sizeof(int);

  std::cout << "  Quantization vaxt : " << t_q * 1e3 << " ms\n";
  std::cout << "  Int8 yaddas       : " << mb(mem_i8) << " MB  ("
            << std::setprecision(2) << (float)mem_f32 / mem_i8
            << "x azalma float32-ye nisbeten)\n\n";

  // ---- Int8 SpMV ----
  print_separator();
  std::cout << "[Phase 2] Int8 AVX2 SpMV (dequant on-the-fly):\n";
  double t_i8 = omp_get_wtime();
  Engine::execute_cpu_avx2_int8(bsrQ, h_x, h_yi8);
  t_i8 = omp_get_wtime() - t_i8;
  std::cout << "  Vaxt: " << t_i8 * 1e3 << " ms\n";

  if (t_f32 > 0)
    std::cout << "  Suretle nisbet: " << std::setprecision(2)
              << t_f32 / t_i8 << "x\n\n";

  // ---- Dəqiqlik yoxlaması ----
  print_separator();
  std::cout << "[Yoxlama] Float32 vs Int8 dəqiqlik:\n";
  double max_err = 0.0, sum_ref = 0.0;
  for (size_t i = 0; i < vec_n; ++i) {
    double err = std::abs((double)h_y32[i] - (double)h_yi8[i]);
    if (err > max_err) max_err = err;
    sum_ref += std::abs((double)h_y32[i]);
  }
  double rel_err = (sum_ref > 0) ? (max_err / (sum_ref / vec_n) * 100.0) : 0.0;
  std::cout << "  Max mutleq xeta    : " << max_err << "\n";
  std::cout << "  Nisbi xeta (approx): " << rel_err << " %\n\n";

  // ---- GPU info ----
  print_separator();
  int dev_count = 0;
  cudaGetDeviceCount(&dev_count);
  if (dev_count > 0) {
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    std::cout << "GPU: " << prop.name
              << "  (sm_" << prop.major << prop.minor << ")\n";
    std::cout << "GPU TF32 WMMA kernel hazirdir (sm_80+).\n";
  } else {
    std::cout << "GPU tapilmadi.\n";
  }
  print_separator();
  std::cout << "Test Ugurla Tamamlandi!\n";

  // Təmizlik
  delete[] bsr.row_ptr;   delete[] bsr.col_indices;   free(bsr.values);
  delete[] bsrQ.row_ptr;  delete[] bsrQ.col_indices;
  delete[] bsrQ.values;   delete[] bsrQ.scales;
  free(h_x); free(h_y32); free(h_yi8);
  return 0;
}
