#define _GNU_SOURCE
#include "util.h"
#include <immintrin.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Define block sizes for cache and register tiling
#define BLOCK_SIZE 128
#define MR 4 // Register block size for M dimension
#define NR 8 // Register block size for N dimension (fits one __m256)

// Rearranges a panel of A for contiguous memory access in the micro-kernel.
// This improves spatial locality and helps the prefetcher.
static void pack_A_panel(const float *A, float *packed_A, int M_dim, int K_dim, int K_lda) {
  int pack_idx = 0;
  for (int i = 0; i < M_dim; i += MR) {
    const int M_strip_end = (i + MR < M_dim) ? i + MR : M_dim;
    for (int k = 0; k < K_dim; ++k) {
      for (int i_inner = i; i_inner < M_strip_end; ++i_inner) {
        packed_A[pack_idx++] = A[i_inner * K_lda + k];
      }
      // Pad with zeros if M_dim is not a multiple of MR for consistent kernel logic
      for (int i_pad = M_strip_end; i_pad < i + MR; ++i_pad) {
        packed_A[pack_idx++] = 0.0f;
      }
    }
  }
}

// Packs a panel of B by copying it to a contiguous buffer to improve cache performance.
static void pack_B_panel(const float *B, float *packed_B, int K_dim, int N_dim, int N_lda) {
  for (int k = 0; k < K_dim; ++k) {
    memcpy(packed_B + k * N_dim, B + k * N_lda, N_dim * sizeof(float));
  }
}

// The core computation kernel: computes a 4x8 sub-matrix of C using AVX2/FMA.
static void micro_kernel_4x8(int K_block_dim, const float *A, const float *B, float *C,
                             int ldb_packed, int ldc, int kk) {
  __m256 c_regs[MR];

  // If this is the first block in the K dimension, initialize C registers to zero.
  // Otherwise, load the existing values from C for accumulation.
  if (kk == 0) {
    for (int i = 0; i < MR; ++i) {
      c_regs[i] = _mm256_setzero_ps();
    }
  } else {
    for (int i = 0; i < MR; ++i) {
      c_regs[i] = _mm256_loadu_ps(&C[i * ldc]);
    }
  }

  const float *a_ptr = A;
  const float *b_ptr = B;

  for (int k = 0; k < K_block_dim; ++k) {
    __m256 b_vec = _mm256_loadu_ps(b_ptr);

    // Broadcast A elements to all lanes of AVX registers
    __m256 a0_br = _mm256_set1_ps(a_ptr[0]);
    __m256 a1_br = _mm256_set1_ps(a_ptr[1]);
    __m256 a2_br = _mm256_set1_ps(a_ptr[2]);
    __m256 a3_br = _mm256_set1_ps(a_ptr[3]);

    // Perform Fused Multiply-Add operations
    c_regs[0] = _mm256_fmadd_ps(a0_br, b_vec, c_regs[0]);
    c_regs[1] = _mm256_fmadd_ps(a1_br, b_vec, c_regs[1]);
    c_regs[2] = _mm256_fmadd_ps(a2_br, b_vec, c_regs[2]);
    c_regs[3] = _mm256_fmadd_ps(a3_br, b_vec, c_regs[3]);

    a_ptr += MR;
    b_ptr += ldb_packed;
  }

  // Store results back to C matrix
  for (int i = 0; i < MR; ++i) {
    _mm256_storeu_ps(&C[i * ldc], c_regs[i]);
  }
}

void matmul(const float *A, const float *B, float *C, int M, int N, int K,
            int num_threads) {
  omp_set_num_threads(num_threads);

  // Start parallel region. Each thread will have its own private packed buffers.
  #pragma omp parallel
  {
    // These buffers are thread-private
    float *packed_A = (float *)_mm_malloc(BLOCK_SIZE * BLOCK_SIZE * sizeof(float), 32);
    float *packed_B = (float *)_mm_malloc(BLOCK_SIZE * BLOCK_SIZE * sizeof(float), 32);
    if (!packed_A || !packed_B) {
      // In a real scenario, handle this more gracefully.
      // For this assignment, a simple exit is sufficient.
      fprintf(stderr, "Thread failed to allocate packed buffers\n");
      exit(EXIT_FAILURE);
    }
    
    // Distribute the outer loop over M (row blocks) among threads.
    // Dynamic scheduling helps balance the load, especially for non-uniform matrix sizes.
    #pragma omp for schedule(dynamic)
    for (int ii = 0; ii < M; ii += BLOCK_SIZE) {
      const int i_end = ii + BLOCK_SIZE < M ? ii + BLOCK_SIZE : M;
      const int M_block_dim = i_end - ii;

      for (int kk = 0; kk < K; kk += BLOCK_SIZE) {
        const int k_end = kk + BLOCK_SIZE < K ? kk + BLOCK_SIZE : K;
        const int K_block_dim = k_end - kk;
        
        // Pack the panel of A for this M-K block
        pack_A_panel(&A[ii * K + kk], packed_A, M_block_dim, K_block_dim, K);

        for (int jj = 0; jj < N; jj += BLOCK_SIZE) {
          const int j_end = jj + BLOCK_SIZE < N ? jj + BLOCK_SIZE : N;
          const int N_block_dim = j_end - jj;

          // Pack the panel of B for this K-N block
          pack_B_panel(&B[kk * N + jj], packed_B, K_block_dim, N_block_dim, N);

          int i = 0;
          // Main loop: process full 4x8 register blocks
          for (; i + MR - 1 < M_block_dim; i += MR) {
            int j = 0;
            for (; j + NR - 1 < N_block_dim; j += NR) {
              micro_kernel_4x8(K_block_dim, &packed_A[i * K_block_dim],
                               &packed_B[j], &C[(ii + i) * N + (jj + j)],
                               N_block_dim, N, kk);
            }
            // Cleanup for remaining columns within the current M-strip
            for (; j < N_block_dim; ++j) {
              float sum0 = 0, sum1 = 0, sum2 = 0, sum3 = 0;
              for (int k = 0; k < K_block_dim; ++k) {
                float b_val = B[(kk + k) * N + (jj + j)];
                sum0 += A[(ii + i + 0) * K + (kk + k)] * b_val;
                sum1 += A[(ii + i + 1) * K + (kk + k)] * b_val;
                sum2 += A[(ii + i + 2) * K + (kk + k)] * b_val;
                sum3 += A[(ii + i + 3) * K + (kk + k)] * b_val;
              }
              if (kk == 0) {
                C[(ii + i + 0) * N + (jj + j)] = sum0;
                C[(ii + i + 1) * N + (jj + j)] = sum1;
                C[(ii + i + 2) * N + (jj + j)] = sum2;
                C[(ii + i + 3) * N + (jj + j)] = sum3;
              } else {
                C[(ii + i + 0) * N + (jj + j)] += sum0;
                C[(ii + i + 1) * N + (jj + j)] += sum1;
                C[(ii + i + 2) * N + (jj + j)] += sum2;
                C[(ii + i + 3) * N + (jj + j)] += sum3;
              }
            }
          }

          // Cleanup for remaining rows in the block
          for (; i < M_block_dim; ++i) {
            for (int j = 0; j < N_block_dim; ++j) {
              float sum = 0;
              for (int k = 0; k < K_block_dim; ++k) {
                sum += A[(ii + i) * K + (kk + k)] * B[(kk + k) * N + (jj + j)];
              }
              if (kk == 0)
                C[(ii + i) * N + (jj + j)] = sum;
              else
                C[(ii + i) * N + (jj + j)] += sum;
            }
          }
        }
      }
    }
    _mm_free(packed_A);
    _mm_free(packed_B);
  }
}