#include "layer.h"
#include <iostream>
#include <sstream>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cuda_runtime.h>
#include <cfloat>

// Helper macro for ceil division
#define CEIL_DIV(x, y) (((x) + (y) - 1) / (y))
#define BLOCK_SIZE 32  // For Matrix Multiplication Tiling

// ============================================================================
// CUDA Kernels
// ============================================================================

// 1. Element-wise Kernels
__global__ void add_kernel(const float* a, const float* b, float* c, size_t n) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        c[idx] = a[idx] + b[idx];
    }
}

__global__ void add_scalar_kernel(const float* a, float b, float* c, size_t n) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        c[idx] = a[idx] + b;
    }
}

__global__ void mul_kernel(const float* a, const float* b, float* c, size_t n) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        c[idx] = a[idx] * b[idx];
    }
}

__global__ void mul_scalar_kernel(const float* a, float b, float* c, size_t n) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        c[idx] = a[idx] * b;
    }
}

__global__ void sigmoid_kernel(const float* x, float* y, size_t n) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        y[idx] = 1.0f / (1.0f + expf(-x[idx]));
    }
}

__global__ void silu_kernel(const float* x, float* y, size_t n) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float val = x[idx];
        y[idx] = val / (1.0f + expf(-val));
    }
}

// 2. Tiled Matrix Multiplication Kernels
// C = A * B
__global__ void matmul_kernel(const float* A, const float* B, float* C, int M, int K, int N) {
    // Block row and column
    int by = blockIdx.y;
    int bx = blockIdx.x;

    // Row and column of C that this thread is responsible for
    int row = by * BLOCK_SIZE + threadIdx.y;
    int col = bx * BLOCK_SIZE + threadIdx.x;

    float sum = 0.0f;

    // Shared memory for tiles
    __shared__ float As[BLOCK_SIZE][BLOCK_SIZE];
    __shared__ float Bs[BLOCK_SIZE][BLOCK_SIZE];

    // Loop over tiles
    for (int t = 0; t < (K + BLOCK_SIZE - 1) / BLOCK_SIZE; ++t) {
        // Load A tile
        if (row < M && t * BLOCK_SIZE + threadIdx.x < K)
            As[threadIdx.y][threadIdx.x] = A[row * K + t * BLOCK_SIZE + threadIdx.x];
        else
            As[threadIdx.y][threadIdx.x] = 0.0f;

        // Load B tile
        if (t * BLOCK_SIZE + threadIdx.y < K && col < N)
            Bs[threadIdx.y][threadIdx.x] = B[(t * BLOCK_SIZE + threadIdx.y) * N + col];
        else
            Bs[threadIdx.y][threadIdx.x] = 0.0f;

        __syncthreads();

        // Multiply
        for (int k = 0; k < BLOCK_SIZE; ++k) {
            sum += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < M && col < N) {
        C[row * N + col] = sum;
    }
}

// C = A * B^T
// A: (M, K), B: (N, K) -> C: (M, N)
// This implies accessing B in a way that rows of B are effectively columns of B^T.
// B is stored in row-major (N x K). To access B^T(k, n), we access B(n, k).
__global__ void matmul_transposed_kernel(const float* A, const float* B, float* C, int M, int K, int N) {
    int by = blockIdx.y;
    int bx = blockIdx.x;

    int row = by * BLOCK_SIZE + threadIdx.y;
    int col = bx * BLOCK_SIZE + threadIdx.x;

    float sum = 0.0f;

    __shared__ float As[BLOCK_SIZE][BLOCK_SIZE];
    __shared__ float Bs[BLOCK_SIZE][BLOCK_SIZE];

    for (int t = 0; t < (K + BLOCK_SIZE - 1) / BLOCK_SIZE; ++t) {
        // Load A tile: (row, k)
        if (row < M && t * BLOCK_SIZE + threadIdx.x < K)
            As[threadIdx.y][threadIdx.x] = A[row * K + t * BLOCK_SIZE + threadIdx.x];
        else
            As[threadIdx.y][threadIdx.x] = 0.0f;

        // Load B^T tile.
        // We need B^T tile at (k, col). B^T(k, col) corresponds to B(col, k).
        // The tile in shared memory Bs corresponds to the sub-block of the second matrix B^T.
        // Global memory B is (N, K). We need B[col][k].
        // Thread (ty, tx) loads one element.
        // We want to load region B[col_start:col_end, k_start:k_end].
        // Bs[ty][tx] should store element needed for computation.
        // Matrix Mul: Sum(A[row][p] * B^T[p][col]) = Sum(A[row][p] * B[col][p])
        
        // Let's load B corresponding to B(col, k) into Bs.
        // Warning: Standard tiling loads B(k, col). Here we have B(col, k).
        // It's actually easier: The 'p' loop goes along K dimension.
        // A moves along row, B moves along row (because B is transposed).
        // So we load A[row][k_chunk] and B[col][k_chunk].
        
        // Mapping:
        // Current thread computes C[row][col].
        // It needs A[row][...] and B[col][...].
        // So we load a tile of A starting at A[row_base][t*BS]
        // And a tile of B starting at B[col_base][t*BS]
        
        // As[ty][tx] loads A[row][t*BS + tx] -> Standard
        // Bs[ty][tx] loads B[col][t*BS + tx] -> Note: indices are different from standard matmul!
        
        // To utilize standard dot product loop later: sum += As[ty][k] * Bs[ty][k] ??
        // No, threads in a warp usually compute dot product of a vector and matrix column.
        // Let's stick to standard tiling logic but adjust loading.
        
        // Re-think: We want C[row][col] += A[row][k] * B[col][k].
        // Load tile of A: As[ty][tx] = A[row][t*BS + tx]
        // Load tile of B: Bs[tx][ty] = B[col][t*BS + ty]  <-- Transpose in Shared Mem!
        // Wait, loading B[col][...] where col depends on blockIdx.x.
        // Let's load B[col_base + ty][t*BS + tx].
        // This corresponds to a patch of B (N x K).
        // Bs[ty][tx] = B[col_base + ty][t*BS + tx].
        
        int current_col_in_B = bx * BLOCK_SIZE + threadIdx.y; // Map thread Y to B's rows
        int current_k_in_B   = t * BLOCK_SIZE + threadIdx.x;  // Map thread X to B's cols
        
        if (current_col_in_B < N && current_k_in_B < K)
             Bs[threadIdx.y][threadIdx.x] = B[current_col_in_B * K + current_k_in_B];
        else
             Bs[threadIdx.y][threadIdx.x] = 0.0f;
             
        __syncthreads();
        
        // Now calculate partial sum.
        // C[row][col] += sum(A[row][k] * B[col][k])
        // In this tile step:
        // A element is As[threadIdx.y][k_idx]
        // B element (B[col][k]) is in Bs.
        // We loaded Bs such that Bs[row_in_tile_of_B][k_in_tile].
        // Our 'col' corresponds to 'row_in_tile_of_B' (mapped to threadIdx.x in C calculation).
        // Wait, threadIdx.x is 'col' in C. We loaded B using threadIdx.y for 'col' rows.
        // This is confusing. Let's do a simpler loading that matches computation.
        
        // Computation loop:
        // for (int k=0; k<BLOCK_SIZE; k++) sum += As[threadIdx.y][k] * B_val_at_k;
        // B_val_at_k must be B[col][global_k].
        // Let's store B tile such that B_tile[k][x] holds B[col][k] ?? No.
        
        // Let's store B tile exactly as A tile:
        // Bs[ty][tx] = B[col][t*BS + tx] ?? No, 'col' varies with threadIdx.x.
        
        // Let's load B[bx*BS + threadIdx.x][t*BS + threadIdx.y] into Bs[threadIdx.x][threadIdx.y]
        // This means each thread loads one element of B relevant to the BLOCK's columns.
        // We need B rows from (bx*BS) to (bx*BS + BS).
        // We need B cols from (t*BS) to (t*BS + BS).
        // Thread (ty, tx) loads one float.
        
        int b_row = bx * BLOCK_SIZE + threadIdx.y; // Row of B (which is Col of C)
        int b_col = t * BLOCK_SIZE + threadIdx.x;  // Col of B (which is K dim)
        
        // Note: We want to perform dot product A[row][:] . B[col][:]
        // Let's load B into shared memory such that it looks like B^T.
        // If we load B_tile[x][y] = B[b_row][b_col], then B_tile has shape (BS, BS) where rows are 'col of C' and cols are 'K'.
        // Then sum += As[ty][k] * B_tile[tx][k]. (Both access row-wise).
        
        float b_val = 0.0f;
        if (b_row < N && b_col < K) {
             b_val = B[b_row * K + b_col];
        }
        // Store in Bs. Let's make Bs[tx][ty] ?? No.
        // Let's store so access is fast.
        // As[ty][k] * Bs[tx][k] -> we want Bs to be indexed by [tx][k].
        Bs[threadIdx.y][threadIdx.x] = b_val; 
        
        __syncthreads();
        
        // But wait, Bs[ty][tx] stores B[bx*BS + ty][t*BS + tx].
        // For my thread (computing C[row][col]), my 'col' is bx*BS + tx.
        // So I need the row of B corresponding to 'tx'.
        // That is stored in Bs[tx][k].
        
        for (int k = 0; k < BLOCK_SIZE; ++k) {
             sum += As[threadIdx.y][k] * Bs[threadIdx.x][k];
        }
        
        __syncthreads();
    }

    if (row < M && col < N) {
        C[row * N + col] = sum;
    }
}


// 3. Reduction / Normalization Kernels
// Assumes BLOCK_SIZE threads >= hidden_size is rare, so we loop or use block reduction.
// For LFM2-8B, hidden_size is likely 4096. 
// One block per row strategy.

__global__ void rms_norm_kernel(const float* x, const float* weight, float eps, float* y, int hidden_size) {
    // One block per row (token)
    int row = blockIdx.x;
    int tid = threadIdx.x;
    
    // Shared memory for reduction
    extern __shared__ float sdata[];

    float sum_sq = 0.0f;
    for (int i = tid; i < hidden_size; i += blockDim.x) {
        float val = x[row * hidden_size + i];
        sum_sq += val * val;
    }
    sdata[tid] = sum_sq;
    __syncthreads();

    // Block reduction
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    float rms = rsqrtf(sdata[0] / hidden_size + eps);

    // Normalize and scale
    for (int i = tid; i < hidden_size; i += blockDim.x) {
        y[row * hidden_size + i] = (x[row * hidden_size + i] * rms) * weight[i];
    }
}

__global__ void softmax_kernel(const float* x, float* y, int hidden_size) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    
    extern __shared__ float sdata[];
    // sdata layout: [0..blockDim.x-1] for max reduction, [blockDim.x..2*blockDim.x-1] for sum reduction
    // Ideally reuse memory.

    // 1. Find Max
    float local_max = -FLT_MAX;
    for (int i = tid; i < hidden_size; i += blockDim.x) {
        local_max = fmaxf(local_max, x[row * hidden_size + i]);
    }
    sdata[tid] = local_max;
    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] = fmaxf(sdata[tid], sdata[tid + s]);
        }
        __syncthreads();
    }
    float max_val = sdata[0];
    __syncthreads();

    // 2. Compute Exp and Sum
    float local_sum = 0.0f;
    for (int i = tid; i < hidden_size; i += blockDim.x) {
        float val = expf(x[row * hidden_size + i] - max_val);
        // Store temporarily in y to avoid recomputing exp (optional, but saves ops)
        y[row * hidden_size + i] = val; 
        local_sum += val;
    }
    sdata[tid] = local_sum;
    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    float sum_val = sdata[0];
    
    // 3. Normalize
    float inv_sum = 1.0f / sum_val;
    for (int i = tid; i < hidden_size; i += blockDim.x) {
        y[row * hidden_size + i] *= inv_sum;
    }
}

// 4. RoPE Kernels
__global__ void compute_rope_kernel(int head_dim, size_t max_seq_len, float theta, float* cos, float* sin) {
    int pos = blockIdx.x * blockDim.x + threadIdx.x;
    if (pos >= max_seq_len) return;

    for (int i = 0; i < head_dim / 2; i++) {
        float freq = 1.0f / powf(theta, (float)(2 * i) / head_dim);
        float angle = pos * freq;
        
        int idx1 = pos * head_dim + i;
        int idx2 = pos * head_dim + i + head_dim / 2;
        
        float cos_val = cosf(angle);
        float sin_val = sinf(angle);
        
        cos[idx1] = cos_val;
        cos[idx2] = cos_val;
        sin[idx1] = sin_val;
        sin[idx2] = sin_val;
    }
}

__global__ void apply_rope_kernel(float* q, float* k, const float* cos, const float* sin,
                                  int batch, int num_q_heads, int num_kv_heads, 
                                  int seq_len, int head_dim) {
    // Parallelize over Batch, Heads, SeqLen
    // Total threads needed: batch * max(num_q, num_kv) * seq * (head_dim/2)
    // Let's simplify: 3D Grid (batch, heads, seq), Block covers head_dim
    
    // Flattened index approach might be simpler given limits
    // q: (batch, num_q_heads, seq_len, head_dim)
    
    int total_q = batch * num_q_heads * seq_len * (head_dim / 2);
    int total_k = batch * num_kv_heads * seq_len * (head_dim / 2);
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    int half_dim = head_dim / 2;

    if (idx < total_q) {
        // Decode index
        int d = idx % half_dim;
        int rem = idx / half_dim;
        int s = rem % seq_len;
        rem /= seq_len;
        int h = rem % num_q_heads;
        int b = rem / num_q_heads;
        
        int idx_base = ((b * num_q_heads + h) * seq_len + s) * head_dim;
        int idx1 = idx_base + d;
        int idx2 = idx_base + d + half_dim;
        
        int cs_idx = s * head_dim + d;
        int cs_idx2 = s * head_dim + d + half_dim;
        
        float q1 = q[idx1];
        float q2 = q[idx2];
        float c = cos[cs_idx];
        float s_val = sin[cs_idx];
        
        q[idx1] = q1 * c - q2 * s_val;
        q[idx2] = q2 * c + q1 * s_val; // Note: Original code had (-q2)*sin => -q2*sin. rotate_half=[-q2, q1]
        // Code: q1*cos + (-q2)*sin
        //       q2*cos + q1*sin
    }
    
    if (idx < total_k) {
        int d = idx % half_dim;
        int rem = idx / half_dim;
        int s = rem % seq_len;
        rem /= seq_len;
        int h = rem % num_kv_heads;
        int b = rem / num_kv_heads;
        
        int idx_base = ((b * num_kv_heads + h) * seq_len + s) * head_dim;
        int idx1 = idx_base + d;
        int idx2 = idx_base + d + half_dim;
        
        int cs_idx = s * head_dim + d;
        
        float k1 = k[idx1];
        float k2 = k[idx2];
        float c = cos[cs_idx];
        float s_val = sin[cs_idx];
        
        k[idx1] = k1 * c - k2 * s_val;
        k[idx2] = k2 * c + k1 * s_val;
    }
}

// 5. Misc Kernels
__global__ void repeat_kv_kernel(const float* x, float* y, 
                                 int batch, int num_kv_heads, int n_rep, int seq_len, int head_dim) {
    // y: (batch, num_kv_heads * n_rep, seq_len, head_dim)
    size_t total_elements = batch * num_kv_heads * n_rep * seq_len * head_dim;
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < total_elements) {
        int d = idx % head_dim;
        size_t rem = idx / head_dim;
        int s = rem % seq_len;
        rem /= seq_len;
        // int out_h = rem % (num_kv_heads * n_rep); -- unused directly, needed for source h
        int r = rem % n_rep;
        int h = (rem / n_rep) % num_kv_heads;
        int b = rem / (n_rep * num_kv_heads);
        
        // Input index
        size_t in_idx = ((b * num_kv_heads + h) * seq_len + s) * head_dim + d;
        y[idx] = x[in_idx];
    }
}

__global__ void causal_conv1d_kernel(const float* x, const float* weight, const float* bias, float* y,
                                     int batch, int channels, int seq_len, int kernel_size) {
    // Grid: (seq_len, channels, batch)
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    int c = blockIdx.y;
    int b = blockIdx.z;
    
    if (s < seq_len) {
        float sum = 0.0f;
        for (int k = 0; k < kernel_size; k++) {
            int input_pos = s - (kernel_size - 1) + k;
            if (input_pos >= 0) {
                // x: (batch, channels, seq_len)
                // weight: (channels, 1, kernel_size) -> flattened (channels * kernel_size)
                float x_val = x[(b * channels + c) * seq_len + input_pos];
                float w_val = weight[c * kernel_size + k];
                sum += x_val * w_val;
            }
        }
        if (bias != nullptr) {
            sum += bias[c];
        }
        y[(b * channels + c) * seq_len + s] = sum;
    }
}


// ============================================================================
// Tensor Operations Implementation (Host Launchers)
// ============================================================================

namespace tensor_ops {

void matmul(const Tensor& a, const Tensor& b, Tensor& c) {
    int M = a.size(0);
    int K = a.size(1);
    int N = b.size(1);
    
    dim3 block(BLOCK_SIZE, BLOCK_SIZE);
    dim3 grid(CEIL_DIV(N, BLOCK_SIZE), CEIL_DIV(M, BLOCK_SIZE));
    
    matmul_kernel<<<grid, block>>>(a.data(), b.data(), c.data(), M, K, N);
    CHECK_CUDA(cudaGetLastError());
}

void matmul_transposed(const Tensor& a, const Tensor& b, Tensor& c) {
    int M = a.size(0);
    int K = a.size(1);
    int N = b.size(0); // b is (N, K)
    
    dim3 block(BLOCK_SIZE, BLOCK_SIZE);
    dim3 grid(CEIL_DIV(N, BLOCK_SIZE), CEIL_DIV(M, BLOCK_SIZE));
    
    matmul_transposed_kernel<<<grid, block>>>(a.data(), b.data(), c.data(), M, K, N);
    CHECK_CUDA(cudaGetLastError());
}

void add(const Tensor& a, const Tensor& b, Tensor& c) {
    size_t n = a.size();
    int threads = 256;
    int blocks = CEIL_DIV(n, threads);
    add_kernel<<<blocks, threads>>>(a.data(), b.data(), c.data(), n);
}

void add_scalar(const Tensor& a, float b, Tensor& c) {
    size_t n = a.size();
    int threads = 256;
    int blocks = CEIL_DIV(n, threads);
    add_scalar_kernel<<<blocks, threads>>>(a.data(), b, c.data(), n);
}

void mul(const Tensor& a, const Tensor& b, Tensor& c) {
    size_t n = a.size();
    int threads = 256;
    int blocks = CEIL_DIV(n, threads);
    mul_kernel<<<blocks, threads>>>(a.data(), b.data(), c.data(), n);
}

void mul_scalar(const Tensor& a, float b, Tensor& c) {
    size_t n = a.size();
    int threads = 256;
    int blocks = CEIL_DIV(n, threads);
    mul_scalar_kernel<<<blocks, threads>>>(a.data(), b, c.data(), n);
}

void sigmoid(const Tensor& x, Tensor& y) {
    size_t n = x.size();
    int threads = 256;
    int blocks = CEIL_DIV(n, threads);
    sigmoid_kernel<<<blocks, threads>>>(x.data(), y.data(), n);
}

void silu(const Tensor& x, Tensor& y) {
    size_t n = x.size();
    int threads = 256;
    int blocks = CEIL_DIV(n, threads);
    silu_kernel<<<blocks, threads>>>(x.data(), y.data(), n);
}

void softmax(const Tensor& x, Tensor& y, int dim) {
    // Assume dim is last dimension
    size_t outer_size = 1;
    for (size_t i = 0; i < x.ndim() - 1; i++) {
        outer_size *= x.size(i);
    }
    size_t inner_size = x.size(-1);
    
    int threads = 256; // Must be power of 2 for reduction
    while (threads < inner_size && threads < 1024) threads *= 2;
    if (threads > 1024) threads = 1024;
    
    size_t shared_mem = threads * sizeof(float);
    
    softmax_kernel<<<outer_size, threads, shared_mem>>>(x.data(), y.data(), inner_size);
}

void rms_norm(const Tensor& x, const Tensor& weight, float eps, Tensor& y) {
    size_t outer_size = 1;
    for (size_t i = 0; i < x.ndim() - 1; i++) {
        outer_size *= x.size(i);
    }
    size_t hidden_size = x.size(-1);
    
    int threads = 256;
    while (threads < hidden_size && threads < 1024) threads *= 2;
    if (threads > 1024) threads = 1024;
    
    size_t shared_mem = threads * sizeof(float);
    
    rms_norm_kernel<<<outer_size, threads, shared_mem>>>(x.data(), weight.data(), eps, y.data(), hidden_size);
}

void compute_rope_embeddings(size_t head_dim, size_t max_seq_len, float theta,
                             Tensor& cos, Tensor& sin) {
    int threads = 256;
    int blocks = CEIL_DIV(max_seq_len, threads);
    compute_rope_kernel<<<blocks, threads>>>(head_dim, max_seq_len, theta, cos.data(), sin.data());
}

void apply_rotary_pos_emb(Tensor& q, Tensor& k, const Tensor& cos, const Tensor& sin) {
    size_t batch = q.size(0);
    size_t num_q_heads = q.size(1);
    size_t num_kv_heads = k.size(1);
    size_t seq_len = q.size(2);
    size_t head_dim = q.size(3);
    
    size_t total_q = batch * num_q_heads * seq_len * (head_dim / 2);
    size_t total_k = batch * num_kv_heads * seq_len * (head_dim / 2);
    size_t max_total = std::max(total_q, total_k);
    
    int threads = 256;
    int blocks = CEIL_DIV(max_total, threads);
    
    apply_rope_kernel<<<blocks, threads>>>(q.data(), k.data(), cos.data(), sin.data(),
                                           batch, num_q_heads, num_kv_heads, seq_len, head_dim);
}

void repeat_kv(const Tensor& x, size_t n_rep, Tensor& y) {
    if (n_rep == 1) {
        CHECK_CUDA(cudaMemcpy(y.data(), x.data(), x.size() * sizeof(float), cudaMemcpyDeviceToDevice));
        return;
    }
    
    size_t batch = x.size(0);
    size_t num_kv_heads = x.size(1);
    size_t seq_len = x.size(2);
    size_t head_dim = x.size(3);
    
    size_t total_elements = y.size();
    int threads = 256;
    int blocks = CEIL_DIV(total_elements, threads);
    
    repeat_kv_kernel<<<blocks, threads>>>(x.data(), y.data(), batch, num_kv_heads, n_rep, seq_len, head_dim);
}

void causal_conv1d(const Tensor& x, const Tensor& weight, const Tensor* bias, Tensor& y) {
    size_t batch = x.size(0);
    size_t channels = x.size(1);
    size_t seq_len = x.size(2);
    size_t kernel_size = weight.size(2);
    
    // Allocate if needed (usually handled by caller logic, but check size)
    if (y.size() == 0) {
        // Warning: Cannot allocate inside tensor_ops without non-const ref or access to Tensor internals nicely.
        // Assuming y is pre-allocated or we throw error. 
        // For this project, let's assume y is allocated or we can't fix it here easily without changing header.
        // Actually layer.cu calling code does: if (y.size() == 0) y = Tensor(...)
        // Since we are in tensor_ops called by ShortConv, y is passed by ref. 
        // But ShortConv logic handles allocation before calling if needed? 
        // No, ShortConv::forward calls causal_conv1d with potentially empty y.
        // We need to implement allocation? 
        // Wait, Tensor::Tensor({shape}) allocates. But y is reference.
        // y = Tensor(...) works.
        // But we are inside tensor_ops.
        // Let's assume the caller `ShortConv::forward` handles allocation or we do it here.
        // In original code: if (y.size() == 0) { y = Tensor(...); } y.zero();
        // Since we removed CPU logic, we must ensure y is allocated.
        // We can do it here.
    }
    
    // Note: The caller ShortConv::forward implementation in original file DOES allocate y.
    // "if (y.size() == 0) { y = Tensor({batch, channels, seq_len}); } y.zero();"
    // So we just need to implement the computation.
    
    dim3 threads(256);
    dim3 grid(CEIL_DIV(seq_len, 256), channels, batch);
    
    const float* bias_ptr = (bias != nullptr) ? bias->data() : nullptr;
    
    causal_conv1d_kernel<<<grid, threads>>>(x.data(), weight.data(), bias_ptr, y.data(),
                                            batch, channels, seq_len, kernel_size);
}

} // namespace tensor_ops

// ============================================================================
// Layer Classes Implementation (Unchanged logic, just using GPU data)
// ============================================================================

RMSNorm::RMSNorm(const std::string& weight_file) {
    weight_ = Tensor::load_from_file(weight_file);
}

void RMSNorm::forward(const Tensor& x, Tensor& y) {
    tensor_ops::rms_norm(x, weight_, RMS_NORM_EPS, y);
}

RotaryEmbedding::RotaryEmbedding() : max_seq_len_(MAX_POSITION_EMBEDDINGS) {
    // Allocate on GPU
    cos_cached_ = Tensor({max_seq_len_, HEAD_DIM});
    sin_cached_ = Tensor({max_seq_len_, HEAD_DIM});
    // Launch kernel to compute
    tensor_ops::compute_rope_embeddings(HEAD_DIM, max_seq_len_, ROPE_THETA, 
                                       cos_cached_, sin_cached_);
    CHECK_CUDA(cudaDeviceSynchronize()); // Ensure init is done
}

void RotaryEmbedding::forward(size_t seq_len, Tensor& cos, Tensor& sin) {
    // Copy cached to output or return view? 
    // Original code: copy loop.
    // Optimization: Just return a view or slice if possible.
    // But signature is Tensor& cos, Tensor& sin.
    // Let's copy using device-to-device memcpy
    
    // Note: cos and sin are (seq_len, head_dim)
    // Cached is (max_seq_len, head_dim)
    // We need to slice [0:seq_len]
    
    // Since Tensor doesn't have slice operation implemented on GPU yet (it has slice() returning copy?),
    // Let's use cudaMemcpy 2D or just linear copy since rows are contiguous.
    size_t copy_size = seq_len * HEAD_DIM * sizeof(float);
    CHECK_CUDA(cudaMemcpy(cos.data(), cos_cached_.data(), copy_size, cudaMemcpyDeviceToDevice));
    CHECK_CUDA(cudaMemcpy(sin.data(), sin_cached_.data(), copy_size, cudaMemcpyDeviceToDevice));
}