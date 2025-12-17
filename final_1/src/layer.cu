#include "layer.h"
#include <cmath>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cfloat>
#include <unordered_map>

// ============================================================================
// Macros & Helper Functions
// ============================================================================

#define CEIL_DIV(x, y) (((x) + (y) - 1) / (y))

#define CHECK_CUBLAS(call)                                                      \
    do {                                                                        \
        cublasStatus_t status_ = (call);                                        \
        if (status_ != CUBLAS_STATUS_SUCCESS) {                                 \
            fprintf(stderr, "cuBLAS error (%s:%d): %d\n", __FILE__, __LINE__, \
                    (int)status_);                                              \
            exit(EXIT_FAILURE);                                                 \
        }                                                                       \
    } while (0)

static inline cublasHandle_t get_cublas_handle_for_stream(cudaStream_t stream) {
    struct Pool {
        std::unordered_map<uintptr_t, cublasHandle_t> handles;
        ~Pool() {
            for (auto& kv : handles) cublasDestroy(kv.second);
        }
    };

    static thread_local Pool pool;
    const uintptr_t key = reinterpret_cast<uintptr_t>(stream);
    auto it = pool.handles.find(key);
    if (it != pool.handles.end()) return it->second;

    cublasHandle_t h;
    CHECK_CUBLAS(cublasCreate(&h));
    CHECK_CUBLAS(cublasSetStream(h, stream));
    pool.handles.emplace(key, h);
    return h;
}

// Vectorized Memory Access Helper
#define FETCH_FLOAT4(pointer) (reinterpret_cast<const float4*>(&(pointer))[0])
#define STORE_FLOAT4(pointer, value) (reinterpret_cast<float4*>(&(pointer))[0] = value)

// ============================================================================
// 1. Matrix Multiplication (cuBLAS-backed)
// ============================================================================

// ============================================================================
// 3. Vectorized Element-wise Kernels
// ============================================================================

#define VEC_KERNEL_BINARY(name, op) \
__global__ void name##_kernel_vec(const float* a, const float* b, float* c, size_t n) { \
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4; \
    if (idx + 3 < n) { \
        float4 va = FETCH_FLOAT4(a[idx]), vb = FETCH_FLOAT4(b[idx]); \
        STORE_FLOAT4(c[idx], make_float4(va.x op vb.x, va.y op vb.y, va.z op vb.z, va.w op vb.w)); \
    } else for (int i = idx; i < n && i < idx + 4; i++) c[i] = a[i] op b[i]; \
}

#define VEC_KERNEL_SCALAR(name, op) \
__global__ void name##_scalar_kernel_vec(const float* a, float b, float* c, size_t n) { \
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4; \
    if (idx + 3 < n) { \
        float4 va = FETCH_FLOAT4(a[idx]); \
        STORE_FLOAT4(c[idx], make_float4(va.x op b, va.y op b, va.z op b, va.w op b)); \
    } else for (int i = idx; i < n && i < idx + 4; i++) c[i] = a[i] op b; \
}

VEC_KERNEL_BINARY(add, +)
VEC_KERNEL_SCALAR(add, +)
VEC_KERNEL_BINARY(mul, *)
VEC_KERNEL_SCALAR(mul, *)

__global__ void silu_kernel_vec(const float* x, float* y, size_t n) {
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (idx + 3 < n) {
        float4 vx = FETCH_FLOAT4(x[idx]);
        STORE_FLOAT4(y[idx], make_float4(
            vx.x / (1.0f + expf(-vx.x)), vx.y / (1.0f + expf(-vx.y)),
            vx.z / (1.0f + expf(-vx.z)), vx.w / (1.0f + expf(-vx.w))));
    } else for (int i = idx; i < n && i < idx + 4; i++) y[i] = x[i] / (1.0f + expf(-x[i]));
}

__global__ void silu_mul_inplace_kernel_vec(float* gate, const float* up, size_t n) {
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (idx + 3 < n) {
        float4 vg = FETCH_FLOAT4(gate[idx]);
        float4 vu = FETCH_FLOAT4(up[idx]);
        float4 vo;
        vo.x = (vg.x / (1.0f + expf(-vg.x))) * vu.x;
        vo.y = (vg.y / (1.0f + expf(-vg.y))) * vu.y;
        vo.z = (vg.z / (1.0f + expf(-vg.z))) * vu.z;
        vo.w = (vg.w / (1.0f + expf(-vg.w))) * vu.w;
        STORE_FLOAT4(gate[idx], vo);
    } else {
        for (int i = idx; i < n && i < idx + 4; i++) {
            float g = gate[i];
            gate[i] = (g / (1.0f + expf(-g))) * up[i];
        }
    }
}

__global__ void silu_mul_kernel_vec(const float* gate, const float* up, float* out, size_t n) {
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (idx + 3 < n) {
        float4 vg = FETCH_FLOAT4(gate[idx]);
        float4 vu = FETCH_FLOAT4(up[idx]);
        float4 vo;
        vo.x = (vg.x / (1.0f + expf(-vg.x))) * vu.x;
        vo.y = (vg.y / (1.0f + expf(-vg.y))) * vu.y;
        vo.z = (vg.z / (1.0f + expf(-vg.z))) * vu.z;
        vo.w = (vg.w / (1.0f + expf(-vg.w))) * vu.w;
        STORE_FLOAT4(out[idx], vo);
    } else {
        for (int i = idx; i < n && i < idx + 4; i++) {
            float g = gate[i];
            out[i] = (g / (1.0f + expf(-g))) * up[i];
        }
    }
}

__global__ void sigmoid_kernel(const float* x, float* y, size_t n) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) y[idx] = 1.0f / (1.0f + expf(-x[idx]));
}

// 4. Optimized RMS Norm (Vectorized Load + ILP)
__global__ void rms_norm_kernel(const float* x, const float* weight, float eps, float* y, int hidden_size) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    extern __shared__ float sdata[];

    // ILP: Use local accumulator
    float sum_sq = 0.0f;
    
    int vec_loop = hidden_size / 4;
    int stride = blockDim.x;
    
    const float4* x_vec = reinterpret_cast<const float4*>(x + row * hidden_size);
    
    for (int i = tid; i < vec_loop; i += stride) {
        float4 v = x_vec[i];
        sum_sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    
    for (int i = vec_loop * 4 + tid; i < hidden_size; i += stride) {
        float val = x[row * hidden_size + i];
        sum_sq += val * val;
    }

    sdata[tid] = sum_sq;
    __syncthreads();

    // Reduction
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }

    float rms = rsqrtf(sdata[0] / hidden_size + eps);

    // Write back (Vectorized)
    const float4* w_vec = reinterpret_cast<const float4*>(weight);
    float4* y_vec = reinterpret_cast<float4*>(y + row * hidden_size);

    for (int i = tid; i < vec_loop; i += stride) {
        float4 vx = x_vec[i];
        float4 vw = w_vec[i];
        float4 vy;
        vy.x = vx.x * rms * vw.x;
        vy.y = vx.y * rms * vw.y;
        vy.z = vx.z * rms * vw.z;
        vy.w = vx.w * rms * vw.w;
        y_vec[i] = vy;
    }
    
    for (int i = vec_loop * 4 + tid; i < hidden_size; i += stride) {
        y[row * hidden_size + i] = (x[row * hidden_size + i] * rms) * weight[i];
    }
}

// 5. Standard Softmax (Kept Robust)
__global__ void softmax_kernel(const float* x, float* y, int hidden_size) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    extern __shared__ float sdata[];

    float local_max = -FLT_MAX;
    for (int i = tid; i < hidden_size; i += blockDim.x) {
        local_max = fmaxf(local_max, x[row * hidden_size + i]);
    }
    sdata[tid] = local_max;
    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] = fmaxf(sdata[tid], sdata[tid + s]);
        __syncthreads();
    }
    float max_val = sdata[0];
    __syncthreads();

    float local_sum = 0.0f;
    for (int i = tid; i < hidden_size; i += blockDim.x) {
        float val = expf(x[row * hidden_size + i] - max_val);
        y[row * hidden_size + i] = val; 
        local_sum += val;
    }
    sdata[tid] = local_sum;
    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    float sum_val = sdata[0];
    
    float inv_sum = 1.0f / sum_val;
    for (int i = tid; i < hidden_size; i += blockDim.x) {
        y[row * hidden_size + i] *= inv_sum;
    }
}

// 6. RoPE Kernels
__global__ void compute_rope_kernel(int head_dim, size_t max_seq_len, float theta, float* cos, float* sin) {
    int pos = blockIdx.x * blockDim.x + threadIdx.x;
    if (pos >= max_seq_len) return;

    for (int i = 0; i < head_dim / 2; i++) {
        float angle = pos / powf(theta, (float)(2 * i) / head_dim);
        float c = cosf(angle), s = sinf(angle);
        cos[pos * head_dim + i] = c; cos[pos * head_dim + i + head_dim/2] = c;
        sin[pos * head_dim + i] = s; sin[pos * head_dim + i + head_dim/2] = s;
    }
}

__global__ void apply_rope_kernel(float* q, float* k, const float* cos, const float* sin,
                                  int batch, int num_q_heads, int num_kv_heads, int seq_len, int head_dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int half_dim = head_dim / 2;
    size_t total_q = (size_t)batch * num_q_heads * seq_len * half_dim;
    size_t total_k = (size_t)batch * num_kv_heads * seq_len * half_dim;

    if (idx < total_q) {
        int d = idx % half_dim, s = (idx / half_dim) % seq_len;
        int h = (idx / half_dim / seq_len) % num_q_heads, b = idx / half_dim / seq_len / num_q_heads;
        int base = ((b * num_q_heads + h) * seq_len + s) * head_dim;
        float c = cos[s * head_dim + d], sv = sin[s * head_dim + d];
        float q1 = q[base + d], q2 = q[base + d + half_dim];
        q[base + d] = q1 * c - q2 * sv;
        q[base + d + half_dim] = q2 * c + q1 * sv;
    }
    if (idx < total_k) {
        int d = idx % half_dim, s = (idx / half_dim) % seq_len;
        int h = (idx / half_dim / seq_len) % num_kv_heads, b = idx / half_dim / seq_len / num_kv_heads;
        int base = ((b * num_kv_heads + h) * seq_len + s) * head_dim;
        float c = cos[s * head_dim + d], sv = sin[s * head_dim + d];
        float k1 = k[base + d], k2 = k[base + d + half_dim];
        k[base + d] = k1 * c - k2 * sv;
        k[base + d + half_dim] = k2 * c + k1 * sv;
    }
}

__global__ void repeat_kv_kernel(const float* x, float* y, 
                                 int batch, int num_kv_heads, int n_rep, int seq_len, int head_dim) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)batch * num_kv_heads * n_rep * seq_len * head_dim;
    if (idx >= total) return;
    
    int d = idx % head_dim;
    size_t rem = idx / head_dim;
    int s = rem % seq_len, r = (rem / seq_len) % n_rep;
    int h = (rem / seq_len / n_rep) % num_kv_heads, b = rem / seq_len / n_rep / num_kv_heads;
    y[idx] = x[((b * num_kv_heads + h) * seq_len + s) * head_dim + d];
}

__global__ void causal_conv1d_kernel(const float* x, const float* weight, const float* bias, float* y,
                                     int batch, int channels, int seq_len, int kernel_size) {
    int s = blockIdx.x * blockDim.x + threadIdx.x, c = blockIdx.y, b = blockIdx.z;
    if (s >= seq_len) return;
    
    float sum = bias ? bias[c] : 0.0f;
    for (int k = 0; k < kernel_size; k++) {
        int pos = s - (kernel_size - 1) + k;
        if (pos >= 0) sum += x[(b * channels + c) * seq_len + pos] * weight[c * kernel_size + k];
    }
    y[(b * channels + c) * seq_len + s] = sum;
}

// ============================================================================
// Tensor Operations Implementation (Host Launchers)
// ============================================================================

namespace tensor_ops {

// Row-major GEMM: C[M,N] = A[M,K] * B[K,N]
// Implemented via cuBLAS column-major GEMM by computing C^T = B^T * A^T.
void matmul(const Tensor& a, const Tensor& b, Tensor& c, cudaStream_t stream) {
    int M = (int)a.size(0), K = (int)a.size(1), N = (int)b.size(1);
    const float alpha = 1.0f, beta = 0.0f;
    cublasHandle_t h = get_cublas_handle_for_stream(stream);
    CHECK_CUBLAS(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N,
                             N, M, K,
                             &alpha,
                             b.data(), N,
                             a.data(), K,
                             &beta,
                             c.data(), N));
}

void matmul_transposed(const Tensor& a, const Tensor& b, Tensor& c, cudaStream_t stream) {
    // Row-major: C[M,N] = A[M,K] * B[N,K]^T
    // C^T = B * A^T. With row-major storage, treat B as col-major (K,N) then op(T) -> (N,K).
    int M = (int)a.size(0), K = (int)a.size(1), N = (int)b.size(0);
    const float alpha = 1.0f, beta = 0.0f;
    cublasHandle_t h = get_cublas_handle_for_stream(stream);
    CHECK_CUBLAS(cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N,
                             N, M, K,
                             &alpha,
                             b.data(), K,
                             a.data(), K,
                             &beta,
                             c.data(), N));
}

#define VEC_LAUNCH(kernel, n, ...) \
    kernel<<<CEIL_DIV(CEIL_DIV(n, 4), 256), 256, 0, stream>>>(__VA_ARGS__, n)

void add(const Tensor& a, const Tensor& b, Tensor& c, cudaStream_t stream) { VEC_LAUNCH(add_kernel_vec, a.size(), a.data(), b.data(), c.data()); }
void add_scalar(const Tensor& a, float b, Tensor& c, cudaStream_t stream) { VEC_LAUNCH(add_scalar_kernel_vec, a.size(), a.data(), b, c.data()); }
void mul(const Tensor& a, const Tensor& b, Tensor& c, cudaStream_t stream) { VEC_LAUNCH(mul_kernel_vec, a.size(), a.data(), b.data(), c.data()); }
void mul_scalar(const Tensor& a, float b, Tensor& c, cudaStream_t stream) { VEC_LAUNCH(mul_scalar_kernel_vec, a.size(), a.data(), b, c.data()); }
void silu(const Tensor& x, Tensor& y, cudaStream_t stream) { VEC_LAUNCH(silu_kernel_vec, x.size(), x.data(), y.data()); }

void silu_mul_inplace(Tensor& gate_inout, const Tensor& up, cudaStream_t stream) {
    // gate_inout and up must have same size.
    VEC_LAUNCH(silu_mul_inplace_kernel_vec, gate_inout.size(), gate_inout.data(), up.data());
}

void silu_mul(const Tensor& gate, const Tensor& up, Tensor& out, cudaStream_t stream) {
    // gate and up and out must have same size.
    VEC_LAUNCH(silu_mul_kernel_vec, gate.size(), gate.data(), up.data(), out.data());
}

void sigmoid(const Tensor& x, Tensor& y, cudaStream_t stream) {
    sigmoid_kernel<<<CEIL_DIV(x.size(), 256), 256, 0, stream>>>(x.data(), y.data(), x.size());
}

void softmax(const Tensor& x, Tensor& y, int dim, cudaStream_t stream) {
    size_t outer = 1;
    for (size_t i = 0; i < x.ndim() - 1; i++) outer *= x.size(i);
    size_t inner = x.size(-1);
    int threads = std::min(1024, (int)inner <= 256 ? 256 : (int)inner <= 512 ? 512 : 1024);
    softmax_kernel<<<outer, threads, threads * sizeof(float), stream>>>(x.data(), y.data(), inner);
}

void rms_norm(const Tensor& x, const Tensor& weight, float eps, Tensor& y, cudaStream_t stream) {
    size_t outer = 1;
    for (size_t i = 0; i < x.ndim() - 1; i++) outer *= x.size(i);
    size_t hidden = x.size(-1);
    int threads = std::min(1024, (int)hidden <= 256 ? 256 : (int)hidden <= 512 ? 512 : 1024);
    rms_norm_kernel<<<outer, threads, threads * sizeof(float), stream>>>(x.data(), weight.data(), eps, y.data(), hidden);
}

void compute_rope_embeddings(size_t head_dim, size_t max_seq_len, float theta,
                             Tensor& cos, Tensor& sin, cudaStream_t stream) {
    compute_rope_kernel<<<CEIL_DIV(max_seq_len, 256), 256, 0, stream>>>(head_dim, max_seq_len, theta, cos.data(), sin.data());
}

void apply_rotary_pos_emb(Tensor& q, Tensor& k, const Tensor& cos, const Tensor& sin, cudaStream_t stream) {
    size_t batch = q.size(0), num_q = q.size(1), num_kv = k.size(1), seq = q.size(2), dim = q.size(3);
    size_t max_total = std::max(batch * num_q * seq * dim/2, batch * num_kv * seq * dim/2);
    apply_rope_kernel<<<CEIL_DIV(max_total, 256), 256, 0, stream>>>(q.data(), k.data(), cos.data(), sin.data(),
                                                                     batch, num_q, num_kv, seq, dim);
}

void repeat_kv(const Tensor& x, size_t n_rep, Tensor& y, cudaStream_t stream) {
    if (n_rep == 1) {
        CHECK_CUDA(cudaMemcpyAsync(y.data(), x.data(), x.size() * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        return;
    }
    repeat_kv_kernel<<<CEIL_DIV(y.size(), 256), 256, 0, stream>>>(x.data(), y.data(),
        x.size(0), x.size(1), n_rep, x.size(2), x.size(3));
}

void causal_conv1d(const Tensor& x, const Tensor& weight, const Tensor* bias, Tensor& y, cudaStream_t stream) {
    size_t batch = x.size(0), ch = x.size(1), seq = x.size(2), ks = weight.size(2);
    dim3 grid(CEIL_DIV(seq, 256), ch, batch);
    causal_conv1d_kernel<<<grid, 256, 0, stream>>>(x.data(), weight.data(), bias ? bias->data() : nullptr,
                                                    y.data(), batch, ch, seq, ks);
}

} // namespace tensor_ops

// ============================================================================
// Layer Classes Implementation
// ============================================================================

RMSNorm::RMSNorm(const std::string& weight_file) {
    weight_ = Tensor::load_from_file(weight_file);
}

void RMSNorm::forward(const Tensor& x, Tensor& y, cudaStream_t stream) {
    tensor_ops::rms_norm(x, weight_, RMS_NORM_EPS, y, stream);
}

RotaryEmbedding::RotaryEmbedding() : max_seq_len_(MAX_POSITION_EMBEDDINGS) {
    cos_cached_ = Tensor({max_seq_len_, HEAD_DIM});
    sin_cached_ = Tensor({max_seq_len_, HEAD_DIM});
    tensor_ops::compute_rope_embeddings(HEAD_DIM, max_seq_len_, ROPE_THETA, cos_cached_, sin_cached_);
    CHECK_CUDA(cudaDeviceSynchronize());
}

void RotaryEmbedding::forward(size_t seq_len, Tensor& cos, Tensor& sin, cudaStream_t stream) {
    size_t copy_size = seq_len * HEAD_DIM * sizeof(float);
    CHECK_CUDA(cudaMemcpyAsync(cos.data(), cos_cached_.data(), copy_size, cudaMemcpyDeviceToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(sin.data(), sin_cached_.data(), copy_size, cudaMemcpyDeviceToDevice, stream));
}