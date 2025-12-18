#pragma once

#include <cstddef>
#include <vector>
#include <string>
#include <memory>
#include <cstdio>   // fprintf를 위해 추가
#include <cstdlib>  // exit, EXIT_FAILURE를 위해 추가
#include <cuda_runtime.h> // CUDA API를 위해 추가

/* Macro for checking CUDA errors */
#define CHECK_CUDA(call)                                                 \
  do {                                                                   \
    cudaError_t status_ = call;                                          \
    if (status_ != cudaSuccess) {                                        \
      fprintf(stderr, "CUDA error (%s:%d): %s:%s\n", __FILE__, __LINE__, \
              cudaGetErrorName(status_), cudaGetErrorString(status_));   \
      exit(EXIT_FAILURE);                                                \
    }                                                                    \
  } while (0)


// Forward declaration
class ModelLoader;

class Tensor {
public:
    // Constructors
    Tensor();
    Tensor(const std::vector<size_t>& shape);
    // data pointer here implies Device Pointer if copy=false
    Tensor(const std::vector<size_t>& shape, float* data, bool copy = true);
    ~Tensor();
    
    // Copy constructor and assignment
    Tensor(const Tensor& other);
    Tensor& operator=(const Tensor& other);
    
    // Move constructor and assignment
    Tensor(Tensor&& other) noexcept;
    Tensor& operator=(Tensor&& other) noexcept;

    // Shape operations
    size_t ndim() const { return shape_.size(); }
    const std::vector<size_t>& shape() const { return shape_; }
    size_t size() const { return size_; }
    size_t size(int dim) const;
    
    // Data access (Returns Device Pointer)
    float* data() { return data_; }
    const float* data() const { return data_; }
    
    // [WARNING] These operators return references to GPU memory.
    // Dereferencing them on Host (CPU) will cause a Segmentation Fault.
    // They are kept for compatibility with device-side kernels or legacy code structure.
    float& operator[](size_t idx) { return data_[idx]; }
    const float& operator[](size_t idx) const { return data_[idx]; }
    
    // Element access (Unsafe on Host, use only in Device Kernels)
    float& at(size_t i);
    float& at(size_t i, size_t j);
    float& at(size_t i, size_t j, size_t k);
    float& at(size_t i, size_t j, size_t k, size_t l);
    
    const float& at(size_t i) const;
    const float& at(size_t i, size_t j) const;
    const float& at(size_t i, size_t j, size_t k) const;
    const float& at(size_t i, size_t j, size_t k, size_t l) const;
    
    // Reshape
    void reshape(const std::vector<size_t>& new_shape);
    Tensor view(const std::vector<size_t>& new_shape) const;
    
    // IO operations
    static Tensor load_from_file(const std::string& filename, ModelLoader* loader = nullptr);
    void save_to_file(const std::string& filename) const;
    
    // Helper to move data back to CPU (Added for debugging/validation)
    std::vector<float> to_vector() const;

    // Tensor operations
    Tensor transpose(int dim0, int dim1) const;
    Tensor slice(int dim, size_t start, size_t end) const;
    Tensor copy() const;
    
    // Fill operations
    void fill(float value);
    void zero();
    void ones();

private:
    std::vector<size_t> shape_;
    size_t size_;
    float* data_;     // Points to Device Memory (GPU)
    bool owns_data_;
  int device_;      // CUDA device id associated with data_ (valid when data_ != nullptr)
    
    void allocate();   // Uses cudaMalloc
    void deallocate(); // Uses cudaFree
    size_t compute_size() const;
    size_t compute_stride(int dim) const;
};

// Tensor operations
namespace tensor_ops {
    // Matrix operations
    void matmul(const Tensor& a, const Tensor& b, Tensor& c, cudaStream_t stream = 0);
    void matmul_transposed(const Tensor& a, const Tensor& b, Tensor& c, cudaStream_t stream = 0); // c = a @ b^T
    
    // Fused operations (reduced memory bandwidth)
    void rms_norm_matmul_transposed(const Tensor& a, const Tensor& b, 
                                     const Tensor& rms_weight, float eps,
                                     Tensor& c, float* inv_rms_buffer, cudaStream_t stream = 0); // c = RMSNorm(a) @ b^T
    void compute_inv_rms(const Tensor& a, float eps, float* inv_rms_buffer, cudaStream_t stream = 0);
    void matmul_transposed_with_rms(const Tensor& a, const Tensor& b,
                                     const float* inv_rms_buffer, const Tensor& rms_weight,
                                     Tensor& c, cudaStream_t stream = 0); // c = (a * inv_rms * weight) @ b^T
    
    // Element-wise operations
    void add(const Tensor& a, const Tensor& b, Tensor& c, cudaStream_t stream = 0);
    void add_scalar(const Tensor& a, float b, Tensor& c, cudaStream_t stream = 0);
    void mul(const Tensor& a, const Tensor& b, Tensor& c, cudaStream_t stream = 0);
    void mul_scalar(const Tensor& a, float b, Tensor& c, cudaStream_t stream = 0);
    
    // Activation functions
    void silu(const Tensor& x, Tensor& y, cudaStream_t stream = 0); // SiLU(x) = x * sigmoid(x)
    void sigmoid(const Tensor& x, Tensor& y, cudaStream_t stream = 0);
    void softmax(const Tensor& x, Tensor& y, int dim, cudaStream_t stream = 0);
    
    // Fused operations (reduced memory bandwidth)
    void silu_mul(const Tensor& gate, const Tensor& up, Tensor& out, cudaStream_t stream = 0); // out = silu(gate) * up
    
    // Normalization
    void rms_norm(const Tensor& x, const Tensor& weight, float eps, Tensor& y, cudaStream_t stream = 0);
    
    // RoPE (Rotary Position Embedding)
    void apply_rotary_pos_emb(Tensor& q, Tensor& k, const Tensor& cos, const Tensor& sin, cudaStream_t stream = 0);
    void compute_rope_embeddings(size_t head_dim, size_t max_seq_len, float theta, 
                                 Tensor& cos, Tensor& sin, cudaStream_t stream = 0);
    
    // Repeat KV for GQA (Grouped Query Attention)
    void repeat_kv(const Tensor& x, size_t n_rep, Tensor& y, cudaStream_t stream = 0);
    
    // Convolution
    void causal_conv1d(const Tensor& x, const Tensor& weight, const Tensor* bias,
                       Tensor& y, cudaStream_t stream = 0);
}