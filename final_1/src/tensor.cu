#include "tensor.h"
#include <cstring>
#include <stdexcept>
#include <fstream>
#include <iostream>
#include <algorithm>
#include <numeric>
#include <vector>
#include <cuda_runtime.h> // CUDA Runtime Header 추가
#include <unordered_map>
#include <mutex>
#include "model_loader.h"

// Global model loader is declared in model.h
extern std::unique_ptr<ModelLoader> g_model_loader;

// Tensor class implementation - structure and data management only
// All tensor operations are implemented in layer.cu

namespace {

// Simple caching allocator for GPU memory
class TensorMemoryPool {
public:
    static TensorMemoryPool& instance() { static TensorMemoryPool pool; return pool; }

    void* acquire(int device, size_t bytes) {
        if (!enabled_) return nullptr;
        bytes = align(bytes);
        std::lock_guard<std::mutex> lock(mu_);
        auto& vec = free_[key(device, bytes)];
        if (vec.empty()) return nullptr;
        void* ptr = vec.back();
        vec.pop_back();
        return ptr;
    }

    void release(int device, size_t bytes, void* ptr) {
        if (!enabled_ || !ptr) return;
        std::lock_guard<std::mutex> lock(mu_);
        free_[key(device, align(bytes))].push_back(ptr);
    }

    bool enabled() const { return enabled_; }

private:
    TensorMemoryPool() { const char* env = std::getenv("SHPC_TENSOR_POOL"); enabled_ = !(env && !strcmp(env, "0")); }
    static size_t align(size_t bytes) { return ((bytes + 255) / 256) * 256; }
    static uint64_t key(int dev, size_t bytes) { return ((uint64_t)(dev & 0xFFFF) << 48) | (bytes & 0xFFFFFFFFFFFFULL); }

    bool enabled_ = true;
    std::mutex mu_;
    std::unordered_map<uint64_t, std::vector<void*>> free_;
};

static void ensure_device(int device) {
    int cur = -1;
    CHECK_CUDA(cudaGetDevice(&cur));
    if (cur != device) CHECK_CUDA(cudaSetDevice(device));
}

} // namespace

// Tensor constructors and destructors
Tensor::Tensor() : size_(0), data_(nullptr), owns_data_(false), device_(-1) {}

Tensor::Tensor(const std::vector<size_t>& shape) : shape_(shape), owns_data_(true), device_(-1) {
    size_ = compute_size();
    allocate();
}

Tensor::Tensor(const std::vector<size_t>& shape, float* data, bool copy) : shape_(shape), owns_data_(copy), device_(-1) {
    size_ = compute_size();
    if (copy) { allocate(); CHECK_CUDA(cudaMemcpy(data_, data, size_ * sizeof(float), cudaMemcpyHostToDevice)); }
    else { data_ = data; device_ = -1; }
}

Tensor::~Tensor() { deallocate(); }

Tensor::Tensor(const Tensor& other) : shape_(other.shape_), size_(other.size_), owns_data_(true), device_(-1) {
    if (other.size_ > 0) { allocate(); CHECK_CUDA(cudaMemcpy(data_, other.data_, size_ * sizeof(float), cudaMemcpyDeviceToDevice)); }
}

Tensor& Tensor::operator=(const Tensor& other) {
    if (this != &other) {
        deallocate();
        shape_ = other.shape_; size_ = other.size_; owns_data_ = true; device_ = -1;
        if (other.size_ > 0) { allocate(); CHECK_CUDA(cudaMemcpy(data_, other.data_, size_ * sizeof(float), cudaMemcpyDeviceToDevice)); }
    }
    return *this;
}

Tensor::Tensor(Tensor&& other) noexcept
    : shape_(std::move(other.shape_)), size_(other.size_), data_(other.data_), owns_data_(other.owns_data_), device_(other.device_) {
    other.data_ = nullptr; other.size_ = 0; other.owns_data_ = false; other.device_ = -1;
}

Tensor& Tensor::operator=(Tensor&& other) noexcept {
    if (this != &other) {
        deallocate();
        shape_ = std::move(other.shape_); size_ = other.size_; data_ = other.data_;
        owns_data_ = other.owns_data_; device_ = other.device_;
        other.data_ = nullptr; other.size_ = 0; other.owns_data_ = false; other.device_ = -1;
    }
    return *this;
}

void Tensor::allocate() {
    if (size_ == 0) return;
    CHECK_CUDA(cudaGetDevice(&device_));
    size_t bytes = size_ * sizeof(float);
    void* pooled = TensorMemoryPool::instance().acquire(device_, bytes);
    if (pooled) { data_ = static_cast<float*>(pooled); return; }
    ensure_device(device_);
    CHECK_CUDA(cudaMalloc(&data_, bytes));
}

void Tensor::deallocate() {
    if (!owns_data_ || !data_) return;
    size_t bytes = size_ * sizeof(float);
    if (TensorMemoryPool::instance().enabled() && device_ >= 0)
        TensorMemoryPool::instance().release(device_, bytes, data_);
    else
        CHECK_CUDA(cudaFree(data_));
    data_ = nullptr; device_ = -1;
}

size_t Tensor::compute_size() const {
    return shape_.empty() ? 0 : std::accumulate(shape_.begin(), shape_.end(), 1ULL, std::multiplies<size_t>());
}

size_t Tensor::size(int dim) const {
    if (dim < 0) dim += shape_.size();
    if (dim < 0 || (size_t)dim >= shape_.size()) throw std::out_of_range("Dimension out of range");
    return shape_[dim];
}

size_t Tensor::compute_stride(int dim) const {
    size_t stride = 1;
    for (size_t i = dim + 1; i < shape_.size(); i++) stride *= shape_[i];
    return stride;
}

// Element access (GPU pointer arithmetic - use only for kernel offsets or in device code)
float& Tensor::at(size_t i) { return data_[i]; }
float& Tensor::at(size_t i, size_t j) { return data_[i * shape_[1] + j]; }
float& Tensor::at(size_t i, size_t j, size_t k) { return data_[(i * shape_[1] + j) * shape_[2] + k]; }
float& Tensor::at(size_t i, size_t j, size_t k, size_t l) { return data_[((i * shape_[1] + j) * shape_[2] + k) * shape_[3] + l]; }
const float& Tensor::at(size_t i) const { return data_[i]; }
const float& Tensor::at(size_t i, size_t j) const { return data_[i * shape_[1] + j]; }
const float& Tensor::at(size_t i, size_t j, size_t k) const { return data_[(i * shape_[1] + j) * shape_[2] + k]; }
const float& Tensor::at(size_t i, size_t j, size_t k, size_t l) const { return data_[((i * shape_[1] + j) * shape_[2] + k) * shape_[3] + l]; }

// Reshape and View
void Tensor::reshape(const std::vector<size_t>& new_shape) {
    size_t new_size = std::accumulate(new_shape.begin(), new_shape.end(), 1ULL, std::multiplies<size_t>());
    if (new_size != size_) throw std::invalid_argument("New shape must have same number of elements");
    shape_ = new_shape;
}

Tensor Tensor::view(const std::vector<size_t>& new_shape) const {
    size_t new_size = std::accumulate(new_shape.begin(), new_shape.end(), 1ULL, std::multiplies<size_t>());
    if (new_size != size_) throw std::invalid_argument("New shape must have same number of elements");
    return Tensor(new_shape, data_, false);
}

// IO operations
Tensor Tensor::load_from_file(const std::string& filename, ModelLoader* loader) {
    if (loader) return loader->load_tensor(filename);
    if (g_model_loader) return g_model_loader->load_tensor(filename);
    
    std::ifstream file(filename, std::ios::binary);
    if (!file) throw std::runtime_error("Cannot open file: " + filename);
    
    uint32_t ndim;
    file.read(reinterpret_cast<char*>(&ndim), sizeof(uint32_t));
    std::vector<size_t> shape(ndim);
    for (uint32_t i = 0; i < ndim; i++) {
        uint32_t dim;
        file.read(reinterpret_cast<char*>(&dim), sizeof(uint32_t));
        shape[i] = dim;
    }
    
    Tensor tensor(shape);
    std::vector<float> tmp(tensor.size());
    file.read(reinterpret_cast<char*>(tmp.data()), tensor.size() * sizeof(float));
    CHECK_CUDA(cudaMemcpy(tensor.data(), tmp.data(), tensor.size() * sizeof(float), cudaMemcpyHostToDevice));
    return tensor;
}

void Tensor::save_to_file(const std::string& filename) const {
    std::ofstream file(filename, std::ios::binary);
    if (!file) throw std::runtime_error("Cannot open file: " + filename);
    
    uint32_t ndim = shape_.size();
    file.write(reinterpret_cast<const char*>(&ndim), sizeof(uint32_t));
    for (size_t dim : shape_) {
        uint32_t d32 = dim;
        file.write(reinterpret_cast<const char*>(&d32), sizeof(uint32_t));
    }
    
    std::vector<float> tmp(size_);
    CHECK_CUDA(cudaMemcpy(tmp.data(), data_, size_ * sizeof(float), cudaMemcpyDeviceToHost));
    file.write(reinterpret_cast<const char*>(tmp.data()), size_ * sizeof(float));
}

// Tensor operations
Tensor Tensor::copy() const { return Tensor(shape_, data_, true); }

void Tensor::fill(float value) {
    if (data_ && size_ > 0) {
        std::vector<float> tmp(size_, value);
        CHECK_CUDA(cudaMemcpy(data_, tmp.data(), size_ * sizeof(float), cudaMemcpyHostToDevice));
    }
}

void Tensor::zero() { if (data_ && size_ > 0) CHECK_CUDA(cudaMemset(data_, 0, size_ * sizeof(float))); }
void Tensor::ones() { fill(1.0f); }