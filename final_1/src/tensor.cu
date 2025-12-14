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

// Very small, simple caching allocator to eliminate cudaMalloc/cudaFree overhead
// during iterative inference. Blocks are cached per CUDA device and size bucket.
// Opt-out by setting SHPC_TENSOR_POOL=0.
class TensorMemoryPool {
public:
    static TensorMemoryPool& instance() {
        static TensorMemoryPool pool;
        return pool;
    }

    void* acquire(int device, size_t bytes) {
        if (!enabled_) return nullptr;
        bytes = bucket_bytes(bytes);

        std::lock_guard<std::mutex> lock(mu_);
        auto& vec = free_[key(device, bytes)];
        if (!vec.empty()) {
            void* ptr = vec.back();
            vec.pop_back();
            return ptr;
        }
        return nullptr;
    }

    void release(int device, size_t bytes, void* ptr) {
        if (!enabled_ || ptr == nullptr) return;
        bytes = bucket_bytes(bytes);
        std::lock_guard<std::mutex> lock(mu_);
        free_[key(device, bytes)].push_back(ptr);
    }

    bool enabled() const { return enabled_; }

private:
    TensorMemoryPool() {
        const char* env = std::getenv("SHPC_TENSOR_POOL");
        enabled_ = !(env && std::strcmp(env, "0") == 0);
    }

    static size_t bucket_bytes(size_t bytes) {
        // 256-byte alignment buckets (enough to collapse tiny variations)
        constexpr size_t kAlign = 256;
        return ((bytes + kAlign - 1) / kAlign) * kAlign;
    }

    static uint64_t key(int device, size_t bytes) {
        // pack device (upper 16 bits) + size bucket (lower 48 bits)
        return (uint64_t)((uint64_t)(device & 0xFFFF) << 48) | (uint64_t)(bytes & 0xFFFFFFFFFFFFULL);
    }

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

Tensor::Tensor(const std::vector<size_t>& shape) 
    : shape_(shape), owns_data_(true), device_(-1) {
    size_ = compute_size();
    allocate();
}

Tensor::Tensor(const std::vector<size_t>& shape, float* data, bool copy)
    : shape_(shape), owns_data_(copy), device_(-1) {
    size_ = compute_size();
    if (copy) {
        allocate();
        // [GPU 수정] CPU 포인터(data)에서 GPU 메모리(data_)로 복사
        CHECK_CUDA(cudaMemcpy(data_, data, size_ * sizeof(float), cudaMemcpyHostToDevice));
    } else {
        // copy가 false인 경우, 외부에서 주입된 포인터가 이미 GPU 포인터라고 가정합니다.
        data_ = data;
        // Device id is only required for owned allocations.
        device_ = -1;
    }
}

Tensor::~Tensor() {
    deallocate();
}

// Copy constructor
Tensor::Tensor(const Tensor& other)
    : shape_(other.shape_), size_(other.size_), owns_data_(true), device_(-1) {
    if (other.size_ > 0) {
        allocate();
        // [GPU 수정] Device to Device 복사
        CHECK_CUDA(cudaMemcpy(data_, other.data_, size_ * sizeof(float), cudaMemcpyDeviceToDevice));
    }
}

// Copy assignment
Tensor& Tensor::operator=(const Tensor& other) {
    if (this != &other) {
        deallocate();
        shape_ = other.shape_;
        size_ = other.size_;
        owns_data_ = true;
        device_ = -1;
        if (other.size_ > 0) {
            allocate();
            // [GPU 수정] Device to Device 복사
            CHECK_CUDA(cudaMemcpy(data_, other.data_, size_ * sizeof(float), cudaMemcpyDeviceToDevice));
        }
    }
    return *this;
}

// Move constructor
Tensor::Tensor(Tensor&& other) noexcept
    : shape_(std::move(other.shape_)), size_(other.size_),
            data_(other.data_), owns_data_(other.owns_data_), device_(other.device_) {
    other.data_ = nullptr;
    other.size_ = 0;
    other.owns_data_ = false;
        other.device_ = -1;
}

// Move assignment
Tensor& Tensor::operator=(Tensor&& other) noexcept {
    if (this != &other) {
        deallocate();
        shape_ = std::move(other.shape_);
        size_ = other.size_;
        data_ = other.data_;
        owns_data_ = other.owns_data_;
        device_ = other.device_;
        
        other.data_ = nullptr;
        other.size_ = 0;
        other.owns_data_ = false;
        other.device_ = -1;
    }
    return *this;
}

void Tensor::allocate() {
    if (size_ > 0) {
        CHECK_CUDA(cudaGetDevice(&device_));

        size_t bytes = size_ * sizeof(float);
        void* pooled = TensorMemoryPool::instance().acquire(device_, bytes);
        if (pooled != nullptr) {
            data_ = static_cast<float*>(pooled);
            return;
        }

        // [GPU 수정] cudaMalloc 사용
        ensure_device(device_);
        CHECK_CUDA(cudaMalloc(&data_, bytes));
    }
}

void Tensor::deallocate() {
    if (owns_data_ && data_ != nullptr) {
        size_t bytes = size_ * sizeof(float);

        if (TensorMemoryPool::instance().enabled() && device_ >= 0) {
            // Return to pool (do not cudaFree).
            TensorMemoryPool::instance().release(device_, bytes, data_);
        } else {
            // [GPU 수정] cudaFree 사용
            CHECK_CUDA(cudaFree(data_));
        }
        data_ = nullptr;
        device_ = -1;
    }
}

size_t Tensor::compute_size() const {
    if (shape_.empty()) return 0;
    return std::accumulate(shape_.begin(), shape_.end(), 1ULL, std::multiplies<size_t>());
}

size_t Tensor::size(int dim) const {
    if (dim < 0) dim += shape_.size();
    if (dim < 0 || static_cast<size_t>(dim) >= shape_.size()) {
        throw std::out_of_range("Dimension out of range");
    }
    return shape_[dim];
}

size_t Tensor::compute_stride(int dim) const {
    size_t stride = 1;
    for (size_t i = dim + 1; i < shape_.size(); i++) {
        stride *= shape_[i];
    }
    return stride;
}

// Element access
// [주의] GPU 메모리로 변경되었으므로, CPU 코드에서 아래 at() 함수들을 통해
// 데이터를 읽거나 쓰려고 하면 Segmentation Fault가 발생합니다.
// 이 함수들은 커널 런칭 시 포인터 연산용으로만 사용되거나, Device 코드 내에서만 유효합니다.
float& Tensor::at(size_t i) {
    return data_[i];
}

float& Tensor::at(size_t i, size_t j) {
    return data_[i * shape_[1] + j];
}

float& Tensor::at(size_t i, size_t j, size_t k) {
    return data_[(i * shape_[1] + j) * shape_[2] + k];
}

float& Tensor::at(size_t i, size_t j, size_t k, size_t l) {
    return data_[((i * shape_[1] + j) * shape_[2] + k) * shape_[3] + l];
}

const float& Tensor::at(size_t i) const {
    return data_[i];
}

const float& Tensor::at(size_t i, size_t j) const {
    return data_[i * shape_[1] + j];
}

const float& Tensor::at(size_t i, size_t j, size_t k) const {
    return data_[(i * shape_[1] + j) * shape_[2] + k];
}

const float& Tensor::at(size_t i, size_t j, size_t k, size_t l) const {
    return data_[((i * shape_[1] + j) * shape_[2] + k) * shape_[3] + l];
}

// Reshape
void Tensor::reshape(const std::vector<size_t>& new_shape) {
    size_t new_size = std::accumulate(new_shape.begin(), new_shape.end(), 1ULL, std::multiplies<size_t>());
    if (new_size != size_) {
        throw std::invalid_argument("New shape must have same number of elements");
    }
    shape_ = new_shape;
}

Tensor Tensor::view(const std::vector<size_t>& new_shape) const {
    // Verify new shape has same number of elements
    size_t new_size = std::accumulate(new_shape.begin(), new_shape.end(), 1ULL, std::multiplies<size_t>());
    if (new_size != size_) {
        throw std::invalid_argument("New shape must have same number of elements");
    }
    
    // Create a view that shares data with this tensor (no copy)
    Tensor result(new_shape, data_, false);  // false means don't copy data
    return result;
}

// IO operations
Tensor Tensor::load_from_file(const std::string& filename, ModelLoader* loader) {
    // If a specific loader is provided, use it
    if (loader) {
        return loader->load_tensor(filename);
    }
    
    // Otherwise, if global model loader is available, use it
    if (g_model_loader) {
        return g_model_loader->load_tensor(filename);
    }
    
    // Fallback to individual file loading (if model.bin not used)
    std::ifstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open file: " + filename);
    }
    
    // Read number of dimensions
    uint32_t ndim;
    file.read(reinterpret_cast<char*>(&ndim), sizeof(uint32_t));
    
    // Read shape
    std::vector<size_t> shape(ndim);
    for (uint32_t i = 0; i < ndim; i++) {
        uint32_t dim;
        file.read(reinterpret_cast<char*>(&dim), sizeof(uint32_t));
        shape[i] = dim;
    }
    
    // Create tensor (Allocates on GPU)
    Tensor tensor(shape);
    
    // [GPU 수정] Host 임시 버퍼에 읽은 후 GPU로 복사
    std::vector<float> temp_host_data(tensor.size());
    file.read(reinterpret_cast<char*>(temp_host_data.data()), tensor.size() * sizeof(float));
    
    CHECK_CUDA(cudaMemcpy(tensor.data(), temp_host_data.data(), tensor.size() * sizeof(float), cudaMemcpyHostToDevice));
    
    file.close();
    return tensor;
}

void Tensor::save_to_file(const std::string& filename) const {
    std::ofstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open file: " + filename);
    }
    
    // Write number of dimensions
    uint32_t ndim = shape_.size();
    file.write(reinterpret_cast<const char*>(&ndim), sizeof(uint32_t));
    
    // Write shape
    for (size_t dim : shape_) {
        uint32_t dim32 = dim;
        file.write(reinterpret_cast<const char*>(&dim32), sizeof(uint32_t));
    }
    
    // [GPU 수정] GPU 데이터를 Host 임시 버퍼로 복사 후 쓰기
    std::vector<float> temp_host_data(size_);
    CHECK_CUDA(cudaMemcpy(temp_host_data.data(), data_, size_ * sizeof(float), cudaMemcpyDeviceToHost));
    
    file.write(reinterpret_cast<const char*>(temp_host_data.data()), size_ * sizeof(float));
    
    file.close();
}

// Tensor operations
Tensor Tensor::copy() const {
    // Constructor handles Deep Copy via cudaMemcpy (DeviceToDevice)
    return Tensor(shape_, data_, true);
}

void Tensor::fill(float value) {
    // [GPU 수정] Host에서 채워서 복사 (간단한 구현, 커널 없이 처리)
    if (data_ != nullptr && size_ > 0) {
        std::vector<float> temp(size_, value);
        CHECK_CUDA(cudaMemcpy(data_, temp.data(), size_ * sizeof(float), cudaMemcpyHostToDevice));
    }
}

void Tensor::zero() {
    if (data_ != nullptr && size_ > 0) {
        // [GPU 수정] cudaMemset 사용
        CHECK_CUDA(cudaMemset(data_, 0, size_ * sizeof(float)));
    }
}

void Tensor::ones() {
    fill(1.0f);
}