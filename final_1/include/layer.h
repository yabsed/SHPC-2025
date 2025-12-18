#pragma once

#include "tensor.h"
#include "config.h"
#include <vector>
#include <memory>

// RMSNorm Layer
class RMSNorm {
public:
    RMSNorm(const std::string& weight_file);
    void forward(const Tensor& x, Tensor& y, cudaStream_t stream = 0);
    
    // Accessor for fused operations
    const Tensor& weight() const { return weight_; }
    
private:
    Tensor weight_;
};

// Rotary Position Embedding
class RotaryEmbedding {
public:
    RotaryEmbedding();
    void forward(size_t seq_len, Tensor& cos, Tensor& sin, cudaStream_t stream = 0);
    
private:
    Tensor cos_cached_;
    Tensor sin_cached_;
    size_t max_seq_len_;
};

// MLP Layer (Feed-Forward Network)
class MLP {
public:
    MLP(const std::string& w1_file, const std::string& w2_file, const std::string& w3_file);
    void forward(const Tensor& x, Tensor& y);
    void forward(const Tensor& x, Tensor& y, cudaStream_t stream, bool do_allreduce = true);
    
    // Fused RMSNorm + MLP forward (eliminates intermediate RMSNorm output)
    void forward_fused_rmsnorm(const Tensor& x, const Tensor& rms_weight, 
                               Tensor& y, cudaStream_t stream, bool do_allreduce = true);
    
private:
    Tensor w1_;  // gate projection
    Tensor w3_;  // up projection
    Tensor w2_;  // down projection

    // Workspace buffers (reduce per-forward cudaMalloc in MoE expert loop)
    Tensor gate_storage_;
    Tensor gate_silu_storage_;
    Tensor up_storage_;
    Tensor hidden_storage_;
    Tensor y_storage_;
    
    // [TP 추가] Tensor Parallelism 상태
    int mpi_rank_;
    int mpi_world_size_;
};

// Sparse MoE Block
class SparseMoeBlock {
public:
    SparseMoeBlock(int layer_idx);
    ~SparseMoeBlock();
    void forward(const Tensor& x, Tensor& y, Tensor& router_logits, cudaStream_t stream = 0);
    
private:
    Tensor gate_;  // router
    std::vector<MLP> experts_;
    Tensor expert_bias_;  // optional

    // GPU routing buffers (to avoid D2H logits + per-step cudaMalloc)
    int* d_topk_indices_ = nullptr;
    float* d_topk_weights_ = nullptr;
    size_t topk_capacity_tokens_ = 0;

    int* d_map_indices_ = nullptr;
    float* d_weights_ = nullptr;
    size_t map_capacity_ = 0;

    // GPU Sorting Buffers
    int* d_expert_counts_ = nullptr;
    int* d_expert_offsets_ = nullptr;
    int* d_expert_write_pos_ = nullptr;
    int* h_expert_counts_ = nullptr;
    int* h_expert_offsets_ = nullptr;

    // GPU scan workspace (CUB)
    void* d_scan_temp_ = nullptr;
    size_t scan_temp_bytes_ = 0;

    // Metadata copy stream (overlap small D2H with gather/expert compute)
    cudaStream_t meta_stream_ = nullptr;
    cudaEvent_t meta_ready_event_ = nullptr;
    
    // [TP 추가]
    int mpi_rank_;
    int mpi_world_size_;

    // Expert-parallel GPU execution resources (single-rank only)
    std::vector<cudaStream_t> expert_streams_;
    std::vector<cudaEvent_t> expert_done_events_;
    cudaEvent_t gather_done_event_ = nullptr;
    int num_expert_streams_ = 0;
    bool expert_parallel_initialized_ = false;
    
    void route_tokens(const Tensor& router_logits, cudaStream_t stream = 0);
};

// Multi-Head Attention
class Attention {
public:
    Attention(int layer_idx);
    void forward(const Tensor& x, const Tensor& cos, const Tensor& sin,
                 const Tensor* attention_mask, Tensor& output, cudaStream_t stream = 0);
    
private:
    Tensor q_proj_;
    Tensor k_proj_;
    Tensor v_proj_;
    Tensor o_proj_;
    std::unique_ptr<RMSNorm> q_layernorm_;
    std::unique_ptr<RMSNorm> k_layernorm_;
    int layer_idx_;
    
    // [TP 추가]
    int mpi_rank_;
    int mpi_world_size_;
};

// Short Convolution (Mamba-style)
class ShortConv {
public:
    ShortConv(int layer_idx);
    void forward(const Tensor& x, Tensor& y, cudaStream_t stream = 0);
    
private:
    Tensor conv_weight_;
    Tensor conv_bias_;
    Tensor in_proj_weight_;
    Tensor in_proj_bias_;
    Tensor out_proj_weight_;
    Tensor out_proj_bias_;
    int layer_idx_;
    
    // [TP 추가] ShortConv는 보통 TP를 안하거나 복제하지만, 구조상 추가해둠
    int mpi_rank_;
    int mpi_world_size_;
};

// Decoder Layer
class DecoderLayer {
public:
    DecoderLayer(int layer_idx, bool is_attention_layer);
    void forward(const Tensor& x, const Tensor& cos, const Tensor& sin,
                 const Tensor* attention_mask, Tensor& output, cudaStream_t stream = 0);
    
    bool is_attention_layer() const { return is_attention_layer_; }
    
private:
    int layer_idx_;
    bool is_attention_layer_;
    
    // Components
    std::unique_ptr<RMSNorm> input_layernorm_;
    std::unique_ptr<RMSNorm> post_attention_layernorm_;
    
    // Either attention or conv
    std::unique_ptr<Attention> self_attn_;
    std::unique_ptr<ShortConv> short_conv_;
    
    // Either MoE block (layers >= 2) or dense MLP (layers 0-1)
    std::unique_ptr<SparseMoeBlock> moe_block_;
    std::unique_ptr<MLP> dense_mlp_;
};