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
// [구조 개혁 Phase 1] Stateless 구조로 변경: 내부 텐서 저장소 제거
class MLP {
public:
    MLP(const std::string& w1_file, const std::string& w2_file, const std::string& w3_file);
    
        size_t local_intermediate_size() const { return w1_.size(0); }

    // 1. Dense Layer용 Wrapper (기존 호환성 유지)
    // 내부적으로 임시 Workspace를 Pool에서 빌려 쓰거나 할당함
    void forward(const Tensor& x, Tensor& y, cudaStream_t stream);

    // 2. [핵심] MoE용 High-Performance Forward (Zero-Allocation)
    // 외부에서 미리 할당된 포인터(workspace_ptr)를 받아 락 없이 실행
    void forward(const Tensor& x, float* output_ptr, float* workspace_ptr, 
                 size_t num_tokens, size_t hidden_size, cudaStream_t stream);
    
private:
    Tensor w1_;  // up projection
    Tensor w3_;  // gate projection
    Tensor w2_;  // down projection

    // [삭제됨] 병목의 원인이던 gate_storage_ 등 상태 변수 완전 제거
    
    // [TP 추가] Tensor Parallelism 상태
    int mpi_rank_;
    int mpi_world_size_;
};

// Sparse MoE Block
// [구조 개혁 Phase 2] Global Workspace 및 Parallel Dispatch 지원
class SparseMoeBlock {
public:
    SparseMoeBlock(int layer_idx);
    ~SparseMoeBlock();
    void forward(const Tensor& x, Tensor& y, Tensor& router_logits, cudaStream_t stream = 0);
    
private:
    Tensor gate_;  // router
    std::vector<MLP> experts_;
    Tensor expert_bias_;  // optional

    // [추가됨] 모든 Expert가 공유할 거대 워크스페이스 (Pre-allocated)
    // cudaMalloc 오버헤드와 Mutex 경합을 원천 차단
    float* d_global_workspace_ = nullptr;
    size_t global_workspace_size_ = 0;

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

    // Expert-parallel GPU execution resources
    // TP 모드에서도 활성화하여 병렬성을 극대화함
    std::vector<cudaStream_t> expert_streams_;
    std::vector<cudaEvent_t> expert_done_events_;
    cudaEvent_t gather_done_event_ = nullptr;
    int num_expert_streams_ = 0;
    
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
    
    // [TP 추가]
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