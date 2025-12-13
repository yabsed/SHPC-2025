#include "model.h"
#include "model_loader.h"
#include <iostream>
#include <fstream>
#include <sstream>
#include <algorithm>
#include <random>
#include <cstring>
#include <mpi.h>
#include <cuda_runtime.h>

// Global model loader (definition)
std::unique_ptr<ModelLoader> g_model_loader;

// ============================================================================
// Helper Functions for Tensor Parallelism
// ============================================================================

enum class SliceType {
    NONE,
    ROW,    // Split along dimension 0 (e.g., Output features for Linear)
    COLUMN  // Split along dimension 1 (e.g., Input features for Linear)
};

// Helper to load and slice tensor based on rank
Tensor load_and_slice_tensor(const std::string& name, SliceType slice_type, int rank, int world_size) {
    // Load full tensor (allocates on GPU)
    Tensor full_tensor = Tensor::load_from_file(name);
    
    if (slice_type == SliceType::NONE || world_size == 1) {
        return full_tensor;
    }
    
    std::vector<size_t> shape = full_tensor.shape();
    size_t dim_to_split = (slice_type == SliceType::ROW) ? 0 : 1;
    
    if (shape[dim_to_split] % world_size != 0) {
        std::cerr << "Error: Dimension " << dim_to_split << " size " << shape[dim_to_split] 
                  << " not divisible by world size " << world_size << " for tensor " << name << std::endl;
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    
    size_t split_size = shape[dim_to_split] / world_size;
    std::vector<size_t> new_shape = shape;
    new_shape[dim_to_split] = split_size;
    
    Tensor sliced_tensor(new_shape);
    
    if (dim_to_split == 0) {
        // Row slicing (contiguous chunks)
        size_t row_size = shape[1]; 
        size_t offset = rank * split_size * row_size;
        size_t count = split_size * row_size;
        
        CHECK_CUDA(cudaMemcpy(sliced_tensor.data(), 
                              full_tensor.data() + offset, 
                              count * sizeof(float), 
                              cudaMemcpyDeviceToDevice));
    } else {
        // Column slicing (strided)
        // Need to use cudaMemcpy2D
        // Width in bytes is the split size
        size_t height = shape[0];
        size_t width_bytes = split_size * sizeof(float);
        size_t src_pitch = shape[1] * sizeof(float);
        size_t dst_pitch = split_size * sizeof(float);
        size_t src_offset_bytes = rank * split_size * sizeof(float);
        
        CHECK_CUDA(cudaMemcpy2D(sliced_tensor.data(), dst_pitch,
                                (char*)full_tensor.data() + src_offset_bytes, src_pitch,
                                width_bytes, height,
                                cudaMemcpyDeviceToDevice));
    }
    
    return sliced_tensor;
}

// Helper for AllReduce (Sum)
void tensor_allreduce_sum(Tensor& t, int rank, int world_size) {
    if (world_size == 1) return;
    
    size_t count = t.size();
    
    // GPU -> Host
    std::vector<float> host_buffer(count);
    CHECK_CUDA(cudaMemcpy(host_buffer.data(), t.data(), count * sizeof(float), cudaMemcpyDeviceToHost));
    
    // MPI AllReduce (In-place)
    MPI_Allreduce(MPI_IN_PLACE, host_buffer.data(), count, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
    
    // Host -> GPU
    CHECK_CUDA(cudaMemcpy(t.data(), host_buffer.data(), count * sizeof(float), cudaMemcpyHostToDevice));
}


// ============================================================================
// Large Block Implementations
// ============================================================================

// MLP Implementation
MLP::MLP(const std::string& w1_file, const std::string& w2_file, const std::string& w3_file) {
    MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank_);
    MPI_Comm_size(MPI_COMM_WORLD, &mpi_world_size_);
    
    // W1 (Up): Output dim split (Column Parallel)
    w1_ = load_and_slice_tensor(w1_file, SliceType::ROW, mpi_rank_, mpi_world_size_);
    
    // W3 (Gate): Output dim split (Column Parallel)
    w3_ = load_and_slice_tensor(w3_file, SliceType::ROW, mpi_rank_, mpi_world_size_);
    
    // W2 (Down): Input dim split (Row Parallel)
    w2_ = load_and_slice_tensor(w2_file, SliceType::COLUMN, mpi_rank_, mpi_world_size_);
}

void MLP::forward(const Tensor& x, Tensor& y) {
    size_t batch = x.size(0);
    size_t seq_len = x.size(1);
    size_t hidden_size = x.size(2);
    size_t intermediate_size_local = w1_.size(0); 
    
    Tensor x_flat = x.view({batch * seq_len, hidden_size});
    
    // 1. Column Parallel Part (W1, W3)
    Tensor gate({batch * seq_len, intermediate_size_local});
    tensor_ops::matmul_transposed(x_flat, w1_, gate);
    
    Tensor gate_silu({batch * seq_len, intermediate_size_local});
    tensor_ops::silu(gate, gate_silu);
    
    Tensor up({batch * seq_len, intermediate_size_local});
    tensor_ops::matmul_transposed(x_flat, w3_, up);
    
    Tensor hidden({batch * seq_len, intermediate_size_local});
    tensor_ops::mul(gate_silu, up, hidden);
    
    // 2. Row Parallel Part (W2)
    Tensor y_flat({batch * seq_len, hidden_size});
    tensor_ops::matmul_transposed(hidden, w2_, y_flat);
    
    // 3. All Reduce to sum partial results
    tensor_allreduce_sum(y_flat, mpi_rank_, mpi_world_size_);
    
    // Reshape and assign
    y_flat.reshape({batch, seq_len, hidden_size});
    
    if (y.size() == 0) {
        y = Tensor({batch, seq_len, hidden_size});
    }
    CHECK_CUDA(cudaMemcpy(y.data(), y_flat.data(), y.size() * sizeof(float), cudaMemcpyDeviceToDevice));
}

// SparseMoeBlock Implementation
SparseMoeBlock::SparseMoeBlock(int layer_idx) {
    MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank_);
    MPI_Comm_size(MPI_COMM_WORLD, &mpi_world_size_);

    // Load gate (Router) - Replicated
    std::stringstream ss;
    ss << "layers." << layer_idx << ".feed_forward.gate.weight";
    gate_ = Tensor::load_from_file(ss.str());
    
    // Load experts
    experts_.reserve(NUM_EXPERTS);
    for (size_t i = 0; i < NUM_EXPERTS; i++) {
        std::stringstream ss_w1, ss_w2, ss_w3;
        ss_w1 << "layers." << layer_idx << ".feed_forward.experts." << i << ".w1.weight";
        ss_w2 << "layers." << layer_idx << ".feed_forward.experts." << i << ".w2.weight";
        ss_w3 << "layers." << layer_idx << ".feed_forward.experts." << i << ".w3.weight";
        
        experts_.emplace_back(ss_w1.str(), ss_w2.str(), ss_w3.str());
    }
    
    // Load expert bias if used
    if (USE_EXPERT_BIAS) {
        std::stringstream ss_bias;
        ss_bias << "layers." << layer_idx << ".feed_forward.expert_bias";
        expert_bias_ = Tensor::load_from_file(ss_bias.str());
    }
}

void SparseMoeBlock::route_tokens(const Tensor& router_logits, 
                                   std::vector<int>& top_k_indices,
                                   std::vector<float>& top_k_weights) {
    // Router logic runs on CPU (mostly) and is replicated.
    size_t num_logits = router_logits.size();
    std::vector<float> logits_host(num_logits);
    CHECK_CUDA(cudaMemcpy(logits_host.data(), router_logits.data(), num_logits * sizeof(float), cudaMemcpyDeviceToHost));

    // [FIX] Load Expert Bias to Host to apply during routing
    std::vector<float> expert_bias_host;
    if (USE_EXPERT_BIAS && expert_bias_.size() > 0) {
        expert_bias_host.resize(NUM_EXPERTS);
        CHECK_CUDA(cudaMemcpy(expert_bias_host.data(), expert_bias_.data(), NUM_EXPERTS * sizeof(float), cudaMemcpyDeviceToHost));
    }

    size_t num_tokens = router_logits.size(0);
    
    top_k_indices.resize(num_tokens * NUM_EXPERTS_PER_TOK);
    top_k_weights.resize(num_tokens * NUM_EXPERTS_PER_TOK);
    
    for (size_t t = 0; t < num_tokens; t++) {
        std::vector<float> routing_weights(NUM_EXPERTS);
        for (size_t e = 0; e < NUM_EXPERTS; e++) {
            float logit = logits_host[t * NUM_EXPERTS + e]; 
            routing_weights[e] = 1.0f / (1.0f + std::exp(-logit));
        }
        
        std::vector<std::pair<float, int>> scores(NUM_EXPERTS);
        for (size_t e = 0; e < NUM_EXPERTS; e++) {
             float score = routing_weights[e];
             // [FIX] Add bias if enabled
             if (USE_EXPERT_BIAS && !expert_bias_host.empty()) {
                 score += expert_bias_host[e];
             }
             scores[e] = {score, (int)e};
        }
        
        std::partial_sort(scores.begin(), scores.begin() + NUM_EXPERTS_PER_TOK, scores.end(),
                         [](const auto& a, const auto& b) { return a.first > b.first; });
        
        std::vector<float> selected_weights(NUM_EXPERTS_PER_TOK);
        for (size_t k = 0; k < NUM_EXPERTS_PER_TOK; k++) {
            int expert_idx = scores[k].second;
            top_k_indices[t * NUM_EXPERTS_PER_TOK + k] = expert_idx;
            // Original implementation usually uses the *routed* sigmoid value (without bias) for weighting,
            // or re-normalizes. The bias is for selection.
            // Python: routing_weights[selected_experts]
            selected_weights[k] = routing_weights[expert_idx]; 
        }
        
        if (NORM_TOPK_PROB) {
            float sum = 0.0f;
            for (size_t k = 0; k < NUM_EXPERTS_PER_TOK; k++) sum += selected_weights[k];
            if (sum > 1e-6f) {
                for (size_t k = 0; k < NUM_EXPERTS_PER_TOK; k++) selected_weights[k] /= sum;
            }
        }
        
        for (size_t k = 0; k < NUM_EXPERTS_PER_TOK; k++) {
            top_k_weights[t * NUM_EXPERTS_PER_TOK + k] = selected_weights[k] * ROUTED_SCALING_FACTOR;
        }
    }
}

void SparseMoeBlock::forward(const Tensor& x, Tensor& y, Tensor& router_logits) {
    size_t batch = x.size(0);
    size_t seq_len = x.size(1);
    size_t hidden_size = x.size(2);
    
    Tensor x_flat = x.view({batch * seq_len, hidden_size});
    
    router_logits = Tensor({batch * seq_len, NUM_EXPERTS});
    tensor_ops::matmul_transposed(x_flat, gate_, router_logits);
    
    std::vector<int> top_k_indices;
    std::vector<float> top_k_weights;
    route_tokens(router_logits, top_k_indices, top_k_weights);
    
    y = Tensor({batch, seq_len, hidden_size});
    y.zero(); // GPU zero
    
    for (size_t t = 0; t < batch * seq_len; t++) {
        for (size_t k = 0; k < NUM_EXPERTS_PER_TOK; k++) {
            int expert_idx = top_k_indices[t * NUM_EXPERTS_PER_TOK + k];
            float weight = top_k_weights[t * NUM_EXPERTS_PER_TOK + k];
            
            // Extract token
            Tensor token_in({1, 1, hidden_size});
            CHECK_CUDA(cudaMemcpy(token_in.data(), x_flat.data() + t * hidden_size, 
                                  hidden_size * sizeof(float), cudaMemcpyDeviceToDevice));
            
            // Expert forward
            Tensor expert_out({1, 1, hidden_size});
            experts_[expert_idx].forward(token_in, expert_out);
            
            // Apply weight
            Tensor weighted_out({1, 1, hidden_size});
            tensor_ops::mul_scalar(expert_out, weight, weighted_out);
            
            // Add to Accumulator (view of y at timestep t)
            Tensor y_view({1, 1, hidden_size}, y.data() + t * hidden_size, false);
            tensor_ops::add(y_view, weighted_out, y_view);
        }
    }
}

// Attention Implementation
Attention::Attention(int layer_idx) : layer_idx_(layer_idx) {
    MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank_);
    MPI_Comm_size(MPI_COMM_WORLD, &mpi_world_size_);

    std::stringstream ss_q, ss_k, ss_v, ss_o, ss_q_ln, ss_k_ln;
    ss_q << "layers." << layer_idx << ".self_attn.q_proj.weight";
    ss_k << "layers." << layer_idx << ".self_attn.k_proj.weight";
    ss_v << "layers." << layer_idx << ".self_attn.v_proj.weight";
    ss_o << "layers." << layer_idx << ".self_attn.out_proj.weight";
    ss_q_ln << "layers." << layer_idx << ".self_attn.q_layernorm.weight";
    ss_k_ln << "layers." << layer_idx << ".self_attn.k_layernorm.weight";
    
    // TP: Q/K/V (Col Parallel), O (Row Parallel)
    q_proj_ = load_and_slice_tensor(ss_q.str(), SliceType::ROW, mpi_rank_, mpi_world_size_);
    k_proj_ = load_and_slice_tensor(ss_k.str(), SliceType::ROW, mpi_rank_, mpi_world_size_);
    v_proj_ = load_and_slice_tensor(ss_v.str(), SliceType::ROW, mpi_rank_, mpi_world_size_);
    o_proj_ = load_and_slice_tensor(ss_o.str(), SliceType::COLUMN, mpi_rank_, mpi_world_size_);
    
    q_layernorm_ = std::make_unique<RMSNorm>(ss_q_ln.str());
    k_layernorm_ = std::make_unique<RMSNorm>(ss_k_ln.str());
}

// Declare local kernels
extern void launch_permute_0213(const Tensor& src, Tensor& dst);
extern void launch_causal_mask(Tensor& scores);

void Attention::forward(const Tensor& x, const Tensor& cos, const Tensor& sin,
                       const Tensor* attention_mask, Tensor& output) {
    size_t batch = x.size(0);
    size_t seq_len = x.size(1);
    size_t hidden_size = x.size(2);
    
    size_t local_num_q_heads = NUM_ATTENTION_HEADS / mpi_world_size_;
    size_t local_num_kv_heads = NUM_KEY_VALUE_HEADS / mpi_world_size_;
    
    Tensor x_flat = x.view({batch * seq_len, hidden_size});
    
    // 1. Projection (Column Parallel)
    Tensor q_proj_out({batch * seq_len, local_num_q_heads * HEAD_DIM});
    Tensor k_proj_out({batch * seq_len, local_num_kv_heads * HEAD_DIM});
    Tensor v_proj_out({batch * seq_len, local_num_kv_heads * HEAD_DIM});
    
    tensor_ops::matmul_transposed(x_flat, q_proj_, q_proj_out);
    tensor_ops::matmul_transposed(x_flat, k_proj_, k_proj_out);
    tensor_ops::matmul_transposed(x_flat, v_proj_, v_proj_out);
    
    // 2. Reshape for Norm & RoPE
    Tensor q_reshaped({batch, seq_len, local_num_q_heads, HEAD_DIM});
    Tensor k_reshaped({batch, seq_len, local_num_kv_heads, HEAD_DIM});
    Tensor v_reshaped({batch, seq_len, local_num_kv_heads, HEAD_DIM});
    
    CHECK_CUDA(cudaMemcpy(q_reshaped.data(), q_proj_out.data(), q_reshaped.size() * sizeof(float), cudaMemcpyDeviceToDevice));
    CHECK_CUDA(cudaMemcpy(k_reshaped.data(), k_proj_out.data(), k_reshaped.size() * sizeof(float), cudaMemcpyDeviceToDevice));
    CHECK_CUDA(cudaMemcpy(v_reshaped.data(), v_proj_out.data(), v_reshaped.size() * sizeof(float), cudaMemcpyDeviceToDevice));
    
    // Norm
    Tensor q_normed({batch, seq_len, local_num_q_heads, HEAD_DIM});
    Tensor k_normed({batch, seq_len, local_num_kv_heads, HEAD_DIM});
    q_layernorm_->forward(q_reshaped, q_normed);
    k_layernorm_->forward(k_reshaped, k_normed);
    
    Tensor q({batch, local_num_q_heads, seq_len, HEAD_DIM});
    Tensor k({batch, local_num_kv_heads, seq_len, HEAD_DIM});
    Tensor v({batch, local_num_kv_heads, seq_len, HEAD_DIM});
    
    launch_permute_0213(q_normed, q);
    launch_permute_0213(k_normed, k);
    launch_permute_0213(v_reshaped, v);
    
    tensor_ops::apply_rotary_pos_emb(q, k, cos, sin);
    
    Tensor k_repeated({batch, local_num_q_heads, seq_len, HEAD_DIM});
    Tensor v_repeated({batch, local_num_q_heads, seq_len, HEAD_DIM});
    tensor_ops::repeat_kv(k, NUM_KEY_VALUE_GROUPS, k_repeated);
    tensor_ops::repeat_kv(v, NUM_KEY_VALUE_GROUPS, v_repeated);
    
    // Attention Score & Softmax
    float scale = 1.0f / std::sqrt((float)HEAD_DIM);
    Tensor attn_output({batch, local_num_q_heads, seq_len, HEAD_DIM});
    
    for (size_t b = 0; b < batch; b++) {
        for (size_t h = 0; h < local_num_q_heads; h++) {
            size_t offset_q = (b * local_num_q_heads + h) * seq_len * HEAD_DIM;
            Tensor q_head({seq_len, HEAD_DIM}, q.data() + offset_q, false);
            Tensor k_head({seq_len, HEAD_DIM}, k_repeated.data() + offset_q, false);
            
            Tensor scores({seq_len, seq_len});
            tensor_ops::matmul_transposed(q_head, k_head, scores);
            tensor_ops::mul_scalar(scores, scale, scores);
            
            launch_causal_mask(scores);
            Tensor attn_weights({seq_len, seq_len});
            tensor_ops::softmax(scores, attn_weights, -1);
            
            Tensor v_head({seq_len, HEAD_DIM}, v_repeated.data() + offset_q, false);
            Tensor out_head({seq_len, HEAD_DIM}, attn_output.data() + offset_q, false);
            tensor_ops::matmul(attn_weights, v_head, out_head);
        }
    }
    
    Tensor attn_permuted({batch, seq_len, local_num_q_heads, HEAD_DIM});
    launch_permute_0213(attn_output, attn_permuted);
    
    Tensor attn_flat = attn_permuted.view({batch * seq_len, local_num_q_heads * HEAD_DIM});
    
    // 3. Output Projection (Row Parallel)
    Tensor output_flat({batch * seq_len, hidden_size});
    tensor_ops::matmul_transposed(attn_flat, o_proj_, output_flat);
    
    // 4. AllReduce
    tensor_allreduce_sum(output_flat, mpi_rank_, mpi_world_size_);
    
    output_flat.reshape({batch, seq_len, hidden_size});
    
    if (output.size() == 0) output = Tensor({batch, seq_len, hidden_size});
    CHECK_CUDA(cudaMemcpy(output.data(), output_flat.data(), output.size() * sizeof(float), cudaMemcpyDeviceToDevice));
}

// ShortConv Implementation
ShortConv::ShortConv(int layer_idx) : layer_idx_(layer_idx) {
    MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank_);
    MPI_Comm_size(MPI_COMM_WORLD, &mpi_world_size_);

    std::stringstream ss_conv, ss_in, ss_out;
    ss_conv << "layers." << layer_idx << ".conv.conv.weight";
    ss_in << "layers." << layer_idx << ".conv.in_proj.weight";
    ss_out << "layers." << layer_idx << ".conv.out_proj.weight";
    
    conv_weight_ = Tensor::load_from_file(ss_conv.str());
    in_proj_weight_ = Tensor::load_from_file(ss_in.str());
    out_proj_weight_ = Tensor::load_from_file(ss_out.str());
    
    if (USE_CONV_BIAS) {
        std::stringstream ss_b1, ss_b2, ss_b3;
        ss_b1 << "layers." << layer_idx << ".conv.conv.bias";
        ss_b2 << "layers." << layer_idx << ".conv.in_proj.bias";
        ss_b3 << "layers." << layer_idx << ".conv.out_proj.bias";
        if (g_model_loader->has_tensor(ss_b1.str())) conv_bias_ = Tensor::load_from_file(ss_b1.str());
        if (g_model_loader->has_tensor(ss_b2.str())) in_proj_bias_ = Tensor::load_from_file(ss_b2.str());
        if (g_model_loader->has_tensor(ss_b3.str())) out_proj_bias_ = Tensor::load_from_file(ss_b3.str());
    }
}

// Declare local kernels for ShortConv
extern void launch_add_bias_flat(Tensor& t, const Tensor& bias);
extern void launch_transpose_021(const Tensor& src, Tensor& dst, int d1, int d2);
extern void launch_short_conv_split_gate(const Tensor& BCx, Tensor& B, Tensor& C, Tensor& x_gate, Tensor& Bx);

void ShortConv::forward(const Tensor& x, Tensor& y) {
    size_t batch = x.size(0);
    size_t seq_len = x.size(1);
    size_t hidden_size = x.size(2);
    
    Tensor x_flat = x.view({batch * seq_len, hidden_size});
    Tensor in_proj_out({batch * seq_len, 3 * hidden_size});
    tensor_ops::matmul_transposed(x_flat, in_proj_weight_, in_proj_out);
    
    if (USE_CONV_BIAS && in_proj_bias_.size() > 0) launch_add_bias_flat(in_proj_out, in_proj_bias_);
    
    Tensor BCx({batch, 3 * hidden_size, seq_len});
    launch_transpose_021(in_proj_out, BCx, seq_len, 3*hidden_size);
    
    Tensor B({batch, hidden_size, seq_len});
    Tensor C({batch, hidden_size, seq_len});
    Tensor x_gate({batch, hidden_size, seq_len});
    Tensor Bx({batch, hidden_size, seq_len});
    
    launch_short_conv_split_gate(BCx, B, C, x_gate, Bx);
    
    Tensor conv_out({batch, hidden_size, seq_len});
    tensor_ops::causal_conv1d(Bx, conv_weight_, USE_CONV_BIAS ? &conv_bias_ : nullptr, conv_out);
    
    Tensor y_pre({batch, hidden_size, seq_len});
    tensor_ops::mul(C, conv_out, y_pre);
    
    Tensor y_pre_transposed({batch, seq_len, hidden_size});
    launch_transpose_021(y_pre, y_pre_transposed, hidden_size, seq_len); 
    
    Tensor y_pre_flat = y_pre_transposed.view({batch * seq_len, hidden_size});
    Tensor y_flat({batch * seq_len, hidden_size});
    tensor_ops::matmul_transposed(y_pre_flat, out_proj_weight_, y_flat);
    
    if (USE_CONV_BIAS && out_proj_bias_.size() > 0) launch_add_bias_flat(y_flat, out_proj_bias_);
    
    y_flat.reshape({batch, seq_len, hidden_size});
    if (y.size() == 0) y = Tensor({batch, seq_len, hidden_size});
    CHECK_CUDA(cudaMemcpy(y.data(), y_flat.data(), y.size() * sizeof(float), cudaMemcpyDeviceToDevice));
}


// ============================================================================
// Local CUDA Kernels (Implementation)
// ============================================================================

__global__ void permute_0213_kernel(const float* src, float* dst, int B, int S, int H, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * S * H * D) return;
    
    int d = idx % D;
    int temp = idx / D;
    int h = temp % H;
    temp /= H;
    int s = temp % S;
    int b = temp / S;
    
    int dst_idx = ((b * H + h) * S + s) * D + d;
    dst[dst_idx] = src[idx];
}

void launch_permute_0213(const Tensor& src, Tensor& dst) {
    int B = src.shape()[0];
    int S = src.shape()[1];
    int H = src.shape()[2];
    int D = src.shape()[3];
    int total = B * S * H * D;
    permute_0213_kernel<<<(total + 255)/256, 256>>>(src.data(), dst.data(), B, S, H, D);
}

__global__ void causal_mask_kernel(float* scores, int seq_len) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= seq_len * seq_len) return;
    
    int c = idx % seq_len;
    int r = idx / seq_len;
    
    if (c > r) scores[idx] = -INFINITY;
}

void launch_causal_mask(Tensor& scores) {
    int seq_len = scores.shape()[0];
    causal_mask_kernel<<<(seq_len * seq_len + 255)/256, 256>>>(scores.data(), seq_len);
}

__global__ void add_bias_flat_kernel(float* t, const float* bias, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Assume t is flattened (N, dim), grid covers total elements
    int d = idx % dim;
    t[idx] += bias[d];
}

void launch_add_bias_flat(Tensor& t, const Tensor& bias) {
    size_t total = t.size();
    size_t dim = bias.size();
    add_bias_flat_kernel<<<(total + 255)/256, 256>>>(t.data(), bias.data(), dim);
}

__global__ void transpose_021_kernel(const float* src, float* dst, int B, int D1, int D2) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * D1 * D2) return;
    
    int d2 = idx % D2;
    int temp = idx / D2;
    int d1 = temp % D1;
    int b = temp / D1;
    
    int dst_idx = (b * D2 * D1) + (d2 * D1) + d1;
    dst[dst_idx] = src[idx];
}

void launch_transpose_021(const Tensor& src, Tensor& dst, int d1, int d2) {
    size_t total = src.size();
    int batch = total / (d1 * d2);
    transpose_021_kernel<<<(total + 255)/256, 256>>>(src.data(), dst.data(), batch, d1, d2);
}

__global__ void short_conv_split_gate_kernel(const float* BCx, float* B, float* C, float* gate, float* Bx, 
                                             int batch, int hidden, int seq) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * hidden * seq;
    if (idx >= total) return;
    
    int s = idx % seq;
    int temp = idx / seq;
    int h = temp % hidden;
    int b = temp / hidden;
    
    // BCx is (B, 3H, S).
    int b_offset = b * 3 * hidden * seq;
    
    int idx_B = b_offset + h * seq + s;
    int idx_C = b_offset + (h + hidden) * seq + s;
    int idx_G = b_offset + (h + 2*hidden) * seq + s;
    
    float val_B = BCx[idx_B];
    float val_C = BCx[idx_C];
    float val_G = BCx[idx_G];
    float val_Bx = val_B * val_G; 
    
    B[idx] = val_B;
    C[idx] = val_C;
    gate[idx] = val_G;
    Bx[idx] = val_Bx;
}

void launch_short_conv_split_gate(const Tensor& BCx, Tensor& B, Tensor& C, Tensor& x_gate, Tensor& Bx) {
    int batch = B.shape()[0];
    int hidden = B.shape()[1];
    int seq = B.shape()[2];
    int total = batch * hidden * seq;
    short_conv_split_gate_kernel<<<(total+255)/256, 256>>>(BCx.data(), B.data(), C.data(), x_gate.data(), Bx.data(),
                                                           batch, hidden, seq);
}

// ============================================================================
// DecoderLayer & LFM2Model Implementation
// ============================================================================

DecoderLayer::DecoderLayer(int layer_idx, bool is_attention_layer)
    : layer_idx_(layer_idx), is_attention_layer_(is_attention_layer) {
    
    std::stringstream ss_norm1, ss_norm2;
    ss_norm1 << "layers." << layer_idx << ".operator_norm.weight";
    ss_norm2 << "layers." << layer_idx << ".ffn_norm.weight";
    
    input_layernorm_ = std::make_unique<RMSNorm>(ss_norm1.str());
    post_attention_layernorm_ = std::make_unique<RMSNorm>(ss_norm2.str());
    
    if (is_attention_layer) {
        self_attn_ = std::make_unique<Attention>(layer_idx);
    } else {
        short_conv_ = std::make_unique<ShortConv>(layer_idx);
    }
    
    if (static_cast<size_t>(layer_idx) >= NUM_DENSE_LAYERS) {
        moe_block_ = std::make_unique<SparseMoeBlock>(layer_idx);
    } else {
        std::stringstream ss_w1, ss_w2, ss_w3;
        ss_w1 << "layers." << layer_idx << ".feed_forward.w1.weight";
        ss_w2 << "layers." << layer_idx << ".feed_forward.w2.weight";
        ss_w3 << "layers." << layer_idx << ".feed_forward.w3.weight";
        dense_mlp_ = std::make_unique<MLP>(ss_w1.str(), ss_w2.str(), ss_w3.str());
    }
}

void DecoderLayer::forward(const Tensor& x, const Tensor& cos, const Tensor& sin,
                          const Tensor* attention_mask, Tensor& output) {
    Tensor normed_input(x.shape());
    input_layernorm_->forward(x, normed_input);
    
    Tensor attn_output(x.shape());
    if (is_attention_layer_) {
        self_attn_->forward(normed_input, cos, sin, attention_mask, attn_output);
    } else {
        short_conv_->forward(normed_input, attn_output);
    }
    
    Tensor hidden_states(x.shape());
    tensor_ops::add(x, attn_output, hidden_states);
    
    Tensor normed_hidden(x.shape());
    post_attention_layernorm_->forward(hidden_states, normed_hidden);
    
    Tensor ffn_output;
    if (moe_block_) {
        Tensor router_logits;
        moe_block_->forward(normed_hidden, ffn_output, router_logits);
    } else {
        dense_mlp_->forward(normed_hidden, ffn_output);
    }
    
    tensor_ops::add(hidden_states, ffn_output, output);
}

// LFM2Model Implementation
LFM2Model::LFM2Model(const std::string& model_file) {
    MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank_);
    MPI_Comm_size(MPI_COMM_WORLD, &mpi_world_size_);

    if (mpi_rank_ == 0) std::cout << "Loading LFM2-8B-A1B model from " << model_file << std::endl;
    
    g_model_loader = std::make_unique<ModelLoader>(model_file);
    
    load_embeddings();
    load_layers();
    load_output_layers();
    
    rotary_emb_ = std::make_unique<RotaryEmbedding>();
    
    if (mpi_rank_ == 0) std::cout << "Model loaded successfully!" << std::endl;
}

void LFM2Model::load_embeddings() {
    if (mpi_rank_ == 0) std::cout << "Loading embeddings..." << std::endl;
    embed_tokens_ = Tensor::load_from_file("embed_tokens.weight");
    if (mpi_rank_ == 0) std::cout << "  Embeddings shape: " << embed_tokens_.size(0) << " x " << embed_tokens_.size(1) << std::endl;
}

void LFM2Model::load_layers() {
    if (mpi_rank_ == 0) std::cout << "Loading " << NUM_HIDDEN_LAYERS << " decoder layers..." << std::endl;
    
    layers_.reserve(NUM_HIDDEN_LAYERS);
    for (size_t i = 0; i < NUM_HIDDEN_LAYERS; i++) {
        bool is_attention = (LAYER_TYPES[i] == 0);
        if (mpi_rank_ == 0) std::cout << "  Layer " << i << ": " << (is_attention ? "Attention" : "Conv") << std::endl;
        layers_.push_back(std::make_unique<DecoderLayer>(i, is_attention));
    }
}

void LFM2Model::load_output_layers() {
    if (mpi_rank_ == 0) std::cout << "Loading output layers..." << std::endl;
    
    norm_ = std::make_unique<RMSNorm>("embedding_norm.weight");
    
    if (g_model_loader->has_tensor("lm_head.weight")) {
        lm_head_ = Tensor::load_from_file("lm_head.weight");
    } else {
        lm_head_ = embed_tokens_;
        if (mpi_rank_ == 0) std::cout << "  Using tied weights for LM head" << std::endl;
    }
}

void LFM2Model::forward(const std::vector<int>& input_ids, Tensor& logits) {
    size_t batch = 1;
    size_t seq_len = input_ids.size();
    
    Tensor hidden_states({batch, seq_len, HIDDEN_SIZE});
    
    for (size_t i = 0; i < seq_len; i++) {
        int token_id = input_ids[i];
        CHECK_CUDA(cudaMemcpy(hidden_states.data() + i * HIDDEN_SIZE, 
                              embed_tokens_.data() + token_id * HIDDEN_SIZE, 
                              HIDDEN_SIZE * sizeof(float), 
                              cudaMemcpyDeviceToDevice));
    }
    
    Tensor cos({seq_len, HEAD_DIM});
    Tensor sin({seq_len, HEAD_DIM});
    rotary_emb_->forward(seq_len, cos, sin);
    
    Tensor* attention_mask = nullptr;
    
    for (size_t i = 0; i < NUM_HIDDEN_LAYERS; i++) {
        Tensor output({batch, seq_len, HIDDEN_SIZE});
        layers_[i]->forward(hidden_states, cos, sin, attention_mask, output);
        hidden_states = std::move(output); 
    }
    
    Tensor normed_output({batch, seq_len, HIDDEN_SIZE});
    norm_->forward(hidden_states, normed_output);
    
    Tensor last_hidden({batch, 1, HIDDEN_SIZE});
    CHECK_CUDA(cudaMemcpy(last_hidden.data(), 
                          normed_output.data() + (seq_len - 1) * HIDDEN_SIZE, 
                          HIDDEN_SIZE * sizeof(float), 
                          cudaMemcpyDeviceToDevice));
    
    Tensor last_hidden_flat = last_hidden.view({batch, HIDDEN_SIZE});
    
    logits = Tensor({batch, VOCAB_SIZE});
    tensor_ops::matmul_transposed(last_hidden_flat, lm_head_, logits);
}