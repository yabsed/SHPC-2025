#pragma once

#include "tensor.h"
#include "layer.h"
#include "config.h"
#include "model_loader.h"
#include <vector>
#include <memory>
#include <string>

// Global model loader (defined in model.cu)
extern std::unique_ptr<ModelLoader> g_model_loader;

class LFM2Model {
public:
    LFM2Model(const std::string& model_file);
    
    // Forward pass
    void forward(const std::vector<int>& input_ids, Tensor& logits);

    // Batched forward pass: input_ids is a device pointer to (batch * seq_len) int32 token ids.
    void forward_batch(const int* input_ids_device, size_t batch, size_t seq_len, Tensor& logits, cudaStream_t stream = 0);

    // Pipeline-microbatched forward pass (for pp_size_ > 1): internally splits batch into micro-batches
    // and pipelines activations across pipeline stages.
    // - All ranks must call this collectively with the same (batch, seq_len, micro_batch).
    // - Only stage 0 (pp_rank_==0) returns logits (shape: [batch, VOCAB_SIZE]); other stages return empty Tensor.
    void forward_batch_pipelined(const int* input_ids_device,
                                size_t batch,
                                size_t seq_len,
                                size_t micro_batch,
                                Tensor& logits,
                                cudaStream_t stream = 0);
    
private:
    std::unique_ptr<ModelLoader> loader_;
    
    // Embeddings
    Tensor embed_tokens_;
    
    // Decoder layers
    std::vector<std::unique_ptr<DecoderLayer>> layers_;
    
    // Final norm
    std::unique_ptr<RMSNorm> norm_;
    
    // LM head (output projection)
    Tensor lm_head_;
    
    // RoPE
    std::unique_ptr<RotaryEmbedding> rotary_emb_;

    // Pipeline-parallel (layer-parallel) stage info
    int pp_rank_ = 0;
    int pp_size_ = 1;
    size_t layer_begin_ = 0;
    size_t layer_end_ = 0;
    
    // Helper functions
    void load_embeddings();
    void load_layers();
    void load_output_layers();
};