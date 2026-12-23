#include "model.h"

#include <algorithm>
#include <chrono>
#include <stdexcept>

#include "ops.h"
#include "session.h"

namespace wisteria {

// ----------------------------------------------------------------------------
// Config
// ----------------------------------------------------------------------------

LlamaConfig LlamaConfig::from_gguf(const GgufFile& f) {
    const std::string arch(f.get_string("general.architecture"));
    if (arch != "llama" && arch != "qwen2")
        throw std::runtime_error("unsupported architecture '" + arch + "' (supported: llama, qwen2)");
    auto u = [&](const char* key) {
        uint64_t v = f.get(arch + key).as_uint();
        if (v == 0 || v > UINT32_MAX) throw std::runtime_error(arch + key + " out of range");
        return (uint32_t)v;
    };

    // Llama 3.1+ stretches its rotary frequencies; without that the output would
    // be subtly wrong, so refuse instead.
    if (f.find_tensor("rope_freqs.weight")) throw std::runtime_error("scaled RoPE (Llama 3.1 and later) not supported yet");

    LlamaConfig c;
    if (arch == "qwen2") {
        c.qkv_bias = true;
        c.rope_pairs = ops::RopePairs::Halves;
    }
    c.dim = u(".embedding_length");
    c.n_layers = u(".block_count");
    c.n_heads = u(".attention.head_count");
    c.n_kv_heads = (uint32_t)f.get_uint(arch + ".attention.head_count_kv", c.n_heads);
    c.ffn_dim = u(".feed_forward_length");
    c.context_len = u(".context_length");
    c.norm_eps = (float)f.get_float(arch + ".attention.layer_norm_rms_epsilon", 1e-5);
    c.rope_theta = (float)f.get_float(arch + ".rope.freq_base", 10000.0);
    c.vocab_size = (uint32_t)f.tensor("token_embd.weight").dims.at(1);

    if (c.dim % c.n_heads != 0) throw std::runtime_error("dim not divisible by head count");
    c.head_dim = c.dim / c.n_heads;
    if (c.n_kv_heads == 0 || c.n_heads % c.n_kv_heads != 0)
        throw std::runtime_error("head_count must be a multiple of head_count_kv");
    if (f.get_uint(arch + ".rope.dimension_count", c.head_dim) != c.head_dim)
        throw std::runtime_error("partial RoPE (rope.dimension_count != head_dim) not supported");
    if (c.head_dim % 2 != 0) throw std::runtime_error("head_dim must be even for RoPE");
    return c;
}

std::string LlamaConfig::summary() const {
    return "D=" + std::to_string(dim) + " L=" + std::to_string(n_layers) + " Hq=" + std::to_string(n_heads) +
           " Hkv=" + std::to_string(n_kv_heads) + " d=" + std::to_string(head_dim) + " F=" +
           std::to_string(ffn_dim) + " V=" + std::to_string(vocab_size) + " ctx=" + std::to_string(context_len);
}

// ----------------------------------------------------------------------------
// Weight loading
// ----------------------------------------------------------------------------

// Look up a tensor and insist on exactly the expected ggml dims ([in, out]).
static const TensorInfo* get_tensor(const GgufFile& f, const std::string& name, const std::vector<uint64_t>& dims) {
    const TensorInfo& t = f.tensor(name);
    if (t.dims != dims) {
        std::string got, want;
        for (auto d : t.dims) got += std::to_string(d) + " ";
        for (auto d : dims) want += std::to_string(d) + " ";
        throw std::runtime_error(name + " has dims [" + got + "], expected [" + want + "]");
    }
    return &t;
}

static const float* get_f32(const GgufFile& f, const std::string& name, uint64_t n) {
    const TensorInfo& t = *get_tensor(f, name, {n});
    if (t.type != GgmlType::F32) throw std::runtime_error(name + " must be F32");
    // GGUF guarantees 32-byte alignment of tensor data, so reading it as
    // float* is properly aligned.
    return reinterpret_cast<const float*>(t.data);
}

static ops::Weight get_matrix(const GgufFile& f, const std::string& name, uint64_t in, uint64_t out) {
    const TensorInfo& t = *get_tensor(f, name, {in, out});
    if (t.type != GgmlType::F32 && t.type != GgmlType::Q8_0 && t.type != GgmlType::Q4_0 &&
        t.type != GgmlType::Q4_K && t.type != GgmlType::Q6_K)
        throw std::runtime_error(name + " is " + ggml_type_traits(t.type)->name +
                                 "; supported: F32, Q8_0, Q4_0, Q4_K, Q6_K");
    return {t.type, t.data, (size_t)in, (size_t)out};
}

LlamaModel::LlamaModel(const std::string& path) : file_(path), cfg_(LlamaConfig::from_gguf(file_)) {
    const uint64_t D = cfg_.dim, F = cfg_.ffn_dim, V = cfg_.vocab_size;
    const uint64_t q_dim = (uint64_t)cfg_.n_heads * cfg_.head_dim;
    const uint64_t kv_dim = (uint64_t)cfg_.n_kv_heads * cfg_.head_dim;

    token_embd_ = get_matrix(file_, "token_embd.weight", D, V);
    output_norm_ = get_f32(file_, "output_norm.weight", D);
    // Tied embeddings: small models reuse the input embedding as the output
    // head, and the converter then simply omits output.weight.
    output_ = file_.find_tensor("output.weight") ? get_matrix(file_, "output.weight", D, V) : token_embd_;

    layers_.resize(cfg_.n_layers);
    for (uint32_t i = 0; i < cfg_.n_layers; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        LayerWeights& l = layers_[i];
        l.attn_norm = get_f32(file_, p + "attn_norm.weight", D);
        l.wq = get_matrix(file_, p + "attn_q.weight", D, q_dim);
        l.wk = get_matrix(file_, p + "attn_k.weight", D, kv_dim);
        l.wv = get_matrix(file_, p + "attn_v.weight", D, kv_dim);
        l.wo = get_matrix(file_, p + "attn_output.weight", q_dim, D);
        if (cfg_.qkv_bias) {
            l.bq = get_f32(file_, p + "attn_q.bias", q_dim);
            l.bk = get_f32(file_, p + "attn_k.bias", kv_dim);
            l.bv = get_f32(file_, p + "attn_v.bias", kv_dim);
        }
        l.ffn_norm = get_f32(file_, p + "ffn_norm.weight", D);
        l.w_gate = get_matrix(file_, p + "ffn_gate.weight", D, F);
        l.w_up = get_matrix(file_, p + "ffn_up.weight", D, F);
        l.w_down = get_matrix(file_, p + "ffn_down.weight", F, D);
    }
}

// ----------------------------------------------------------------------------
// Forward pass
// ----------------------------------------------------------------------------
//
// A note on RoPE and the GGUF Q/K permutation (Llama; Qwen2 files are not permuted)
// -------------------------------------------
// Hugging Face Llama rotates pairs (x[i], x[i + d/2]). llama.cpp's converter
// PERMUTES the rows of wq and wk inside each head so that those same pairs
// land next to each other, as (x[2i], x[2i+1]). We therefore apply RoPE to
// adjacent pairs, using the same frequency theta^(-2i/d) for pair i.
//
// Do we need to undo the permutation afterwards? No. Attention only uses q
// and k through dot products q.k, and a dot product does not change if you
// permute the elements of BOTH vectors the same way. v and wo are not
// permuted, so the attention output is identical to Hugging Face's.

std::vector<float> LlamaModel::forward(const std::vector<int32_t>& tokens) const {
    if (tokens.empty()) throw std::runtime_error("forward: empty token list");
    if (tokens.size() > cfg_.context_len) throw std::runtime_error("sequence longer than the model's context length");
    KVCache cache(cfg_, tokens.size());
    return forward_cached(tokens, cache, true);
}

std::vector<float> LlamaModel::forward_cached(const std::vector<int32_t>& tokens, KVCache& cache,
                                              bool all_logits) const {
    const LlamaConfig& c = cfg_;
    const size_t T = tokens.size(), pos0 = cache.size();
    const size_t D = c.dim, F = c.ffn_dim, V = c.vocab_size;
    const size_t q_dim = (size_t)c.n_heads * c.head_dim, kv_dim = (size_t)c.n_kv_heads * c.head_dim;

    // Check everything before touching the cache, so a rejected call is harmless.
    if (T == 0) throw std::runtime_error("forward: empty token list");
    if (cache.n_layers_ != c.n_layers || cache.kv_dim_ != kv_dim)
        throw std::runtime_error("KV cache was created for a different model");
    if (T > cache.capacity() - pos0) throw std::runtime_error("KV cache is full");
    for (int32_t id : tokens)
        if (id < 0 || (uint32_t)id >= V) throw std::runtime_error("token id out of range: " + std::to_string(id));

    // Activation buffers, allocated once per call.
    std::vector<float> x(T * D);        // the residual stream
    std::vector<float> xn(T * D);       // normalized copy fed to each sublayer
    std::vector<float> q(T * q_dim), att(T * q_dim);
    std::vector<float> gate(T * F), up(T * F);
    std::vector<float> tmp(T * D);
    const std::vector<float> rope_cs = ops::rope_table(T, c.head_dim, pos0, c.rope_theta);
    std::vector<float> scratch(c.n_heads * (pos0 + T));

    // 1. Embedding lookup: row `token` of the [V, D] table.
    for (size_t t = 0; t < T; ++t) ops::get_row(x.data() + t * D, token_embd_, (size_t)tokens[t]);

    for (size_t i = 0; i < layers_.size(); ++i) {
        const LayerWeights& l = layers_[i];
        // The new keys/values are computed straight into their cache rows.
        // Keys are stored AFTER RoPE: a token's absolute position never changes.
        float* const K = cache.k(i);
        float* const Vals = cache.v(i);
        float* const k_new = K + pos0 * kv_dim;
        float* const v_new = Vals + pos0 * kv_dim;

        // 2. Attention sublayer:  x += Wo · Attn(RoPE(Wq·n), RoPE(Wk·n), Wv·n),  n = RMSNorm(x)
        ops::rmsnorm(xn.data(), x.data(), l.attn_norm, T, D, c.norm_eps);
        ops::matmul(q.data(), xn.data(), l.wq, T);
        ops::matmul(k_new, xn.data(), l.wk, T);
        ops::matmul(v_new, xn.data(), l.wv, T);
        if (c.qkv_bias) {
            ops::add_to_rows(q.data(), l.bq, T, q_dim);
            ops::add_to_rows(k_new, l.bk, T, kv_dim);
            ops::add_to_rows(v_new, l.bv, T, kv_dim);
        }
        ops::rope(q.data(), T, c.n_heads, c.head_dim, rope_cs.data(), c.rope_pairs);
        ops::rope(k_new, T, c.n_kv_heads, c.head_dim, rope_cs.data(), c.rope_pairs);
        ops::attention(att.data(), q.data(), K, Vals, T, pos0, c.n_heads, c.n_kv_heads, c.head_dim,
                       scratch.data());
        ops::matmul(tmp.data(), att.data(), l.wo, T);
        ops::add_inplace(x.data(), tmp.data(), T * D);

        // 3. Feed-forward sublayer:  x += W_down · (silu(W_gate·n) * (W_up·n)),  n = RMSNorm(x)
        ops::rmsnorm(xn.data(), x.data(), l.ffn_norm, T, D, c.norm_eps);
        ops::matmul(gate.data(), xn.data(), l.w_gate, T);
        ops::matmul(up.data(), xn.data(), l.w_up, T);
        ops::swiglu(gate.data(), up.data(), T * F);
        ops::matmul(tmp.data(), gate.data(), l.w_down, T);
        ops::add_inplace(x.data(), tmp.data(), T * D);
    }

    cache.size_ = pos0 + T;   // only now do the new rows officially exist

    // 4. Final norm and output head -> logits [n_out, V].
    const size_t n_out = all_logits ? T : 1;
    ops::rmsnorm(xn.data(), x.data() + (T - n_out) * D, output_norm_, n_out, D, c.norm_eps);
    std::vector<float> logits(n_out * V);
    ops::matmul(logits.data(), xn.data(), output_, n_out);
    return logits;
}

// ----------------------------------------------------------------------------
// Generation
// ----------------------------------------------------------------------------

std::vector<int32_t> LlamaModel::generate(std::vector<int32_t> tokens, int n_new, Sampler& sampler,
                                          const std::function<bool(int32_t)>& on_token, GenerateStats* stats,
                                          bool use_cache) const {
    const size_t ctx = cfg_.context_len;
    if (tokens.empty()) throw std::runtime_error("generate: empty prompt");
    if (tokens.size() > ctx) throw std::runtime_error("prompt longer than the model's context length");
    if (n_new <= 0) {
        if (stats) *stats = {};
        return tokens;
    }
    // The last new token is never fed back, hence the -1.
    const size_t capacity = std::min(ctx, tokens.size() + (size_t)n_new - 1);

    if (use_cache) {
        Session session(*this, capacity);
        const std::vector<int32_t> out = session.generate(tokens, n_new, sampler, on_token, stats);
        tokens.insert(tokens.end(), out.begin(), out.end());
        return tokens;
    }

    // Without a cache: start over from the first token at every step.
    using Clock = std::chrono::steady_clock;
    GenerateStats st;
    st.n_prompt = tokens.size();
    KVCache cache(cfg_, capacity);
    for (;;) {
        cache.truncate(0);
        const auto t0 = Clock::now();
        const std::vector<float> logits = forward_cached(tokens, cache, false);
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        if (st.n_generated == 0) st.prefill_ms = ms;
        else { st.decode_ms += ms; ++st.n_decode_calls; }

        const int32_t next = sampler.sample(logits.data(), logits.size(), tokens);
        tokens.push_back(next);
        ++st.n_generated;
        if ((on_token && !on_token(next)) || tokens.size() > capacity) break;
    }
    if (stats) *stats = st;
    return tokens;
}

}  // namespace wisteria
