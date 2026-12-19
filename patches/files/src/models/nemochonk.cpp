#include "models.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"

// Mistral 5 NemoChonk: three static residual streams, gated DeltaProduct (GDP) mixers, sparse MQA mixers with a
// DSA lightning indexer, latent MoE FFNs whose routed experts read the residual at the start of the block, dense FFNs

void llama_model_nemochonk::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,  hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_EPS,      hparams.f_norm_eps);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    ml.get_key(LLM_KV_SSM_CONV_KERNEL,              hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,               hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,               hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK,           hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,              hparams.ssm_n_group);
    ml.get_key(LLM_KV_SSM_DECAY_MIN,                hparams.ssm_decay_min, false);
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,       hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_MOE_LATENT_SIZE,              hparams.moe_latent_size);
    ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,          hparams.n_expert_shared);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,         hparams.expert_weights_scale);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,          hparams.expert_weights_norm);
    ml.get_key(LLM_KV_EXPERT_GATING_FUNC,           hparams.expert_gating_func);
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);

    // three delta-rule updates per token and a tanh clamp of 16 in the squared ReLU: the converter checks both
    hparams.ssm_householder_count = 3;
    hparams.relu_clamp            = 16.0f;

    std::string bias;
    ml.get_key(LLM_KV_ROUTER_BIAS_SPACE, bias);
    if (bias != "score" && bias != "logit") {
        throw std::runtime_error("unsupported NemoChonk router bias space: " + bias);
    }
    hparams.router_bias_on_logits = bias == "logit";

    // the graph pads the 64-wide values to the 128-wide keys
    if (hparams.ssm_d_state != 128 || hparams.ssm_dt_rank != hparams.ssm_n_group ||
        hparams.ssm_n_group == 0 || hparams.ssm_d_inner != 64*hparams.ssm_n_group ||
        hparams.ssm_d_conv != 4 || hparams.dsv4_hc_mult != 3 ||
        hparams.expert_gating_func != LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID ||
        hparams.n_expert_shared != 1 || hparams.indexer_top_k == 0 ||
        hparams.indexer_n_head == 0 || hparams.indexer_head_size == 0) {
        throw std::runtime_error("unsupported NemoChonk configuration");
    }
    if (hparams.n_head() == 0 || hparams.n_embd_head_k() == 0 || hparams.n_embd_head_k() != hparams.n_embd_head_v()) {
        throw std::runtime_error("invalid NemoChonk attention dimensions");
    }
    if (hparams.n_layer_nextn > 1 || hparams.n_layer() == 0) {
        throw std::runtime_error("invalid NemoChonk layer count");
    }
    for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
        // GDP layers have no KV heads
        hparams.is_recr_impl[i] = hparams.n_head_kv(i) == 0;
        if (i >= hparams.n_layer() && (hparams.is_recr(i) || !hparams.n_ff_exp(i) || hparams.n_ff(i))) {
            throw std::runtime_error("expected a NemoChonk MTP layer with attention and MoE");
        }
        if (!hparams.is_recr(i) && (hparams.n_head_kv(i) != 1 || hparams.n_head(i) != hparams.n_head())) {
            throw std::runtime_error(format("invalid NemoChonk attention head counts in layer %u", i));
        }
        if (hparams.n_ff(i) && hparams.n_ff_exp(i)) {
            throw std::runtime_error(format("NemoChonk layer %u has both a dense and an expert FFN", i));
        }
        if (hparams.n_ff_exp(i) && (hparams.moe_latent_size == 0 || hparams.n_expert_used(i) == 0 ||
                hparams.n_expert_used(i) > hparams.n_expert)) {
            throw std::runtime_error(format("invalid NemoChonk expert configuration in layer %u", i));
        }
    }

    type = LLM_TYPE_UNKNOWN;
}

void llama_model_nemochonk::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int64_t n_stream = hparams.dsv4_hc_mult;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);
    output   = create_tensor(tn(LLM_TENSOR_OUTPUT,     "weight"), {n_embd, n_vocab}, 0);

    // a file with the MTP layer alone holds no trunk, and is loaded as a draft model
    const auto nf = nextn_flags(ml);
    if (nf.trunk && !ml.load_mtp) {
        throw std::runtime_error("this NemoChonk file holds the MTP head only: load it as a draft model");
    }
    if (!nf.trunk) {
        output_norm  = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM,  "weight"), {n_embd},   0);
        hc_head_read = create_tensor(tn(LLM_TENSOR_HC_HEAD_READ, "weight"), {n_stream}, 0);
    }

    for (int i = nf.trunk ? n_layer : 0; i < n_layer_all; ++i) {
        auto & l = layers[i];
        const bool mtp   = i >= n_layer;
        const int  flags = mtp ? nf.mtp : 0;

        l.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, flags);
        if (mtp) {
            l.nextn.eh_proj          = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,          "weight", i), {2*n_embd, n_embd}, flags);
            l.nextn.enorm            = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,            "weight", i), {n_embd}, flags);
            l.nextn.hnorm            = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,            "weight", i), {n_embd}, flags);
            l.nextn.shared_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_NORM, "weight", i), {n_embd}, flags);
        } else {
            l.hc_attn_read  = create_tensor(tn(LLM_TENSOR_HC_ATTN_READ,  "weight", i), {n_stream}, 0);
            l.hc_attn_write = create_tensor(tn(LLM_TENSOR_HC_ATTN_WRITE, "weight", i), {n_stream}, 0);
            l.hc_attn_mix   = create_tensor(tn(LLM_TENSOR_HC_ATTN_MIX,   "weight", i), {n_stream, n_stream}, 0);
        }

        if (hparams.is_recr(i)) {
            const int64_t h = hparams.ssm_n_group;
            const int64_t d = hparams.ssm_d_state*h; // q width, and the width of one update's keys
            const int64_t v = hparams.ssm_d_inner;   // width of one update's values
            const int64_t r = hparams.ssm_householder_count;
            const int64_t k = hparams.ssm_d_conv;

            l.wq         = create_tensor(tn(LLM_TENSOR_ATTN_Q,       "weight", i), {n_embd, d}, 0);
            l.wk         = create_tensor(tn(LLM_TENSOR_ATTN_K,       "weight", i), {n_embd, d*r}, 0);
            l.wv         = create_tensor(tn(LLM_TENSOR_ATTN_V,       "weight", i), {n_embd, v*r}, 0);
            l.wo         = create_tensor(tn(LLM_TENSOR_ATTN_OUT,     "weight", i), {v, n_embd}, 0);
            l.wqkv_gate  = create_tensor(tn(LLM_TENSOR_ATTN_GATE,    "weight", i), {n_embd, v}, 0);
            l.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D,   "weight", i), {k, d + r*(d + v)}, 0);
            l.ssm_alpha  = create_tensor(tn(LLM_TENSOR_SSM_ALPHA,    "weight", i), {n_embd, h}, 0);
            l.ssm_beta   = create_tensor(tn(LLM_TENSOR_SSM_BETA,     "weight", i), {n_embd, h*r}, 0);
            l.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN, "weight", i), {h}, 0);
            l.ssm_dt     = create_tensor(tn(LLM_TENSOR_SSM_DT,       "bias",   i), {h}, 0);
            l.ssm_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM,     "weight", i), {v}, 0);
        } else {
            const int64_t h = hparams.indexer_n_head;
            const int64_t d = hparams.indexer_head_size;

            l.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q,   "weight", i), {n_embd, n_embd_head_k*n_head}, flags);
            l.wk = create_tensor(tn(LLM_TENSOR_ATTN_K,   "weight", i), {n_embd, hparams.n_embd_k_gqa(i)}, flags);
            l.wv = create_tensor(tn(LLM_TENSOR_ATTN_V,   "weight", i), {n_embd, hparams.n_embd_v_gqa(i)}, flags);
            l.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head_v*n_head, n_embd}, flags);

            l.indexer_q_norm   = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM,   "weight", i), {n_embd}, flags);
            l.indexer_q_norm_b = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM,   "bias",   i), {n_embd}, flags);
            l.indexer_k_norm   = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,   "weight", i), {d}, flags);
            l.indexer_k_norm_b = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,   "bias",   i), {d}, flags);
            l.indexer_attn_q_b = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_Q_B, "weight", i), {n_embd, d*h}, flags);
            l.indexer_attn_k   = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_K,   "weight", i), {n_embd, d}, flags);
            l.indexer_proj     = create_tensor(tn(LLM_TENSOR_INDEXER_PROJ,     "weight", i), {n_embd, h}, flags);
        }

        if (!hparams.n_ff(i) && !hparams.n_ff_exp(i)) {
            continue;
        }

        l.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), {n_embd}, flags);
        if (!mtp) {
            l.hc_ffn_read  = create_tensor(tn(LLM_TENSOR_HC_FFN_READ,  "weight", i), {n_stream}, 0);
            l.hc_ffn_write = create_tensor(tn(LLM_TENSOR_HC_FFN_WRITE, "weight", i), {n_stream}, 0);
            l.hc_ffn_mix   = create_tensor(tn(LLM_TENSOR_HC_FFN_MIX,   "weight", i), {n_stream, n_stream}, 0);
        }

        if (!hparams.n_ff_exp(i)) {
            l.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, hparams.n_ff(i)}, 0);
            l.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {hparams.n_ff(i), n_embd}, 0);
        } else {
            const int64_t d = hparams.moe_latent_size;
            const int64_t f = hparams.n_ff_exp(i);

            if (!mtp) {
                l.hc_moe_read = create_tensor(tn(LLM_TENSOR_HC_MOE_READ, "weight", i), {n_stream}, 0);
            }
            l.ffn_pre_exp_norm = create_tensor(tn(LLM_TENSOR_FFN_PRE_EXP_NORM, "weight", i), {n_embd}, mtp ? flags | TENSOR_NOT_REQUIRED : 0);
            l.ffn_gate_inp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,     "weight", i), {n_embd, n_expert}, flags);
            l.ffn_exp_probs_b  = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B,  "bias",   i), {n_expert}, flags);
            l.ffn_latent_down  = create_tensor(tn(LLM_TENSOR_FFN_LATENT_DOWN,  "weight", i), {n_embd, d}, flags);
            l.ffn_latent_up    = create_tensor(tn(LLM_TENSOR_FFN_LATENT_UP,    "weight", i), {d, n_embd}, flags);
            l.ffn_routed_norm  = create_tensor(tn(LLM_TENSOR_FFN_ROUTED_NORM,  "weight", i), {d}, flags);
            l.ffn_up_exps      = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,      "weight", i), {d, f, n_expert}, flags);
            l.ffn_down_exps    = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS,    "weight", i), {f, d, n_expert}, flags);
            l.ffn_up_shexp     = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,     "weight", i), {n_embd, f}, flags);
            l.ffn_down_shexp   = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,   "weight", i), {f, n_embd}, flags);
        }
    }
}

std::unique_ptr<llm_graph_context> llama_model_nemochonk::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(*this, params);
}

// the indexer cache's cells for this ubatch's keys
class llm_graph_input_nemochonk_idx : public llm_graph_input_i {
public:
    llm_graph_input_nemochonk_idx(const llama_memory_hybrid_idx_context * mctx, bool sparse) : mctx(mctx), sparse(sparse) {}
    virtual ~llm_graph_input_nemochonk_idx() = default;

    void set_input(const llama_ubatch * ubatch) override {
        mctx->get_idx()->set_input_k_idxs(k_idxs, ubatch);
    }

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx);
        // the graph attends densely up to top_k cells and through the selection beyond
        const bool sparse_now = mctx->get_idx()->get_n_kv() > top_k;
        return k_idxs->ne[0] == params.ubatch.n_tokens && sparse_now == sparse;
    }

    ggml_tensor * k_idxs = nullptr; // I32 [n_tokens]
    uint32_t top_k = 0;

    const llama_memory_hybrid_idx_context * mctx;
    const bool sparse;
};

llama_model_nemochonk::graph::graph(const llama_model & model, const llm_graph_params & params) :
    llm_build_delta_net_base(params), model(model) {
    const bool draft = params.gtype == LLM_GRAPH_TYPE_DECODER_MTP;
    if (!draft && (!model.output_norm || !model.hc_head_read)) {
        throw std::runtime_error("this NemoChonk file has no trunk");
    }

    auto * inp = build_inp_mem_hybrid();
    auto * ids = build_inp_out_ids();

    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx);
    const auto * mctx_idx = mctx_hyb->get_idx();
    GGML_ASSERT(mctx_idx != nullptr && "NemoChonk needs the indexer cache");
    GGML_ASSERT(mctx_idx->get_n_kv() == mctx_hyb->get_attn()->get_n_kv() &&
            mctx_idx->get_kv_off() == mctx_hyb->get_attn()->get_kv_off() &&
            "the indexer cache must track the attention cache cell for cell");
    {
        auto idx = std::make_unique<llm_graph_input_nemochonk_idx>(mctx_hyb, mctx_idx->get_n_kv() > hparams.indexer_top_k);
        idx->k_idxs = mctx_idx->build_input_k_idxs(ctx0, ubatch);
        idx->top_k  = hparams.indexer_top_k;
        idx_k_idxs  = idx->k_idxs;
        res->add_input(std::move(idx));
    }

    static const bool store_only = !getenv("LLAMA_MTP_STORE_ONLY") || atoi(getenv("LLAMA_MTP_STORE_ONLY")) != 0;
    auto * hidden = draft ? build_mtp(inp, store_only && n_outputs == 0 && crop_before_nextn(ids)) : build_trunk(inp);
    if (crop_before_nextn(ids)) {
        hidden = ggml_get_rows(ctx0, hidden, ids);
    }
    res->t_h_nextn = hidden;
    if (crop_after_nextn(ids)) {
        hidden = ggml_get_rows(ctx0, hidden, ids);
    }
    cb(hidden, "result_norm", -1);
    res->t_embd = hidden;
    res->t_logits = build_lora_mm(model.output, hidden);
    cb(res->t_logits, "result_output", -1);
    ggml_build_forward_expand(gf, res->t_logits);
}

ggml_tensor * llama_model_nemochonk::graph::build_trunk(llm_graph_input_mem_hybrid * inp) {
    const int64_t n_stream = hparams.dsv4_hc_mult;

    // the residual is n_stream copies of the embedding. By default it is laid out [n_embd, n_stream, n_tokens] and
    // read and written by the hyper-connection ops (one pass over the streams each, fused kernels where the backend
    // has them); NEMO_STREAMS_GEMM=1 keeps the [n_stream, n_embd*n_tokens] layout with the reads, writes and
    // retentions as K = 3 / K = 1 matrix products
    static const bool streams_gemm = getenv("NEMO_STREAMS_GEMM") && atoi(getenv("NEMO_STREAMS_GEMM")) != 0;
    // NEMO_HC_UNFUSED=1: the same layout through plain views, multiplies and adds instead of the hyper-connection ops
    static const bool hc_unfused = getenv("NEMO_HC_UNFUSED") && atoi(getenv("NEMO_HC_UNFUSED")) != 0;
    const bool hc_pre  = cparams.fused_dsv4_hc_pre  && !hc_unfused;
    const bool hc_post = cparams.fused_dsv4_hc_post && !hc_unfused;
    static const bool direct = !getenv("NEMO_HC_DIRECT") || atoi(getenv("NEMO_HC_DIRECT")) != 0;
    static const bool broadcast = !getenv("NEMO_HC_BATCH") || atoi(getenv("NEMO_HC_BATCH")) != 0;
    const bool direct_weights = direct && n_tokens == 1;
    const bool broadcast_weights = broadcast && n_tokens > 1 && n_tokens <= 4 && !streams_gemm;
    auto static_weights = [&](int il) {
        if (!broadcast_weights) {
            return false;
        }
        auto * dev = model.dev_layer(il);
        return dev && (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU ||
                strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)), "ROCm") == 0);
    };
    auto weights_view = [&](ggml_tensor * w) {
        // A read-only broadcast with zero token stride, backed by a single weight vector.
        auto * view = ggml_view_2d(ctx0, w, n_stream, 1, 0, 0);
        view->ne[1] = n_tokens;
        return view;
    };
    ggml_tensor * x = build_inp_embd(model.tok_embd);
    ggml_tensor * streams = streams_gemm ?
        ggml_repeat_4d(ctx0, ggml_reshape_2d(ctx0, x, 1, n_embd*n_tokens), n_stream, n_embd*n_tokens, 1, 1) :
        ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, x, n_embd, 1, n_tokens), n_embd, n_stream, n_tokens, 1);

    // the static per-stream weights, the same for every token
    auto per_token = [&](ggml_tensor * w, int64_t n0, int64_t n1) {
        return ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, w, n0, n1, 1), n0, n1, n_tokens, 1);
    };

    // x = norm(sum_s read[s]*stream[s])
    auto read = [&](ggml_tensor * weights, ggml_tensor * norm, int il) {
        ggml_tensor * sum = nullptr;
        if (streams_gemm) {
            sum = ggml_reshape_2d(ctx0, ggml_mul_mat(ctx0, weights, streams), n_embd, n_tokens);
        } else {
            ggml_tensor * w = direct_weights && hc_pre ? weights :
                hc_pre && static_weights(il) ? weights_view(weights) :
                ggml_reshape_2d(ctx0, per_token(weights, n_stream, 1), n_stream, n_tokens);
            if (hc_pre) {
                sum = ggml_dsv4_hc_pre(ctx0, streams, w);
                res->add_fused_node({LLM_FUSED_OP_DSV4_HC_PRE, sum, std::max(il, 0)});
            } else {
                for (int64_t s = 0; s < n_stream; ++s) {
                    ggml_tensor * xs = ggml_view_2d(ctx0, streams, n_embd, n_tokens, streams->nb[2], s*streams->nb[1]);
                    ggml_tensor * ws = ggml_view_2d(ctx0, w, 1, n_tokens, w->nb[1], s*w->nb[0]);
                    ggml_tensor * cur = ggml_mul(ctx0, xs, ws);
                    sum = sum ? ggml_add(ctx0, sum, cur) : cur;
                }
            }
        }
        return build_norm(sum, norm, nullptr, LLM_NORM_RMS, il);
    };
    // stream[s] = retention[s]*stream[s] + write[s]*update (mix is diag(retention))
    auto write = [&](ggml_tensor * mix, ggml_tensor * weights, ggml_tensor * update, int il) {
        if (streams_gemm) {
            ggml_tensor * w = ggml_reshape_2d(ctx0, weights, 1, n_stream);
            ggml_tensor * u = ggml_reshape_2d(ctx0, update, 1, n_embd*n_tokens);
            streams = ggml_add(ctx0, ggml_mul_mat(ctx0, mix, streams), ggml_mul_mat(ctx0, w, u));
            return;
        }
        // mix[src, dst] (rows of the 3x3 matrix are the sources) -> comb[dst, src] as the hyper-connection ops take it
        const bool batched = hc_post && static_weights(il);
        ggml_tensor * post = direct_weights && hc_post ? weights : batched ? weights_view(weights) :
            ggml_reshape_2d(ctx0, per_token(weights, n_stream, 1), n_stream, n_tokens);
        ggml_tensor * comb;
        if (batched) {
            comb = ggml_view_3d(ctx0, mix, n_stream, n_stream, 1, mix->nb[0], 0, 0);
            comb->nb[0] = mix->nb[1];
            comb->ne[2] = n_tokens;
        } else {
            comb = ggml_transpose(ctx0, mix);
            if (!direct_weights || !hc_post) {
                comb = per_token(ggml_cont(ctx0, comb), n_stream, n_stream);
            }
        }
        if (hc_post) {
            streams = ggml_dsv4_hc_post(ctx0, update, streams, post, comb);
            res->add_fused_node({LLM_FUSED_OP_DSV4_HC_POST, streams, il});
            return;
        }
        ggml_tensor * out = nullptr;
        for (int64_t dst = 0; dst < n_stream; ++dst) {
            ggml_tensor * cur = ggml_mul(ctx0, update, ggml_view_2d(ctx0, post, 1, n_tokens, post->nb[1], dst*post->nb[0]));
            for (int64_t src = 0; src < n_stream; ++src) {
                ggml_tensor * rs = ggml_view_2d(ctx0, streams, n_embd, n_tokens, streams->nb[2], src*streams->nb[1]);
                ggml_tensor * cs = ggml_view_2d(ctx0, comb, 1, n_tokens, comb->nb[2], dst*comb->nb[0] + src*comb->nb[1]);
                cur = ggml_add(ctx0, cur, ggml_mul(ctx0, rs, cs));
            }
            cur = ggml_reshape_3d(ctx0, cur, n_embd, 1, n_tokens);
            out = out ? ggml_concat(ctx0, out, cur, 1) : cur;
        }
        streams = out;
    };

    for (int il = 0; il < n_layer; ++il) {
        const auto & l = model.layers[il];

        ggml_tensor * cur = read(l.hc_attn_read, l.attn_norm, il);
        cb(cur, "attn_norm", il);
        // the routed experts read the residual at the start of the block
        ggml_tensor * shortcut = l.hc_moe_read ? read(l.hc_moe_read, l.ffn_pre_exp_norm, il) : nullptr;
        if (shortcut) {
            cb(shortcut, "moe_shortcut", il);
        }

        if (hparams.is_recr(il)) {
            cur = build_gdp(inp->get_recr(), cur, il);
        } else {
            cur = build_mqa(inp, cur, il);
        }
        cb(cur, "mixer_out", il);
        write(l.hc_attn_mix, l.hc_attn_write, cur, il);

        if (l.ffn_norm) {
            cur = read(l.hc_ffn_read, l.ffn_norm, il);
            cb(cur, "ffn_norm", il);
            if (shortcut) {
                cur = build_moe(cur, shortcut, il);
            } else {
                cur = build_ffn(cur,
                        l.ffn_up,   nullptr, nullptr,
                        nullptr,    nullptr, nullptr,
                        l.ffn_down, nullptr, nullptr,
                        nullptr,
                        LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
            }
            cb(cur, "ffn_out", il);
            write(l.hc_ffn_mix, l.hc_ffn_write, cur, il);
        }
        cb(streams, "l_out", il);
    }

    x = read(model.hc_head_read, model.output_norm, n_layer - 1);
    cb(x, "result_norm_in", -1);
    return x;
}

ggml_tensor * llama_model_nemochonk::graph::build_mtp(llm_graph_input_mem_hybrid * inp, bool store_only) {
    const int il = hparams.n_layer();
    const auto & layer = model.layers[il];
    ggml_build_forward_expand(gf, inp->get_recr()->s_copy);

    ASSERT_EMBD_OR_TOKEN(ubatch);
    auto input = std::make_unique<llm_graph_input_embd_h>(n_embd, n_embd);
    input->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    input->embd   = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_tokens);
    input->h      = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_tokens);
    ggml_set_input(input->tokens);
    ggml_set_input(input->embd);
    ggml_set_input(input->h);
    ggml_set_name(input->h, "mtp_h_input");
    auto * token = ubatch.token ? ggml_get_rows(ctx0, model.tok_embd, input->tokens) : input->embd;
    auto * hidden = input->h;
    res->add_input(std::move(input));

    token  = build_norm(token,  layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    hidden = build_norm(hidden, layer.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    auto * projected = build_lora_mm(layer.nextn.eh_proj, ggml_concat(ctx0, token, hidden, 0), layer.nextn.eh_proj_s);
    auto * cur = build_norm(projected, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
    auto * attn = build_mqa(inp, cur, il, store_only);
    if (store_only) {
        return projected;
    }
    auto * residual = ggml_add(ctx0, projected, attn);
    cur = build_norm(residual, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
    auto * shortcut = layer.ffn_pre_exp_norm ? build_norm(projected, layer.ffn_pre_exp_norm, nullptr, LLM_NORM_RMS, il) : cur;
    cur = ggml_add(ctx0, residual, build_moe(cur, shortcut, il));
    return build_norm(cur, layer.nextn.shared_head_norm, nullptr, LLM_NORM_RMS, il);
}

ggml_tensor * llama_model_nemochonk::graph::build_mqa(llm_graph_input_mem_hybrid * inp, ggml_tensor * x, int il, bool store_only) {
    const auto & l = model.layers[il];

    ggml_tensor * q = store_only ? nullptr : ggml_reshape_3d(ctx0, build_lora_mm(l.wq, x), n_embd_head_k, n_head, n_tokens);
    ggml_tensor * k = ggml_reshape_3d(ctx0, build_lora_mm(l.wk, x), n_embd_head_k, hparams.n_head_kv(il), n_tokens);
    ggml_tensor * v = ggml_reshape_3d(ctx0, build_lora_mm(l.wv, x), n_embd_head_v, hparams.n_head_kv(il), n_tokens);

    // no positions anywhere: NoPE attention over the cells the indexer selects
    ggml_tensor * mask = build_indexer_mask(inp, x, il, store_only);
    if (store_only) {
        build_mtp_store_kv(inp->get_attn(), k, v, il);
        return nullptr;
    }

    return build_attn(inp->get_attn(), l.wo, nullptr, nullptr, q, k, v, nullptr, nullptr, nullptr,
            1.0f/sqrtf(float(n_embd_head_k)), il, mask);
}

ggml_tensor * llama_model_nemochonk::graph::build_indexer_mask(llm_graph_input_mem_hybrid * inp, ggml_tensor * x, int il, bool store_only) {
    const auto & l = model.layers[il];
    const auto * mctx_idx = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx)->get_idx();
    const auto * attn = inp->get_attn();

    const int64_t dim   = hparams.indexer_head_size;
    const int64_t heads = hparams.indexer_n_head;

    // one key per token, LayerNorm with bias, cached for every later query
    ggml_tensor * k = build_lora_mm(l.indexer_attn_k, x);
    k = build_norm(k, l.indexer_k_norm, l.indexer_k_norm_b, LLM_NORM, il);
    k = ggml_reshape_3d(ctx0, k, dim, 1, n_tokens);
    cb(k, "indexer_k", il);
    ggml_build_forward_expand(gf, mctx_idx->cpy_k(ctx0, k, idx_k_idxs, il));

    // while every cell fits in the selection, attention is dense
    if (store_only || mctx_idx->get_n_kv() <= hparams.indexer_top_k) {
        return nullptr;
    }

    ggml_tensor * keys = mctx_idx->get_k(ctx0, il); // [dim, 1, n_kv, n_stream]
    const int64_t n_stream_kv = keys->ne[3];
    const int64_t n_tok = n_tokens/n_stream_kv;

    ggml_tensor * q = build_norm(x, l.indexer_q_norm, l.indexer_q_norm_b, LLM_NORM, il);
    q = ggml_reshape_4d(ctx0, build_lora_mm(l.indexer_attn_q_b, q), dim, heads, n_tok, n_stream_kv);

    ggml_tensor * weights = ggml_scale(ctx0, build_lora_mm(l.indexer_proj, x), 1.0f/sqrtf(float(dim*heads)));
    weights = ggml_reshape_4d(ctx0, weights, heads, n_tok, 1, n_stream_kv);

    // score(t, s) = sum_h w_h(t) relu(q_h(t) . k(s)), plus the causal mask
    ggml_tensor * mask = attn->get_kq_mask();
    ggml_tensor * scores = ggml_lightning_indexer(ctx0, q, keys, weights,
            mask->type == GGML_TYPE_F16 ? mask : ggml_cast(ctx0, mask, GGML_TYPE_F16));
    cb(scores, "indexer_score", il);

    ggml_tensor * top_k = ggml_top_k(ctx0, scores, hparams.indexer_top_k);
    cb(top_k, "indexer_top_k", il);

    return build_top_k_mask(mask, top_k, "indexer_kq_mask", il);
}

ggml_tensor * llama_model_nemochonk::graph::build_gdp(llm_graph_input_rs * inp, ggml_tensor * x, int il) {
    const auto & l = model.layers[il];

    const int64_t h = hparams.ssm_n_group;
    const int64_t d = hparams.ssm_d_state;
    const int64_t v = hparams.ssm_d_inner/h;
    const int64_t r = hparams.ssm_householder_count;
    const int64_t t = ubatch.n_seq_tokens;
    const int64_t s = ubatch.n_seqs;
    const int64_t channels = h*(d + r*(d + v));

    GGML_ASSERT(ubatch.equal_seqs() && t*s == n_tokens);

    // q | k (update-major) | v (update-major), then one causal depthwise convolution and SiLU over all of them
    ggml_tensor * qkv = ggml_concat(ctx0, build_lora_mm(l.wq, x), build_lora_mm(l.wk, x), 0);
    qkv = ggml_concat(ctx0, qkv, build_lora_mm(l.wv, x), 0);
    qkv = ggml_reshape_3d(ctx0, qkv, channels, t, s);

    ggml_tensor * conv  = build_conv_state(inp, inp->mctx->get_r_l(il), qkv, hparams.ssm_d_conv, channels, il);
    ggml_tensor * mixed = ggml_silu(ctx0, ggml_ssm_conv(ctx0, conv, l.ssm_conv1d)); // [channels, t, s]
    cb(mixed, "gdp_conv", il);

    auto part = [&](int64_t offset, int64_t width, int64_t steps) {
        return ggml_view_4d(ctx0, mixed, width, h, steps, n_tokens,
                width*mixed->nb[0], width*h*mixed->nb[0], mixed->nb[1], offset*mixed->nb[0]);
    };
    ggml_tensor * q     = build_gdn_l2_norm(ctx0, part(0,   d, 1), 1e-6f); // [d, h, 1, n_tokens]
    ggml_tensor * k     = build_gdn_l2_norm(ctx0, part(h*d, d, r), 1e-6f); // [d, h, r, n_tokens]
    ggml_tensor * value = part(h*d*(1 + r), v, r);                       // [v, h, r, n_tokens]

    ggml_tensor * beta = ggml_sigmoid(ctx0, build_lora_mm(l.ssm_beta, x)); // [h*r, n_tokens], update-major
    ggml_tensor * g = ggml_softplus(ctx0, ggml_add(ctx0, build_lora_mm(l.ssm_alpha, x), l.ssm_dt));
    g = ggml_mul(ctx0, g, l.ssm_a); // ssm_a = -exp(A_log)
    if (hparams.ssm_decay_min < 0.0f) {
        g = ggml_clamp(ctx0, g, hparams.ssm_decay_min, 0.0f);
    }

    // each token becomes r steps of the gated delta rule: the decay on the first step, the read with q on the last
    q = ggml_pad_ext(ctx0, q, 0, 0, 0, 0, r - 1, 0, 0, 0);
    g = ggml_pad(ctx0, ggml_reshape_3d(ctx0, g, h, 1, n_tokens), 0, r - 1, 0, 0);

    // the delta-net kernels take a square state: zero values keep the padded state rows at zero
    value = ggml_pad(ctx0, value, d - v, 0, 0, 0);

    ggml_tensor * states = inp->mctx->get_s_l(il);
    ggml_tensor * state  = ggml_reshape_4d(ctx0, build_rs(inp, states, hparams.n_embd_s(), s), d, d, h, s);

    ggml_tensor * out = build_recurrent_attn(inp, states,
            ggml_reshape_4d(ctx0, q,     d, h, t*r, s),
            ggml_reshape_4d(ctx0, k,     d, h, t*r, s),
            ggml_reshape_4d(ctx0, value, d, h, t*r, s),
            ggml_reshape_4d(ctx0, g,     1, h, t*r, s),
            ggml_reshape_4d(ctx0, beta,  1, h, t*r, s), state, il, 0, r);

    // the output of each token's last step, without the padding
    out = ggml_view_3d(ctx0, out, v, h, n_tokens, out->nb[1], r*out->nb[2], (r - 1)*out->nb[2]);
    out = ggml_cont_2d(ctx0, out, v*h, n_tokens);
    cb(out, "gdp_out", il);

    // gate, then a per-head RMSNorm
    out = ggml_mul(ctx0, out, ggml_silu(ctx0, build_lora_mm(l.wqkv_gate, x)));
    out = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, out, v, h, n_tokens), hparams.f_norm_rms_eps);
    out = ggml_mul(ctx0, ggml_reshape_2d(ctx0, out, v*h, n_tokens), l.ssm_norm);

    return build_lora_mm(l.wo, out);
}

ggml_tensor * llama_model_nemochonk::graph::build_moe(ggml_tensor * x, ggml_tensor * shortcut, int il) {
    const auto & l = model.layers[il];

    // the router and the latent projection read the shortcut, the shared expert the FFN input
    ggml_tensor * logits = build_lora_mm(l.ffn_gate_inp, shortcut);
    cb(logits, "ffn_moe_logits", il);
    ggml_tensor * latent = build_lora_mm(l.ffn_latent_down, shortcut);

    latent = build_moe_ffn(latent,
            l.ffn_gate_inp,
            l.ffn_up_exps,
            nullptr,
            l.ffn_down_exps,
            l.ffn_exp_probs_b,
            hparams.n_expert, hparams.n_expert_used(il),
            LLM_FFN_RELU_SQR, hparams.expert_weights_norm,
            hparams.expert_weights_scale,
            (llama_expert_gating_func_type) hparams.expert_gating_func,
            il, logits);
    latent = build_norm(latent, l.ffn_routed_norm, nullptr, LLM_NORM_RMS, il);
    cb(latent, "ffn_moe_routed", il);

    ggml_tensor * shared = build_ffn(x,
            l.ffn_up_shexp,   nullptr, nullptr,
            nullptr,          nullptr, nullptr,
            l.ffn_down_shexp, nullptr, nullptr,
            nullptr,
            LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
    cb(shared, "ffn_shexp", il);

    return ggml_add(ctx0, shared, build_lora_mm(l.ffn_latent_up, latent));
}
