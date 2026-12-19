#include "models.h"

// MuseGlimmer vision encoder: 50-layer ViT with 2D RoPE, sparse block-diagonal
// window attention (every 4th + last layer global), pixel-shuffle downsample, then
// adapter MLP + LLM's vision_projection.
//
// Several quantities are precomputed on host and fed as named graph inputs (filled in
// clip.cpp set_input, PROJECTOR_TYPE_MUSE_GLIMMER branch):
//   muse_glimmer_pos_w/_h [n_tok] i32         : 1-indexed RoPE positions (sparse-permuted order)
//   muse_glimmer_sp_perm  [n_tok] i32         : window grouping permutation (applied after ln_pre)
//   muse_glimmer_inv_perm [n_tok] i32         : inverse of sp_perm (applied after blocks)
//   muse_glimmer_ds_perm  [n_tok] i32         : pixel-shuffle gather (original order)
//   attn_mask             [n_tok, n_tok] f32 (f16 with flash attn) : block-diagonal window mask (sparse layers)
ggml_cgraph * clip_graph_muse_glimmer::build() {
    GGML_ASSERT(n_batch == 1 || n_batch == 2);
    const int ds = hparams.n_merge;              // downsample factor (2)
    const int sf = hparams.muse_glimmer_sparse_factor;   // 4
    const int pf = img_batch->is_video ? hparams.video_pool_factor : 1;
    GGML_ASSERT(n_patches_x % (ds * pf) == 0 && n_patches_y % (ds * pf) == 0);
    const int n_tok     = n_patches;
    const int n_pooled  = n_patches / (pf * pf);
    const int n_out     = n_pooled / (ds * ds);
    const float rope_base = hparams.rope_theta;  // 10000

    auto inp_i32 = [&](const char * name, int64_t n) {
        ggml_tensor * t = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n);
        ggml_set_name(t, name);
        ggml_set_input(t);
        return t;
    };

    ggml_tensor * pos_w    = inp_i32("muse_glimmer_pos_w",    n_tok);
    ggml_tensor * pos_h    = inp_i32("muse_glimmer_pos_h",    n_tok);
    ggml_tensor * sp_perm  = inp_i32("muse_glimmer_sp_perm",  n_tok);
    ggml_tensor * inv_perm = inp_i32("muse_glimmer_inv_perm", n_tok);
    ggml_tensor * ds_perm  = inp_i32("muse_glimmer_ds_perm",  n_pooled);

    ggml_tensor * sp_mask = build_inp_attn_mask(n_tok, n_tok);

    const int n_per_side = (int) std::sqrt(model.position_embeddings->ne[1]);
    const bool swap_pos_wh = model.proj_type == PROJECTOR_TYPE_MUSE_GLIMMER;
    const int pos_w_out = swap_pos_wh ? n_patches_y : n_patches_x;
    const int pos_h_out = swap_pos_wh ? n_patches_x : n_patches_y;
    ggml_tensor * pos_embd = ggml_reshape_3d(ctx0, model.position_embeddings, n_embd, n_per_side, n_per_side);
    pos_embd = ggml_permute(ctx0, pos_embd, 2, 0, 1, 3);
    pos_embd = ggml_interpolate(ctx0, pos_embd, pos_w_out, pos_h_out, n_embd, 1, GGML_SCALE_MODE_BILINEAR);
    pos_embd = ggml_permute(ctx0, pos_embd, 1, 2, 0, 3);
    pos_embd = ggml_cont_2d(ctx0, pos_embd, n_embd, n_tok);

    ggml_tensor * x = nullptr;
    if (model.patch_embeddings_1 != nullptr) {
        x = build_inp_with_temporal_merge();
    } else if (n_batch == 2) {
        ggml_tensor * inp_raw = build_inp_raw();
        const size_t nb1 = inp_raw->nb[1];
        const size_t nb2 = inp_raw->nb[2];
        ggml_tensor * inp_0 = ggml_view_3d(ctx0, inp_raw, img.nx(), img.ny(), 3, nb1, nb2, 0);
        ggml_tensor * inp_1 = ggml_view_3d(ctx0, inp_raw, img.nx(), img.ny(), 3, nb1, nb2, nb2 * 3);
        ggml_tensor * inp_avg = ggml_scale(ctx0, ggml_add(ctx0, inp_0, inp_1), 0.5f);
        x = ggml_conv_2d(ctx0, model.patch_embeddings_0, inp_avg, patch_size, patch_size, 0, 0, 1, 1);
    }
    if (x != nullptr) {
        x = ggml_reshape_2d(ctx0, x, n_tok, n_embd);
        x = ggml_cont(ctx0, ggml_transpose(ctx0, x));
    } else {
        x = build_inp();
    }
    x = ggml_add(ctx0, x, pos_embd);
    cb(x, "after_posemb", -1);

    // group patches into pgrid x pgrid windows (sparse attention order)
    x = ggml_get_rows(ctx0, x, sp_perm);
    cb(x, "after_sp_perm", -1);

    // per-layer mask: sparse layers get sp_mask, global layers (every sf-th and last) get none
    std::vector<ggml_tensor *> attn_mask_layers(n_layer);
    for (int il = 0; il < n_layer; ++il) {
        const bool is_global = (il == n_layer - 1) || ((il + 1) % sf == 0);
        attn_mask_layers[il] = is_global ? nullptr : sp_mask;
    }

    // 2D RoPE: first half of head_dim uses width pos, second half uses height pos
    auto add_pos = [&](ggml_tensor * cur, const clip_layer &) {
        return build_rope_2d(ctx0, cur, pos_w, pos_h, rope_base, false);
    };

    build_vit_opts opts;
    opts.attn_mask_layers = std::move(attn_mask_layers);

    // pre_ln, per-layer transformer, post_ln (all inside build_vit); reference uses exact (erf) GELU
    x = build_vit(x, n_tok, NORM_TYPE_NORMAL, FFN_GELU_ERF, nullptr, add_pos, opts);

    // un-permute back to original grid order
    x = ggml_get_rows(ctx0, x, inv_perm);
    cb(x, "after_inv_perm", -1);

    if (pf > 1) {
        x = ggml_reshape_3d(ctx0, x, n_embd, n_patches_x, n_patches_y);
        x = ggml_cont(ctx0, ggml_permute(ctx0, x, 2, 0, 1, 3));
        x = ggml_pool_2d(ctx0, x, GGML_OP_POOL_AVG, pf, pf, pf, pf, 0, 0);
        x = ggml_permute(ctx0, x, 1, 2, 0, 3);
        x = ggml_cont_2d(ctx0, x, n_embd, n_pooled);
        cb(x, "after_video_pool", -1);
    }

    // pixel-shuffle downsample: gather f*f spatial neighbors then concat channel-outer.
    // out[c*(ds*ds)+s, o] = x[ds_perm gathered][o*(ds*ds)+s, c]
    x = ggml_get_rows(ctx0, x, ds_perm);                 // [n_embd, n_tok], grouped
    x = ggml_reshape_3d(ctx0, x, n_embd, ds * ds, n_out);// [c, s, o]
    x = ggml_permute(ctx0, x, 1, 0, 2, 3);               // [s, c, o]
    x = ggml_cont(ctx0, x);
    x = ggml_reshape_2d(ctx0, x, n_embd * ds * ds, n_out); // [6144, n_out]
    cb(x, "encoder_out", -1);

    // adapter (6144->4096->4096, exact GELU each) + LLM vision_projection (4096->6656)
    x = build_mm(model.mm_0_w, x);
    x = ggml_gelu_erf(ctx0, x);
    x = build_mm(model.mm_1_w, x);
    x = ggml_gelu_erf(ctx0, x);
    x = build_mm(model.mm_2_w, x);                       // [6656, n_out]
    cb(x, "projected", -1);

    ggml_build_forward_expand(gf, x);
    if (model.proj_type == PROJECTOR_TYPE_MUSE_GLIMMER_1_5) {
        const char * blas = getenv("GLIM_BLAS");
        const char * picture = getenv("GLIM_PICTURE");
        // the vision tower's wide fills are an experiment and only run on request (GLIM_PICTURE=1): on gfx1151 they gave
        // wrong picture embeddings (the text model then answered with garbage). The text model's read-in is not affected
        const bool wide = (!blas || atoi(blas)) && picture && atoi(picture);
        for (int index = 0; index < ggml_graph_n_nodes(gf); ++index) {
            auto * node = ggml_graph_node(gf, index);
            if (wide && node->op == GGML_OP_MUL_MAT &&
                    (node->src[0]->type == GGML_TYPE_Q4_1 || node->src[0]->type == GGML_TYPE_Q8_0 || node->src[0]->type == GGML_TYPE_BF16) &&
                    (node->ne[1] == 4000 || node->ne[1] == 1000 || (picture && (node->ne[1] == 512 || node->ne[1] == 2048)))) {
                ggml_set_name(node, "glim.visual");
            } else if (node->op == GGML_OP_FLASH_ATTN_EXT && node->src[3] == sp_mask) {
                ggml_set_name(node, "glim.window");
            } else if (node->op == GGML_OP_MUL_MAT && (node->src[0]->type == GGML_TYPE_Q4_1 || node->src[0]->type == GGML_TYPE_Q8_0)) {
                ggml_set_name(node, "glim.picture");
            }
        }
    }
    return gf;
}
