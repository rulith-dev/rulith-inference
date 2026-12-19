#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "llama.h"
#include "../src/llama-ext.h"
#include "mtmd.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#define REQUIRE(test) do { if (!(test)) { fprintf(stderr, "failed line %d: %s\n", __LINE__, #test); exit(1); } } while (0)

static ggml_backend_t device;
static bool checking;
static const char * filter;

struct fixture {
    ggml_context * ctx = ggml_init({2 << 20, nullptr, true});
    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 128, false);
    ggml_backend_buffer_t buffer = nullptr;
    std::vector<ggml_tensor *> inputs;

    ~fixture() {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
    }

    ggml_tensor * tensor(ggml_type type, int width, int rows, int heads = 1) {
        auto * input = ggml_new_tensor_3d(ctx, type, width, rows, heads);
        inputs.push_back(input);
        return input;
    }

    void allocate() {
        buffer = ggml_backend_alloc_ctx_tensors(ctx, device);
        REQUIRE(buffer);
        uint32_t state = 761;
        for (auto * input : inputs) {
            const int width = input->ne[0];
            const int rows = std::min<int64_t>(ggml_nrows(input), 256);
            std::vector<float> data(size_t(width)*rows);
            for (float & value : data) {
                state = state*1664525u + 1013904223u;
                value = (int(state >> 16) - 32768) / 262144.0f;
            }
            std::vector<uint8_t> bytes(ggml_row_size(input->type, width)*rows);
            REQUIRE(ggml_quantize_chunk(input->type, data.data(), bytes.data(), 0, rows, width, nullptr) == bytes.size());
            for (size_t offset = 0; offset < ggml_nbytes(input); offset += bytes.size()) {
                ggml_backend_tensor_set(input, bytes.data(), offset, std::min(bytes.size(), ggml_nbytes(input) - offset));
            }
        }
    }

    void run(const std::string & shape, const std::string & mode, ggml_tensor * output, double flops, double bytes) {
        auto compute = [&]() {
            REQUIRE(ggml_backend_graph_compute(device, graph) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(device);
        };
        compute();
        if (checking) {
            std::vector<float> data(ggml_nelements(output));
            ggml_backend_tensor_get(output, data.data(), 0, ggml_nbytes(output));
            uint64_t hash = 14695981039346656037ULL;
            bool nonzero = false;
            for (const float value : data) {
                REQUIRE(std::isfinite(value));
                nonzero |= value != 0;
                uint32_t word;
                memcpy(&word, &value, sizeof(word));
                hash = (hash ^ word)*1099511628211ULL;
            }
            REQUIRE(nonzero);
            printf("CHECK %s %s %zu %016llx\n", shape.c_str(), mode.c_str(), data.size(), (unsigned long long) hash);
        } else {
            double samples[3];
            for (double & sample : samples) {
                const auto start = std::chrono::steady_clock::now();
                compute();
                sample = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            }
            std::sort(samples, samples + 3);
            printf("ROW %s,%s,%.7f,%.5f,%.5f\n", shape.c_str(), mode.c_str(), samples[1], flops/(samples[1]*1e9), bytes/(samples[1]*1e6));
        }
        fflush(stdout);
    }
};

struct product {
    const char * name;
    ggml_type type;
    int width;
    int height;
    int picture_rows;
};

static void measure(const product & spec, int rows) {
    if (filter && strcmp(filter, spec.name)) {
        return;
    }
    fixture test;
    auto * weight = test.tensor(spec.type, spec.width, spec.height);
    auto * input = test.tensor(GGML_TYPE_F32, spec.width, rows);
    auto * output = ggml_mul_mat(test.ctx, weight, input);
    ggml_build_forward_expand(test.graph, output);
    test.allocate();
    const auto shape = std::string(spec.name) + ":" + ggml_type_name(spec.type) + ":" + std::to_string(spec.width) + "x" + std::to_string(spec.height) + "x" + std::to_string(rows);
    std::vector<std::string> modes = {"auto", "blas"};
    if (ggml_is_quantized(spec.type)) {
        for (int width = 16; width <= 128; width += 16) {
            if (spec.height % 128 == 0 || (width & (width - 1)) == 0) {
                modes.push_back("mmq" + std::to_string(width));
            }
        }
        if (rows <= 16) {
            modes.push_back("vec");
            if ((spec.type == GGML_TYPE_Q4_K && rows >= 2) || (spec.type == GGML_TYPE_Q8_0 && rows >= 5)) {
                modes.push_back("generic");
            }
        }
    } else if (rows <= 16) {
        modes.push_back("vecf");
        if (spec.type == GGML_TYPE_BF16) {
            modes.push_back("mmf");
        }
    }
    if ((spec.type == GGML_TYPE_BF16 && rows >= 9) || (spec.type == GGML_TYPE_Q8_0 && rows >= 512)) {
        modes.push_back("mmb");
    }
    for (const auto & mode : modes) {
        ggml_set_name(output, ("glim.bench." + mode).c_str());
        test.run(shape, mode, output, 2.0*spec.width*spec.height*rows, ggml_nbytes(weight) + ggml_nbytes(input) + ggml_nbytes(output));
    }
}

static void attention(int length, int rows, bool local, bool vision) {
    const int width = vision ? 96 : 128;
    const int heads = vision ? 16 : 32;
    const int kv_heads = vision ? 16 : 2;
    fixture test;
    auto * query = test.tensor(GGML_TYPE_F32, width, rows, heads);
    auto * key = test.tensor(GGML_TYPE_F16, width, length, kv_heads);
    auto * value = test.tensor(GGML_TYPE_F16, width, length, kv_heads);
    auto * mask = vision && !local ? nullptr : ggml_new_tensor_2d(test.ctx, GGML_TYPE_F16, length, rows);
    if (local && !vision) {
        ggml_set_name(mask, "glim.swa");
    }
    auto * output = ggml_flash_attn_ext(test.ctx, query, key, value, mask, 1.0f/sqrtf(float(width)), 0, 0);
    ggml_prec_set_acc(output, GGML_PREC_F32);
    if (local && vision) {
        ggml_set_name(output, "glim.window");
    }
    ggml_build_forward_expand(test.graph, output);
    test.allocate();
    int64_t pairs = 0;
    if (mask) {
        std::vector<ggml_fp16_t> data(size_t(rows)*length, ggml_fp32_to_fp16(-INFINITY));
        for (int row = 0; row < rows; ++row) {
            int end = length - rows + row + 1;
            int begin = local ? std::max(0, end - 2048) : 0;
            if (vision) {
                const int cuts[] = {0, 1024, 2048, 2560, 3136, 3712, 4000};
                const int * next = std::upper_bound(cuts, cuts + 7, row);
                begin = next[-1];
                end = *next;
            }
            std::fill_n(data.data() + size_t(row)*length + begin, end - begin, ggml_fp32_to_fp16(0));
            pairs += end - begin;
        }
        ggml_backend_tensor_set(mask, data.data(), 0, ggml_nbytes(mask));
    } else {
        pairs = int64_t(rows)*length;
    }
    const std::string shape = std::string(vision ? "picture" : "text") + ":" + std::to_string(length) + "x" + std::to_string(rows);
    test.run(shape, local ? "local" : "global", output, 4.0*width*heads*pairs,
             ggml_nbytes(query) + ggml_nbytes(key) + ggml_nbytes(value) + ggml_nbytes(output) + (mask ? ggml_nbytes(mask) : 0));
}

static void group(int rows, bool draft, bool ffn) {
    fixture test;
    auto * input = test.tensor(GGML_TYPE_F32, 6656, rows);
    if (ffn && rows >= 128) {
        input = ggml_mul(test.ctx, ggml_rms_norm(test.ctx, input, 1.0e-5f), test.tensor(GGML_TYPE_F32, 6656, 1));
    }
    ggml_set_name(input, ffn ? "glim.ffn" : "glim.qkv");
    const int kv = draft ? 1024 : 256;
    auto project = [&](int height) { return ggml_mul_mat(test.ctx, test.tensor(GGML_TYPE_Q4_K, 6656, height), input); };
    const auto label = std::string(draft ? "draft:" : "target:") + std::to_string(rows);
    if (ffn) {
        auto * gate = project(19968);
        auto * up = project(19968);
        auto * output = ggml_swiglu_split(test.ctx, gate, up);
        ggml_build_forward_expand(test.graph, output);
        test.allocate();
        test.run(label, "ffn", output, 4.0*6656*19968*rows, 2*ggml_nbytes(up->src[0]) + ggml_nbytes(output) + ggml_nbytes(input));
    } else {
        auto * query = project(4096);
        auto * key = project(kv);
        auto * value = project(kv);
        for (auto * output : {query, key, value}) {
            ggml_build_forward_expand(test.graph, output);
        }
        test.allocate();
        const double work = 2.0*6656*(4096 + 2*kv)*rows;
        const double bytes = ggml_nbytes(query->src[0]) + 2*ggml_nbytes(key->src[0]) + ggml_nbytes(input) + ggml_nbytes(query) + 2*ggml_nbytes(key);
        test.run(label, "qkv", query, work, bytes);
        if (checking) {
            test.run(label, "key", key, work, bytes);
            test.run(label, "value", value, work, bytes);
        }
    }
}

static void selector(int rows) {
    fixture test;
    auto * table = test.tensor(GGML_TYPE_BF16, 256, 202048);
    auto * indices = ggml_new_tensor_1d(test.ctx, GGML_TYPE_I32, 16*rows);
    auto * gathered = ggml_get_rows(test.ctx, table, indices);
    auto * successor = ggml_reshape_3d(test.ctx, gathered, 256, 16, rows);
    auto * condition = test.tensor(GGML_TYPE_F32, 256, 16, rows);
    auto * score = ggml_mul_mat(test.ctx, successor, condition);
    ggml_build_forward_expand(test.graph, score);
    test.allocate();
    std::vector<int32_t> data(16*rows);
    for (int index = 0; index < 16*rows; ++index) {
        data[index] = (index*7919 + 257) % 202048;
    }
    ggml_backend_tensor_set(indices, data.data(), 0, ggml_nbytes(indices));
    test.run("selector:" + std::to_string(rows), "gather-score", score, 2.0*256*16*16*rows,
             2.0*256*16*rows + ggml_nbytes(indices) + ggml_nbytes(condition) + ggml_nbytes(score));
}

static void gate(int rows) {
    fixture test;
    auto * input = test.tensor(GGML_TYPE_F32, 6656, rows);
    auto * weight = test.tensor(GGML_TYPE_Q4_K, 6656, 4096);
    auto * attention = test.tensor(GGML_TYPE_F32, 4096, rows);
    auto * product = ggml_mul_mat(test.ctx, weight, input);
    ggml_set_name(product, "glim.gate");
    auto * output = ggml_mul(test.ctx, attention, ggml_sigmoid(test.ctx, product));
    ggml_build_forward_expand(test.graph, output);
    test.allocate();
    test.run("gate:" + std::to_string(rows), "sigmoid", output, 2.0*6656*4096*rows,
             ggml_nbytes(input) + ggml_nbytes(weight) + 2*ggml_nbytes(output));
}

static void picture(int rows, int width, int height, ggml_type type, bool gelu) {
    fixture test;
    auto * input = test.tensor(GGML_TYPE_F32, width, rows);
    auto * weight = test.tensor(type, width, height);
    auto * bias = test.tensor(GGML_TYPE_F32, height, 1);
    auto * product = ggml_mul_mat(test.ctx, weight, input);
    ggml_set_name(product, "glim.picture");
    auto * output = ggml_add(test.ctx, product, bias);
    if (gelu) {
        output = ggml_gelu_erf(test.ctx, output);
    }
    ggml_build_forward_expand(test.graph, output);
    test.allocate();
    test.run("vision:" + std::to_string(width) + "x" + std::to_string(height) + "x" + std::to_string(rows),
             gelu ? "bias-gelu" : ggml_type_name(type), output, 2.0*width*height*rows, ggml_nbytes(input) + ggml_nbytes(weight) + ggml_nbytes(output));
}

static void save(const char * path, const float * data, size_t count, bool append) {
    REQUIRE(data && std::all_of(data, data + count, [](float value) { return std::isfinite(value); }));
    if (!append) {
        REQUIRE(fopen(path, "rb") == nullptr);
    }
    FILE * file = fopen(path, append ? "ab" : "wb");
    REQUIRE(file && fwrite(data, sizeof(float), count, file) == count && fclose(file) == 0);
}

static void real(const char * model_path, const char * projector) {
    auto params = llama_model_default_params();
    params.n_gpu_layers = 999;
    auto * model = llama_model_load_from_file(model_path, params);
    REQUIRE(model && llama_vocab_n_tokens(llama_model_get_vocab(model)) == 202048);
    auto config = llama_context_default_params();
    config.n_ctx = 3072;
    config.n_batch = config.n_ubatch = 512;
    config.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    auto * ctx = llama_init_from_model(model, config);
    REQUIRE(ctx);
    auto batch = llama_batch_init(512, 0, 1);
    auto evaluate = [&](int offset, int count, bool all) {
        batch.n_tokens = count;
        for (int row = 0; row < count; ++row) {
            batch.token[row] = 257 + ((row + offset)*7919 % 120000);
            batch.pos[row] = row + offset;
            batch.n_seq_id[row] = 1;
            batch.seq_id[row][0] = 0;
            batch.logits[row] = all || row + 1 == count;
        }
        REQUIRE(llama_decode(ctx, batch) == 0);
    };
    auto compare = [&](const char * path, int prefix, int length) {
        llama_memory_clear(llama_get_memory(ctx), true);
        for (int offset = 0; offset < prefix; offset += 512) {
            evaluate(offset, std::min(512, prefix - offset), false);
        }
        evaluate(prefix, length, true);
        save(path, llama_get_logits(ctx), size_t(length)*202048, false);
        evaluate(prefix + length, 1, true);
        save(path, llama_get_logits(ctx), 202048, true);
    };
    compare("few.bin", 0, 8);
    compare("verify.bin", 0, 16);
    compare("short.bin", 0, 23);
    compare("long.bin", 0, 128);
    compare("window.bin", 2432, 128);
    llama_batch_free(batch);
    llama_free(ctx);
    auto settings = mtmd_context_params_default();
    settings.use_gpu = true;
    settings.warmup = false;
    settings.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    auto * vision = mtmd_init_from_file(projector, model, settings);
    REQUIRE(vision);
    std::vector<unsigned char> pixels(1120*700*3, 255);
    for (int row = 168; row < 280; ++row) {
        for (int col = 700; col < 868; ++col) {
            pixels[(row*1120 + col)*3 + 1] = pixels[(row*1120 + col)*3 + 2] = 0;
        }
    }
    auto * image = mtmd_bitmap_init(1120, 700, pixels.data());
    mtmd_input_part part{nullptr, image};
    const mtmd_input_part * parts[] = {&part};
    auto * chunks = mtmd_input_chunks_init();
    REQUIRE(mtmd_tokenize_from_parts(vision, chunks, parts, 1, false) == 0);
    REQUIRE(mtmd_input_chunks_size(chunks) == 3);
    auto * chunk = mtmd_input_chunks_get(chunks, 1);
    REQUIRE(chunk && mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_IMAGE);
    const auto start = std::chrono::steady_clock::now();
    REQUIRE(mtmd_encode_chunk(vision, chunk) == 0);
    printf("PICTURE %zu %.3f ms\n", mtmd_input_chunk_get_n_tokens(chunk), std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
    save("picture.bin", mtmd_get_output_embd(vision), mtmd_input_chunk_get_n_tokens(chunk)*6656, false);
    mtmd_input_chunks_free(chunks);
    mtmd_bitmap_free(image);
    mtmd_free(vision);
    llama_model_free(model);
}

// Each case contains count, number of final rows to score, then count input IDs.
static void replay(const char * path) {
    const auto start = std::chrono::steady_clock::now();
    auto params = llama_model_default_params();
    params.n_gpu_layers = 999;
    auto * model = llama_model_load_from_file(path, params);
    REQUIRE(model && llama_vocab_n_tokens(llama_model_get_vocab(model)) == 202048);
    auto config = llama_context_default_params();
    config.n_ctx = config.n_batch = config.n_ubatch = 2048;
    const bool reference = getenv("GLIM_REFERENCE") && atoi(getenv("GLIM_REFERENCE"));
    config.flash_attn_type = reference ? LLAMA_FLASH_ATTN_TYPE_DISABLED : LLAMA_FLASH_ATTN_TYPE_ENABLED;
    if (reference) {
        config.type_k = config.type_v = GGML_TYPE_F32;
    }
    auto * ctx = llama_init_from_model(model, config);
    REQUIRE(ctx);
    auto batch = llama_batch_init(2048, 0, 1);
    printf("LOAD %.3f ms\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
    auto * file = fopen("cases.txt", "r");
    REQUIRE(file);
    int count, keep, cases = 0;
    while (fscanf(file, "%d%d", &count, &keep) == 2) {
        REQUIRE(count > 0 && count <= 2048 && keep > 0 && keep <= count && keep <= 512);
        llama_memory_clear(llama_get_memory(ctx), true);
        batch.n_tokens = count;
        for (int row = 0; row < count; ++row) {
            int token;
            REQUIRE(fscanf(file, "%d", &token) == 1 && token >= 0 && token < 202048);
            batch.token[row] = token;
            batch.pos[row] = row;
            batch.n_seq_id[row] = 1;
            batch.seq_id[row][0] = 0;
            batch.logits[row] = row >= count - keep;
        }
        const auto begin = std::chrono::steady_clock::now();
        REQUIRE(llama_decode(ctx, batch) == 0);
        auto * logits = llama_get_logits(ctx);
        printf("EVAL %d %.3f ms\n", cases, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count());
        save(("rows-" + std::to_string(cases) + ".bin").c_str(), logits, size_t(keep)*202048, false);
        printf("REPLAY %d %d %d\n", cases++, count, keep);
    }
    REQUIRE(cases > 0 && feof(file));
    fclose(file);
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
}

// Recreate verify batches without a drafter. Repeat the disputed row with identical prior KV.
static void history(const char * path) {
    auto params = llama_model_default_params();
    params.n_gpu_layers = 999;
    auto * model = llama_model_load_from_file(path, params);
    REQUIRE(model && llama_model_n_layer(model) == 52 && llama_vocab_n_tokens(llama_model_get_vocab(model)) == 202048);
    auto config = llama_context_default_params();
    config.n_ctx = 16384;
    config.n_batch = 2048;
    config.n_ubatch = 512;
    config.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    auto * ctx = llama_init_from_model(model, config);
    REQUIRE(ctx);
    for (int i : {2, 14, 26, 38, 50}) {
        llama_set_embeddings_layer_inp(ctx, i, true);
    }
    auto batch = llama_batch_init(2048, 0, 1);
    auto mem = llama_get_memory(ctx);
    FILE * file = fopen("history.txt", "r");
    REQUIRE(file);
    auto evaluate = [&](int start, int n, bool prompt) {
        batch.n_tokens = n;
        for (int j = 0; j < n; ++j) {
            batch.pos[j] = start + j;
            batch.n_seq_id[j] = 1;
            batch.seq_id[j][0] = 0;
            batch.logits[j] = !prompt || j == n - 1;
        }
        REQUIRE(llama_decode(ctx, batch) == 0);
        llama_synchronize(ctx);
    };
    auto trim = [&](int end) {
        REQUIRE(llama_memory_seq_rm(mem, 0, end, -1));
        REQUIRE(llama_memory_seq_pos_max(mem, 0) == end - 1);
    };
    int prompt, rounds, cases = 0;
    while (fscanf(file, "%d%d", &prompt, &rounds) == 2) {
        REQUIRE(prompt > 0 && prompt <= 2048 && rounds > 0 && rounds <= 1024);
        llama_memory_clear(mem, true);
        int start = 0;
        for (int r = 0; r <= rounds; ++r) {
            int n = prompt, keep = prompt;
            if (r > 0) {
                REQUIRE(fscanf(file, "%d%d", &n, &keep) == 2 && n > 0 && n <= 16 && keep > 0 && keep <= n);
            }
            REQUIRE(start + n <= 16384);
            for (int j = 0; j < n; ++j) {
                int token;
                REQUIRE(fscanf(file, "%d", &token) == 1 && token >= 0 && token < 202048);
                batch.token[j] = token;
            }
            evaluate(start, n, r == 0);
            if (r == rounds) {
                const std::string name = "history-" + std::to_string(cases++) + ".bin";
                save(name.c_str(), llama_get_logits_ith(ctx, keep - 1), 202048, false);
                trim(start);
                for (int j = keep; j < n; ++j) {
                    batch.token[j] = (batch.token[j] + 1) % 202048;
                }
                evaluate(start, n, false);
                save(name.c_str(), llama_get_logits_ith(ctx, keep - 1), 202048, true);
                trim(start + keep - 1);
                batch.token[0] = batch.token[keep - 1];
                evaluate(start + keep - 1, 1, false);
                save(name.c_str(), llama_get_logits_ith(ctx, 0), 202048, true);
            } else {
                start += keep;
                if (keep < n) {
                    trim(start);
                }
            }
        }
    }
    REQUIRE(cases && feof(file));
    fclose(file);
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
}

using samples = std::map<std::string, std::vector<float>>;

struct layer_sample {
    samples inputs;
    std::map<std::string, ggml_tensor *> weights;
};

using capture_set = std::map<int, layer_sample>;

static std::vector<float> read_rows(ggml_tensor * node) {
    REQUIRE(node->type == GGML_TYPE_F32 && ggml_is_contiguous(node) && ggml_nrows(node) == 512);
    std::vector<float> data(ggml_nelements(node));
    ggml_backend_tensor_get(node, data.data(), 0, ggml_nbytes(node));
    REQUIRE(std::all_of(data.begin(), data.end(), [](float value) { return std::isfinite(value); }));
    return data;
}

static bool capture(ggml_tensor * node, bool ask, void * opaque) {
    auto & layers = *static_cast<capture_set *>(opaque);
    int layer = -1;
    if (node->op == GGML_OP_MUL_MAT && ask) {
        ggml_tensor * weight = node->src[0];
        char name[40];
        if (sscanf(weight->name, "blk.%d.%39[^.]", &layer, name) == 2 && layers.count(layer)) {
            REQUIRE(weight->type == GGML_TYPE_Q4_K && weight->op == GGML_OP_NONE && weight->buffer);
            REQUIRE(ggml_backend_buffer_get_usage(weight->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            layers.at(layer).weights[name] = weight;
        }
    }
    const char * key = node->name;
    if (!strcmp(key, "glim.ffn") || !strcmp(key, "glim.qkv")) {
        REQUIRE(node->op == GGML_OP_MUL && sscanf(node->src[1]->name, "blk.%d.", &layer) == 1);
    } else if (sscanf(key, "attn_gated-%d", &layer) == 1) {
        key = "gated";
    } else if (sscanf(key, "attn_out-%d", &layer) == 1) {
        key = "attention";
    } else if (sscanf(key, "ffn_out-%d", &layer) == 1) {
        key = "output";
    } else {
        return false;
    }
    if (!layers.count(layer)) {
        return false;
    }
    if (!ask) {
        REQUIRE(layers.at(layer).inputs.emplace(key, read_rows(node)).second);
    }
    return true;
}

static samples replay_layer(const layer_sample & layer, const std::string & mode) {
    fixture test;
    auto input = [&](const char * name, int width) {
        auto * tensor = test.tensor(GGML_TYPE_F32, width, 512);
        ggml_set_name(tensor, name);
        return tensor;
    };
    auto product = [&](const char * name, ggml_tensor * activation) {
        auto * result = ggml_mul_mat(test.ctx, layer.weights.at(name), activation);
        if (mode == "reference") {
            ggml_set_name(result, "glim.reference");
        } else if (mode == "wide" || mode == "resident") {
            ggml_set_name(result, mode == "wide" ? "glim.transient" : "glim.read");
        }
        return result;
    };
    std::map<std::string, ggml_tensor *> outputs;
    auto emit = [&](const char * name, ggml_tensor * result) {
        outputs[name] = result;
        ggml_build_forward_expand(test.graph, result);
    };
    auto * normalized = input("glim.qkv", 6656);
    for (const char * name : {"attn_q", "attn_k", "attn_v", "attn_gate"}) {
        emit(name, product(name, normalized));
    }
    auto * gate = product("attn_gate", normalized);
    if (mode == "current") {
        ggml_set_name(gate, "glim.gate");
    }
    emit("gated", ggml_mul(test.ctx, input("attention", 4096), ggml_sigmoid(test.ctx, gate)));
    emit("attn_output", product("attn_output", input("gated", 4096)));
    auto * ffn = input("glim.ffn", 6656);
    auto * up = product("ffn_up", ffn);
    auto * scale = product("ffn_gate", ffn);
    emit("ffn", product("ffn_down", ggml_swiglu_split(test.ctx, scale, up)));
    test.buffer = ggml_backend_alloc_ctx_tensors(test.ctx, device);
    REQUIRE(test.buffer);
    for (auto * tensor : test.inputs) {
        const auto & values = layer.inputs.at(tensor->name);
        REQUIRE(values.size()*sizeof(float) == ggml_nbytes(tensor));
        ggml_backend_tensor_set(tensor, values.data(), 0, ggml_nbytes(tensor));
    }
    REQUIRE(ggml_backend_graph_compute(device, test.graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(device);
    samples result;
    for (const auto & item : outputs) {
        result[item.first] = read_rows(item.second);
    }
    return result;
}

static void audit_layers(const char * path) {
    auto params = llama_model_default_params();
    params.n_gpu_layers = 999;
    auto * model = llama_model_load_from_file(path, params);
    REQUIRE(model && llama_model_n_layer(model) == 52 && llama_model_n_embd(model) == 6656);
    capture_set layers;
    for (int index : {0, 13, 26, 39, 51}) {
        layers[index] = {};
    }
    auto config = llama_context_default_params();
    config.n_ctx = config.n_batch = config.n_ubatch = 512;
    config.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    config.cb_eval = capture;
    config.cb_eval_user_data = &layers;
    auto * ctx = llama_init_from_model(model, config);
    REQUIRE(ctx);
    auto batch = llama_batch_init(512, 0, 1);
    auto * file = fopen("text.bin", "rb");
    REQUIRE(file && fread(batch.token, sizeof(llama_token), 512, file) == 512 && !fclose(file));
    batch.n_tokens = 512;
    for (int row = 0; row < 512; ++row) {
        batch.pos[row] = row;
        batch.n_seq_id[row] = 1;
        batch.seq_id[row][0] = 0;
        batch.logits[row] = 1;
    }
    REQUIRE(llama_decode(ctx, batch) == 0);
    llama_synchronize(ctx);
    auto * buffer = layers.at(0).weights.at("ffn_up")->buffer;
    auto * backend = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(buffer));
    REQUIRE(backend && (ggml_backend_dev_type(backend) == GGML_BACKEND_DEVICE_TYPE_GPU || ggml_backend_dev_type(backend) == GGML_BACKEND_DEVICE_TYPE_IGPU));
    device = ggml_backend_dev_init(backend, nullptr);
    REQUIRE(device);
    for (const auto & entry : layers) {
        const auto & layer = entry.second;
        REQUIRE(layer.inputs.size() == 5 && layer.weights.size() == 8);
        const auto reference = replay_layer(layer, "reference");
        samples wide;
        bool identical = true;
        for (const std::string mode : {"current", "wide", "resident"}) {
            auto result = replay_layer(layer, mode);
            for (const auto & item : result) {
                const auto & values = item.second;
                const auto & expected = reference.at(item.first);
                REQUIRE(values.size() == expected.size());
                double worst = 0, squares = 0;
                for (size_t index = 0; index < values.size(); ++index) {
                    const double diff = double(values[index]) - expected[index];
                    worst = std::max(worst, std::abs(diff));
                    squares += diff*diff;
                }
                printf("AUDIT %d %s %s %zu %.10g %.10g\n", entry.first, mode.c_str(), item.first.c_str(), values.size(), worst, sqrt(squares/values.size()));
                if (mode == "resident") {
                    identical &= !memcmp(values.data(), wide.at(item.first).data(), values.size()*sizeof(float));
                }
            }
            if (mode == "current") {
                printf("REPRODUCED %d %d %d\n", entry.first, int(result.at("ffn") == layer.inputs.at("output")),
                        int(result.at("gated") == layer.inputs.at("gated")));
            } else if (mode == "wide") {
                wide = std::move(result);
            }
            fflush(stdout);
        }
        printf("CACHE_EQUAL %d %d\n", entry.first, int(identical));
    }
    ggml_backend_free(device);
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
}

static void tokenize(const char * path) {
    auto params = llama_model_default_params();
    params.vocab_only = true;
    auto * model = llama_model_load_from_file(path, params);
    REQUIRE(model);
    FILE * in = fopen("text.txt", "rb");
    REQUIRE(in);
    std::vector<char> text(1 << 20);
    const int size = fread(text.data(), 1, text.size(), in);
    REQUIRE(size > 0 && feof(in));
    fclose(in);
    std::vector<llama_token> ids(size + 16);
    const int n = llama_tokenize(llama_model_get_vocab(model), text.data(), size, ids.data(), ids.size(), false, false);
    REQUIRE(n > 0 && !fopen("text.bin", "rb"));
    FILE * out = fopen("text.bin", "wb");
    REQUIRE(out && fwrite(ids.data(), sizeof(llama_token), n, out) == size_t(n) && fclose(out) == 0);
    llama_model_free(model);
}

int main(int argc, char ** argv) {
    REQUIRE(argc >= 2);
    llama_backend_init();
    if (!strcmp(argv[1], "layers")) {
        REQUIRE(argc == 3);
        audit_layers(argv[2]);
    } else if (!strcmp(argv[1], "history")) {
        REQUIRE(argc == 3);
        history(argv[2]);
    } else if (!strcmp(argv[1], "tokenize")) {
        REQUIRE(argc == 3);
        tokenize(argv[2]);
    } else if (!strcmp(argv[1], "replay")) {
        REQUIRE(argc == 3);
        replay(argv[2]);
    } else if (!strcmp(argv[1], "real")) {
        REQUIRE(argc == 4);
        real(argv[2], argv[3]);
    } else {
        checking = !strcmp(argv[1], "check");
        REQUIRE(checking || !strcmp(argv[1], "bench"));
        filter = argc > 2 ? argv[2] : nullptr;
        device = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
        if (!device) {   // this APU's device registers as an integrated GPU
            device = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU, nullptr);
        }
        REQUIRE(device);
        const product products[] = {
            {"query-gate", GGML_TYPE_Q4_K, 6656, 4096, 0}, {"kv", GGML_TYPE_Q4_K, 6656, 256, 0},
            {"out", GGML_TYPE_Q4_K, 4096, 6656, 0}, {"up-gate", GGML_TYPE_Q4_K, 6656, 19968, 0},
            {"down", GGML_TYPE_Q4_K, 19968, 6656, 0}, {"head", GGML_TYPE_Q4_K, 6656, 202048, 0},
            {"draft-kv", GGML_TYPE_Q4_K, 6656, 1024, 0}, {"draft-fc", GGML_TYPE_Q4_K, 33280, 6656, 0},
            {"conv", GGML_TYPE_BF16, 6656, 1664, 0}, {"selector", GGML_TYPE_BF16, 6656, 256, 0},
            {"successor", GGML_TYPE_BF16, 256, 202048, 0}, {"patch", GGML_TYPE_F32, 588, 1536, 4000},
            {"vision-qko", GGML_TYPE_Q4_1, 1536, 1536, 4000}, {"vision-v", GGML_TYPE_Q8_0, 1536, 1536, 4000},
            {"vision-up", GGML_TYPE_Q4_1, 1536, 8960, 4000}, {"vision-down", GGML_TYPE_Q8_0, 8960, 1536, 4000},
            {"adapter0", GGML_TYPE_BF16, 6144, 4096, 1000}, {"adapter1", GGML_TYPE_BF16, 4096, 4096, 1000},
            {"adapter2", GGML_TYPE_BF16, 4096, 6656, 1000},
        };
        if (!checking) {
            for (const auto & spec : products) {
                for (int rows = 1; rows <= 16; ++rows) {
                    measure(spec, rows);
                }
                for (int rows : {512, 2048, spec.picture_rows}) {
                    if (rows) {
                        measure(spec, rows);
                    }
                }
            }
        }
        if (!checking && (!filter || !strcmp(filter, "lattice"))) {
            for (int rows = 1; rows <= 16; ++rows) {
                selector(rows);
            }
        }
        if (!filter || !strcmp(filter, "groups")) {
            for (int rows : {2, 3, 7, 8, 9, 15, 16, 23, 128, 512, 2048}) {
                group(rows, false, true);
                group(rows, false, false);
            }
            group(16, true, false);
            for (int rows : {16, 23, 128, 512, 2048}) {
                gate(rows);
            }
            picture(512, 1536, 1536, GGML_TYPE_Q4_1, false);
            picture(512, 1536, 1536, GGML_TYPE_Q8_0, false);
            picture(4000, 1536, 8960, GGML_TYPE_Q4_1, true);
            picture(4000, 8960, 1536, GGML_TYPE_Q8_0, false);
        }
        if (!filter || !strcmp(filter, "attention")) {
            for (bool local : {true, false}) {
                attention(4000, 4000, local, true);
                for (int length : {2048, 8192, 32768}) {
                    for (int rows : {1, 16, 512, 2048}) {
                        if (!checking || (length == 8192 && rows != 1)) {
                            attention(length, rows, local, false);
                        }
                    }
                }
            }
        }
        ggml_backend_free(device);
    }
    llama_backend_free();
    return 0;
}
