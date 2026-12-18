// Makes the smaller model files that core/models.json lists, from the original ones.
//
// Chosen tensors are stored with 8 bits per value (Q8_0) and everything else is copied. The
// result is the same on every machine, so that its checksum can be compared.

#include "ggml-cpu.h"
#include "ggml.h"
#include "gguf.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <regex>
#include <string>
#include <vector>

namespace {

struct Recipe {
    const char * role;
    const char * tensors;
    const char * notice;
};

const Recipe RECIPES[] = {
    // The layer that turns the last state into audio codes. The codes stay the same.
    {"backbone", "^output\\.weight$",
     "Changed by the LoRa-Voice project: output.weight is stored as Q8_0."},
    // Codebooks and the matrices of the transformer layers. Convolutions stay as they are.
    {"decoder", "table$|^(stage|sem_head|head)\\..*(qkv|wo|ffn[0-9]|in|out|pw[0-9]|out\\.[0-9])\\.weight$",
     "Changed by the LoRa-Voice project: codebooks and transformer matrices are stored as Q8_0."},
};

struct Free {
    void operator()(gguf_context * p) const { gguf_free(p); }
    void operator()(ggml_context * p) const { ggml_free(p); }
};
using Gguf = std::unique_ptr<gguf_context, Free>;
using Ggml = std::unique_ptr<ggml_context, Free>;

bool to_floats(const ggml_tensor * tensor, std::vector<float> & out) {
    const int64_t count = ggml_nelements(tensor);
    out.resize(count);
    if (tensor->type == GGML_TYPE_F32) {
        std::memcpy(out.data(), tensor->data, count * sizeof(float));
        return true;
    }
    const auto convert = ggml_get_type_traits(tensor->type)->to_float;
    if (convert) convert(tensor->data, out.data(), count);
    return convert != nullptr;
}

int shrink(const Recipe & recipe, const char * source, const char * target) {
    ggml_context * loaded = nullptr;
    const Gguf in(gguf_init_from_file(source, {/*no_alloc=*/false, &loaded}));
    const Ggml tensors(loaded);
    if (!in) {
        std::fprintf(stderr, "cannot read %s\n", source);
        return 1;
    }

    const std::regex pattern(recipe.tensors);
    const int64_t count = gguf_get_n_tensors(in.get());
    std::vector<ggml_type> types;
    size_t memory = 0;
    int64_t changed = 0;
    for (int64_t i = 0; i < count; i++) {
        const ggml_tensor * tensor = ggml_get_tensor(tensors.get(), gguf_get_tensor_name(in.get(), i));
        const bool matches = std::regex_search(tensor->name, pattern) && tensor->type != GGML_TYPE_Q8_0 &&
                             tensor->ne[0] % ggml_blck_size(GGML_TYPE_Q8_0) == 0;
        types.push_back(matches ? GGML_TYPE_Q8_0 : tensor->type);
        changed += matches;
        memory += ggml_row_size(types.back(), tensor->ne[0]) * ggml_nrows(tensor) + ggml_tensor_overhead() + GGML_MEM_ALIGN;
    }
    if (changed == 0) {
        std::fprintf(stderr, "%s has nothing to shrink for the role %s\n", source, recipe.role);
        return 1;
    }

    const Ggml results(ggml_init({memory, nullptr, /*no_alloc=*/false}));
    const Gguf out(gguf_init_empty());
    if (!results || !out) {
        std::fprintf(stderr, "not enough memory\n");
        return 1;
    }
    gguf_set_kv(out.get(), in.get());
    gguf_set_val_str(out.get(), "loravoice.changes", recipe.notice);
    std::vector<float> values;
    for (int64_t i = 0; i < count; i++) {
        const ggml_tensor * tensor = ggml_get_tensor(tensors.get(), gguf_get_tensor_name(in.get(), i));
        ggml_tensor * result = ggml_new_tensor(results.get(), types[i], ggml_n_dims(tensor), tensor->ne);
        ggml_set_name(result, tensor->name);
        if (types[i] == tensor->type) {
            std::memcpy(result->data, tensor->data, ggml_nbytes(tensor));
        } else if (to_floats(tensor, values)) {
            ggml_quantize_chunk(types[i], values.data(), result->data, 0, ggml_nrows(tensor), tensor->ne[0], nullptr);
        } else {
            std::fprintf(stderr, "cannot convert %s\n", tensor->name);
            return 1;
        }
        gguf_add_tensor(out.get(), result);
    }
    if (!gguf_write_to_file(out.get(), target, /*only_meta=*/false)) {
        std::fprintf(stderr, "cannot write %s\n", target);
        return 1;
    }
    std::printf("%s: %lld of %lld tensors stored as Q8_0\n", target, (long long) changed, (long long) count);
    return 0;
}

} // namespace

int main(int argc, char ** argv) {
    if (argc == 4) {
        for (const Recipe & recipe : RECIPES) {
            if (std::strcmp(argv[1], recipe.role) == 0) return shrink(recipe, argv[2], argv[3]);
        }
    }
    std::fprintf(stderr, "usage: %s backbone|decoder original.gguf smaller.gguf\n", argv[0]);
    return 2;
}
