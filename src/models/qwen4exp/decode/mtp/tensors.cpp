#include "common.hpp"

namespace basalt::core {

namespace mtp_detail {
uint64_t mtp_expert_blob_bytes(const MtpFiles& files, int64_t n_embd, int64_t n_ff) {
    if (files.expert_gu_type == 42 && files.expert_up_type == 42 && files.expert_d_type == 42)
        return basalt::kernels::cpu::q2_blob_bytes(n_embd, n_ff);
    return (uint64_t) basalt::kernels::iq_row_bytes(files.expert_gu_type, n_embd) * (uint64_t) n_ff +
           (uint64_t) basalt::kernels::iq_row_bytes(files.expert_up_type, n_embd) * (uint64_t) n_ff +
           (uint64_t) basalt::kernels::iq_row_bytes(files.expert_d_type, n_ff) * (uint64_t) n_embd;
}
int mtp_quant_mode() {
    static const int mode = [] {
        const char* env = std::getenv("BASALT_MTP_QUANT");
        if (!env || !env[0]) return 0;
        const std::string s(env);
        if (s == "q8_0" || s == "q8" || s == "1") return 8;
        if (s == "q5_0" || s == "q5") return 6;
        return 0;
    }();
    return mode;
}
bool mtp_quant_dense_tensor(const std::string& name, const std::string& kind, int64_t cols) {
    if (mtp_quant_mode() == 0 || kind != "bf16" || cols <= 0 || (cols & 31) != 0) return false;
    static const char* const kNames[] = {
        "fc_embedding.weight", "fc_hidden.weight",
        "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight",
        "mlp.shared_expert.gate_proj.weight", "mlp.shared_expert.up_proj.weight", "mlp.shared_expert.down_proj.weight"
    };
    for (const char* n : kNames) if (name == n) return true;
    return false;
}
}  // namespace mtp_detail

using namespace mtp_detail;

const float* MtpDrafter::f32(const char* name) const {
    for (const auto& t : tensors_) if (t.name == name && t.kind == "f32") return (const float*) (dense_ + t.off);
    return nullptr;
}
const uint16_t* MtpDrafter::bf16(const char* name) const {
    for (const auto& t : tensors_)
        if (t.name == name && t.kind == "bf16") return t.dev ? (const uint16_t*) t.dev : (const uint16_t*) (dense_ + t.off);
    return nullptr;
}
const void* MtpDrafter::q8(const char* name) const {
    for (const auto& t : tensors_) if (t.name == name && t.kind == "q8_0") return dense_ + t.off;
    return nullptr;
}

bool MtpDrafter::parse_index(const FileRange& index, std::vector<Tensor>& out, std::string& err) {
    std::vector<uint8_t> idx_text;
    if (!read_file(index, idx_text)) { err = "mtp: cannot open " + index.path; return false; }
    std::istringstream idx(std::string(idx_text.begin(), idx_text.end()));
    std::string line;
    while (std::getline(idx, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream is(line);
        Tensor t;
        is >> t.name >> t.kind >> t.rows >> t.cols >> t.off >> t.bytes;
        if (!is) { err = "mtp: malformed dense index line: " + line; return false; }
        out.push_back(t);
    }
    return true;
}

bool MtpDrafter::is_hc8_matrix(const Tensor& t) {
    return t.kind == "bf16" && t.name.find("hyper_connection") != std::string::npos &&
           t.name.find("input_mix_weight_") != std::string::npos && (uint64_t) t.rows * (uint64_t) t.cols * 2 == t.bytes;
}

bool MtpDrafter::plan_bytes(const MtpFiles& files, const ModelGeometry& g, uint64_t& out, std::string& err) {
    uint64_t dense = files.dense.size();
    const int qm = mtp_quant_mode();
    if (basalt::kernels::hc8_only() || qm != 0) {   // the dense blob without hc8 matrices and with optional Q8_0 quant
        std::vector<Tensor> tensors;
        if (!parse_index(files.index, tensors, err)) return false;
        uint64_t kept = 0;
        for (const Tensor& t : tensors) {
            if (basalt::kernels::hc8_only() && is_hc8_matrix(t)) continue;
            const uint64_t b = mtp_quant_dense_tensor(t.name, t.kind, t.cols)
                                   ? (uint64_t) t.rows * (uint64_t) (t.cols / 32) * 34ull
                                   : t.bytes;
            kept = ((kept + 255) & ~(uint64_t) 255) + b;
        }
        dense = kept;
    }
    MtpFiles eff = files;
    if (qm != 0 && eff.expert_gu_type == 30 && eff.expert_up_type == 30 && eff.expert_d_type == 30) {
        eff.expert_gu_type = eff.expert_up_type = eff.expert_d_type = qm;
    }
    out = dense + (uint64_t) g.n_expert * mtp_expert_blob_bytes(eff, g.n_embd, g.n_ff);
    return true;
}

ModelGeometry MtpDrafter::draft_geometry(const MtpFiles& files, const ModelGeometry& g) {
    ModelGeometry d = g;
    const uint64_t blob = mtp_expert_blob_bytes(files, g.n_embd, g.n_ff);
    if (blob > 0 && files.experts.size() >= blob) d.n_expert = (int64_t) (files.experts.size() / blob);
    return d;
}

}
