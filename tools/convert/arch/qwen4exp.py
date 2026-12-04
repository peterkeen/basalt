"""Flash-Next, Qwen4-MoE, and Qwen4-35B-A3B (`qwen4exp` architecture)."""
from __future__ import annotations

import dataclasses
import re
from pathlib import Path

from . import Arch, register

LICENSE_TEXT = (Path(__file__).resolve().parent.parent / "qwen-community-license-1.0.txt").read_text(encoding="utf-8")

# float form the engine reads each dense tensor in; other forms are converted and recorded in meta.conversions:
#   F32 -> BF16 when exactly BF16 (low 16 bits zero)              exact, by default
#   other F32, F16 or quantized -> BF16                           rounds (nearest-even): only with --compat-bf16
#   F32 -> F16 (ple_conv1d)                                       index kind 3, narrowed by the loader
#   F16 / BF16 -> F32                                             exact widening
# tensors not listed are written as stored (floats) or served from the `gguf` section (quantized or 2-D BF16 projections)
FORM = {
    "ffn_gate_inp.weight": "BF16", "ffn_gate_inp_shexp.weight": "BF16",
    "hc_attn_down.weight": "BF16", "hc_attn_up.weight": "BF16", "hc_attn_inject.weight": "BF16",
    "hc_ffn_down.weight": "BF16", "hc_ffn_up.weight": "BF16", "hc_ffn_inject.weight": "BF16",
    "output_hc_down.weight": "BF16", "output_hc_up.weight": "BF16",
    "indexer.k_proj.weight": "BF16", "indexer.q_proj.weight": "BF16",
    "ssm_alpha.weight": "BF16", "ssm_beta.weight": "BF16",
    "ple_key.weight": "BF16", "ple_value.weight": "BF16", "ple_conv1d.weight": "F16",
    "attn_q_norm.weight": "F32", "attn_k_norm.weight": "F32", "hc_attn_norm.weight": "F32",
    "hc_ffn_norm.weight": "F32", "output_hc_norm.weight": "F32", "indexer.q_norm.weight": "F32",
    "indexer.k_norm.weight": "F32", "ple_norm_conv.weight": "F32", "ple_norm_key.weight": "F32",
    "ple_norm_query.weight": "F32", "ssm_a": "F32", "ssm_conv1d.weight": "F32", "ssm_dt.bias": "F32",
    "ssm_norm.weight": "F32",
}
# PLE key encodings the engine reads natively; other quantized keys need --compat-bf16
NATIVE_PLE_KEY = {"Q2_0", "Q8_0"}


class Qwen4Exp(Arch):
    name = "qwen4exp"
    form_table = FORM
    # the PLE table comes from the `gguf` section, never the dense pool
    not_in_dense = frozenset({"per_layer_token_embd.weight"})
    sampling_kv = {"general.sampling.temp": 1.0, "general.sampling.top_p": 0.95, "general.sampling.top_k": 20}

    def native(self, name, type_name):
        return self.form_of(name) is None or (re.fullmatch(r"blk\.\d+\.ple_key\.weight", name) is not None and type_name in NATIVE_PLE_KEY)

    def split_source(self, model, kv):
        """llama.cpp's converter writes the matmuls that read one input as one weight [a | b] (rows of a, then rows of b) when the
        checkpoint is not pre-quantized: `attn_qkv_gate`, `ssm_beta_alpha`, `hc_attn_down_inject`, `hc_ffn_down_inject`. The pack
        keeps them apart as Flash-Next's GGUFs did: each half is the rows of the merged tensor, a view of the same bytes."""
        S = int(kv.get("qwen4exp.ssm.state_size", 0))
        k_heads, v_heads = int(kv.get("qwen4exp.ssm.group_count", 0)), int(kv.get("qwen4exp.ssm.time_step_rank", 0))
        lowrank, hc = int(kv.get("qwen4exp.hyper_connection.low_rank", 0)), int(kv.get("qwen4exp.hyper_connection.count", 0))
        halves = {"attn_qkv_gate": (("attn_qkv", 2 * k_heads * S + v_heads * S), ("attn_gate", v_heads * S)),
                  "ssm_beta_alpha": (("ssm_beta", v_heads), ("ssm_alpha", v_heads)),
                  "hc_attn_down_inject": (("hc_attn_down", lowrank), ("hc_attn_inject", hc)),
                  "hc_ffn_down_inject": (("hc_ffn_down", lowrank), ("hc_ffn_inject", hc))}
        where = {}
        for name, (g, t, p) in model.where.items():
            m = re.fullmatch(r"(blk\.\d+\.)(attn_qkv_gate|ssm_beta_alpha|hc_attn_down_inject|hc_ffn_down_inject)\.weight", name)
            if m is None:
                where[name] = (g, t, p)
                continue
            from model_sections import ConvertError
            rows = t.shape[1] if len(t.shape) == 2 else 0
            parts = halves[m.group(2)]
            if rows != sum(r for _, r in parts) or t.expected_bytes() is None or t.expected_bytes() % rows:
                raise ConvertError(f"{name}: [{', '.join(str(d) for d in t.shape)}] does not hold {parts[0][1]} + {parts[1][1]} rows "
                                   f"(check the ssm, hyper_connection keys)")
            row_bytes = t.expected_bytes() // rows
            at = 0
            for part, n in parts:
                where[m.group(1) + part + ".weight"] = (g, dataclasses.replace(
                    t, name=m.group(1) + part + ".weight", shape=[t.shape[0], n], offset=t.offset + at * row_bytes), p)
                at += n
        model.where.clear()
        model.where.update(where)

    def extract_source_mtp(self, model, kv: dict, compat_bf16: bool = False, keep_mtp: bool = True):
        """When a GGUF bundles `qwen4exp.nextn_predict_layers` at `blk.<trunk>..`, strip those blocks from the trunk metadata and
        `model.where`, and (when `keep_mtp` is true) expose the MTP block as `mtp/*` sections without quantizing its weights."""
        n_mtp = int(kv.get("qwen4exp.nextn_predict_layers") or 0)
        if n_mtp <= 0:
            return None
        from model_sections import ConvertError, GgufMtp
        total_blocks = int(kv.get("qwen4exp.block_count") or 0)
        trunk = total_blocks - n_mtp
        if trunk <= 0:
            raise ConvertError(f"qwen4exp.block_count ({total_blocks}) <= nextn_predict_layers ({n_mtp})")
        mtp_tensors = {}
        kept = {}
        for name, entry in model.where.items():
            m = re.match(r"^blk\.(\d+)\.(.+)$", name)
            if m and int(m.group(1)) >= trunk:
                if int(m.group(1)) == trunk:
                    mtp_tensors[m.group(2)] = entry
                continue
            kept[name] = entry
        model.where.clear()
        model.where.update(kept)
        kv["qwen4exp.block_count"] = trunk
        kv.pop("qwen4exp.nextn_predict_layers", None)
        for list_key in ("qwen4exp.attention.recurrent_layers", "qwen4exp.attention.compress_ratios"):
            if isinstance(kv.get(list_key), list) and len(kv[list_key]) == total_blocks:
                kv[list_key] = kv[list_key][:trunk]
        if not keep_mtp or not mtp_tensors:
            return None
        return GgufMtp(model, trunk, mtp_tensors, compat_bf16=compat_bf16)

    def license(self, kv):
        """The model's license, with its full text when Qwen Community License applies, or Apache-2.0 when declared."""
        spdx = (kv.get("general.license") or "").strip()
        if spdx.lower() in ("apache-2.0", "apache 2.0"):
            lic = {"name": "Apache License 2.0", "spdx": "Apache-2.0"}
        else:
            lic = {"name": "Qwen Community License 1.0", "text": LICENSE_TEXT}
        if kv.get("general.quantized_by"):
            lic["quantized_by"] = kv["general.quantized_by"]
        return lic

    def default_name(self, first_gguf, kv, sections_from=False):
        stem = re.sub(r"-\d{5}-of-\d{5}\.gguf$|\.gguf$", "", Path(first_gguf).name)
        gname = (kv or {}).get("general.name") or ""
        if gname and gname != "Qwen3.8-Flash-Next":
            suffix = stem[len(gname):].lstrip("-_ ") if stem.startswith(gname) else stem
            return f"{gname} {suffix}".strip() if suffix else gname
        if sections_from:
            return "Qwen3.8-Flash-Next " + Path(first_gguf).name.split("Next-")[-1].split("-0000")[0]
        return "Qwen3.8-Flash-Next IQ3_XXS"


register(Qwen4Exp())
