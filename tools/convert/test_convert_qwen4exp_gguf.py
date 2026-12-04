"""GGUF -> .basalt conversion tests for Qwen4 (`qwen4exp`): merged weights split back, BF16 projection layers kept native in
`gguf` without pack-time quantization, embedded `blk.<L>` MTP extracted without quantization, and Apache-2.0 license metadata.

    python3 -m unittest discover -s tools/convert -p 'test_convert_qwen4exp_gguf.py'
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import arch as A  # noqa: E402
import convert  # noqa: E402
import ggufq  # noqa: E402
import hc8 as H  # noqa: E402
import model_sections as S  # noqa: E402
from gguf_reader import TensorInfo  # noqa: E402
from gguf_writer import GGUFWriter  # noqa: E402
from model_file import ModelFile  # noqa: E402

KV = {
    "qwen4exp.ssm.state_size": 8,
    "qwen4exp.ssm.group_count": 2,
    "qwen4exp.ssm.time_step_rank": 4,
    "qwen4exp.hyper_connection.low_rank": 6,
    "qwen4exp.hyper_connection.count": 4,
}


class FakeModel:
    def __init__(self, tensors):
        self.where = {t.name: (None, t, Path("a.gguf")) for t in tensors}


class SplitMergedTest(unittest.TestCase):
    def split(self, tensors):
        model = FakeModel(tensors)
        A.for_architecture("qwen4exp").split_source(model, dict(KV))
        return {n: (t.shape, t.offset, t.type_name) for n, (_, t, _) in model.where.items()}

    def test_each_merged_weight_is_two_views_of_its_rows(self):
        conv, value = 2 * 2 * 8 + 4 * 8, 4 * 8
        got = self.split([
            TensorInfo("blk.0.attn_qkv_gate.weight", [64, conv + value], 8, "Q8_0", 1000),
            TensorInfo("blk.0.ssm_beta_alpha.weight", [64, 8], 30, "BF16", 5000),
            TensorInfo("blk.3.hc_attn_down_inject.weight", [96, 10], 30, "BF16", 7000),
            TensorInfo("blk.3.hc_ffn_down_inject.weight", [96, 10], 30, "BF16", 9000),
            TensorInfo("blk.3.attn_q.weight", [64, 16], 30, "BF16", 11000),
        ])
        row_q8 = 64 // 32 * 34
        self.assertEqual(got["blk.0.attn_qkv.weight"], ([64, conv], 1000, "Q8_0"))
        self.assertEqual(got["blk.0.attn_gate.weight"], ([64, value], 1000 + conv * row_q8, "Q8_0"))
        self.assertEqual(got["blk.0.ssm_beta.weight"], ([64, 4], 5000, "BF16"))
        self.assertEqual(got["blk.0.ssm_alpha.weight"], ([64, 4], 5000 + 4 * 64 * 2, "BF16"))
        self.assertEqual(got["blk.3.hc_attn_down.weight"], ([96, 6], 7000, "BF16"))
        self.assertEqual(got["blk.3.hc_attn_inject.weight"], ([96, 4], 7000 + 6 * 96 * 2, "BF16"))
        self.assertEqual(got["blk.3.hc_ffn_inject.weight"], ([96, 4], 9000 + 6 * 96 * 2, "BF16"))
        self.assertEqual(got["blk.3.attn_q.weight"], ([64, 16], 11000, "BF16"))
        self.assertFalse([n for n in got if n.endswith(("attn_qkv_gate.weight", "ssm_beta_alpha.weight", "down_inject.weight"))])

    def test_a_merged_weight_of_the_wrong_height_is_refused(self):
        with self.assertRaises(S.ConvertError):
            self.split([TensorInfo("blk.0.ssm_beta_alpha.weight", [64, 9], 30, "BF16", 0)])

    def test_flash_nexts_unmerged_tensors_are_untouched(self):
        t = [TensorInfo("blk.0.attn_qkv.weight", [64, 48], 8, "Q8_0", 0),
             TensorInfo("blk.0.attn_gate.weight", [64, 32], 8, "Q8_0", 99)]
        self.assertEqual(set(self.split(t)), {"blk.0.attn_qkv.weight", "blk.0.attn_gate.weight"})


def _add_bf16(gw: GGUFWriter, name: str, arr_f32: np.ndarray, shape: list[int]) -> bytes:
    raw = ggufq.quantize(arr_f32.astype(np.float32), ggufq.GGMLQuantizationType.BF16).tobytes()
    gw.add_raw(name, shape, "BF16", raw)
    return raw


def _add_f32(gw: GGUFWriter, name: str, arr_f32: np.ndarray, shape: list[int]) -> None:
    gw.add_raw(name, shape, "F32", np.ascontiguousarray(arr_f32, dtype="<f4").tobytes())


class Bf16AndEmbeddedMtpPackTest(unittest.TestCase):
    """End-to-end GGUF -> .basalt test with BF16 trunk projections and an embedded BF16 blk.1 MTP layer."""

    def test_bf16_layers_and_embedded_mtp_are_preserved_without_quantization(self):
        rng = np.random.default_rng(42)
        h, ff, ne, hc, lr = 32, 32, 4, 4, 32
        hcn = hc * h
        gw = GGUFWriter()
        gw.add("general.architecture", "qwen4exp")
        gw.add("general.name", "Qwen4-35B-A3B")
        gw.add("general.license", "apache-2.0")
        gw.add("general.quantized_by", "Unsloth")
        gw.add("qwen4exp.block_count", 2, "u32")                 # 1 trunk block (blk.0) + 1 MTP block (blk.1)
        gw.add("qwen4exp.nextn_predict_layers", 1, "u32")
        gw.add("qwen4exp.attention.recurrent_layers", [False, False], "array:bool")
        gw.add("qwen4exp.attention.compress_ratios", [4, 4], "array:u32")
        gw.add("qwen4exp.hyper_connection.low_rank", lr, "u32")
        gw.add("qwen4exp.hyper_connection.count", hc, "u32")
        gw.add("tokenizer.ggml.tokens", ["a", "b", "c", "d"])

        # Top-level
        emb_raw = _add_bf16(gw, "token_embd.weight", rng.standard_normal((4, h)), [h, 4])
        out_raw = _add_bf16(gw, "output.weight", rng.standard_normal((4, h)), [h, 4])
        gw.add_f32("output_hc_norm.weight", np.ones((hcn,), dtype=np.float32))
        _add_bf16(gw, "output_hc_down.weight", rng.integers(-4, 5, size=(lr, hcn)).astype(np.float32), [hcn, lr])
        _add_bf16(gw, "output_hc_up.weight", rng.integers(-4, 5, size=(hcn, lr)).astype(np.float32), [lr, hcn])

        # Trunk blk.0 (BF16 projections)
        q_raw = _add_bf16(gw, "blk.0.attn_q.weight", rng.standard_normal((64, h)), [h, 64])
        k_raw = _add_bf16(gw, "blk.0.attn_k.weight", rng.standard_normal((32, h)), [h, 32])
        v_raw = _add_bf16(gw, "blk.0.attn_v.weight", rng.standard_normal((32, h)), [h, 32])
        o_raw = _add_bf16(gw, "blk.0.attn_output.weight", rng.standard_normal((h, 32)), [32, h])
        gw.add_f32("blk.0.attn_q_norm.weight", np.ones((16,), dtype=np.float32))
        gw.add_f32("blk.0.attn_k_norm.weight", np.ones((16,), dtype=np.float32))
        gw.add_f32("blk.0.hc_attn_norm.weight", np.ones((hcn,), dtype=np.float32))
        gw.add_f32("blk.0.hc_ffn_norm.weight", np.ones((hcn,), dtype=np.float32))
        _add_bf16(gw, "blk.0.hc_attn_down_inject.weight", rng.integers(-4, 5, size=(lr + hc, hcn)).astype(np.float32), [hcn, lr + hc])
        _add_bf16(gw, "blk.0.hc_attn_up.weight", rng.integers(-4, 5, size=(hcn, lr)).astype(np.float32), [lr, hcn])
        _add_bf16(gw, "blk.0.hc_ffn_down_inject.weight", rng.integers(-4, 5, size=(lr + hc, hcn)).astype(np.float32), [hcn, lr + hc])
        _add_bf16(gw, "blk.0.hc_ffn_up.weight", rng.integers(-4, 5, size=(hcn, lr)).astype(np.float32), [lr, hcn])
        _add_f32(gw, "blk.0.ffn_gate_inp.weight", rng.integers(-4, 5, size=(ne, h)).astype(np.float32), [h, ne])
        gw.add_f32("blk.0.ffn_gate_inp_shexp.weight", rng.integers(-4, 5, size=(h,)).astype(np.float32))
        sg_raw = _add_bf16(gw, "blk.0.ffn_gate_shexp.weight", rng.standard_normal((ff, h)), [h, ff])
        _add_bf16(gw, "blk.0.ffn_up_shexp.weight", rng.standard_normal((ff, h)), [h, ff])
        _add_bf16(gw, "blk.0.ffn_down_shexp.weight", rng.standard_normal((h, ff)), [ff, h])
        for role, sh in (("gate", [h, ff, ne]), ("up", [h, ff, ne]), ("down", [ff, h, ne])):
            _add_bf16(gw, f"blk.0.ffn_{role}_exps.weight", rng.standard_normal((ne, sh[1], sh[0])), sh)

        # Embedded MTP blk.1 (all BF16 matrices + F32 norms)
        eh_arr = rng.standard_normal((h, 2 * h)).astype(np.float32)
        eh_raw = _add_bf16(gw, "blk.1.nextn.eh_proj.weight", eh_arr, [2 * h, h])
        gw.add_f32("blk.1.nextn.enorm.weight", np.full((h,), 1.5, dtype=np.float32))
        gw.add_f32("blk.1.nextn.hnorm.weight", np.full((hcn,), 1.25, dtype=np.float32))
        gw.add_f32("blk.1.nextn.hc_head_norm.weight", np.ones((hcn,), dtype=np.float32))
        _add_bf16(gw, "blk.1.nextn.hc_head_down.weight", rng.integers(-3, 4, size=(lr, hcn)).astype(np.float32), [hcn, lr])
        _add_bf16(gw, "blk.1.nextn.hc_head_up.weight", rng.integers(-3, 4, size=(hcn, lr)).astype(np.float32), [lr, hcn])
        gw.add_f32("blk.1.hc_attn_norm.weight", np.ones((hcn,), dtype=np.float32))
        gw.add_f32("blk.1.hc_ffn_norm.weight", np.ones((hcn,), dtype=np.float32))
        _add_bf16(gw, "blk.1.hc_attn_down_inject.weight", rng.integers(-3, 4, size=(lr + hc, hcn)).astype(np.float32), [hcn, lr + hc])
        _add_bf16(gw, "blk.1.hc_attn_up.weight", rng.integers(-3, 4, size=(hcn, lr)).astype(np.float32), [lr, hcn])
        _add_bf16(gw, "blk.1.hc_ffn_down_inject.weight", rng.integers(-3, 4, size=(lr + hc, hcn)).astype(np.float32), [hcn, lr + hc])
        _add_bf16(gw, "blk.1.hc_ffn_up.weight", rng.integers(-3, 4, size=(hcn, lr)).astype(np.float32), [lr, hcn])
        mq_raw = _add_bf16(gw, "blk.1.attn_q.weight", rng.standard_normal((64, h)), [h, 64])
        _add_bf16(gw, "blk.1.attn_k.weight", rng.standard_normal((32, h)), [h, 32])
        _add_bf16(gw, "blk.1.attn_v.weight", rng.standard_normal((32, h)), [h, 32])
        _add_bf16(gw, "blk.1.attn_output.weight", rng.standard_normal((h, 32)), [32, h])
        gw.add_f32("blk.1.attn_q_norm.weight", np.ones((16,), dtype=np.float32))
        gw.add_f32("blk.1.attn_k_norm.weight", np.ones((16,), dtype=np.float32))
        gw.add_f32("blk.1.indexer.q_norm.weight", np.ones((16,), dtype=np.float32))
        gw.add_f32("blk.1.indexer.k_norm.weight", np.ones((16,), dtype=np.float32))
        _add_bf16(gw, "blk.1.indexer.q_proj.weight", rng.standard_normal((32, h)), [h, 32])
        _add_bf16(gw, "blk.1.indexer.k_proj.weight", rng.standard_normal((16, h)), [h, 16])
        _add_f32(gw, "blk.1.ffn_gate_inp.weight", rng.integers(-3, 4, size=(ne, h)).astype(np.float32), [h, ne])
        _add_f32(gw, "blk.1.ffn_gate_inp_shexp.weight", rng.integers(-3, 4, size=(1, h)).astype(np.float32), [h, 1])
        _add_bf16(gw, "blk.1.ffn_gate_shexp.weight", rng.standard_normal((ff, h)), [h, ff])
        _add_bf16(gw, "blk.1.ffn_up_shexp.weight", rng.standard_normal((ff, h)), [h, ff])
        _add_bf16(gw, "blk.1.ffn_down_shexp.weight", rng.standard_normal((h, ff)), [ff, h])
        mtp_exps = {}
        for role, sh in (("gate", [h, ff, ne]), ("up", [h, ff, ne]), ("down", [ff, h, ne])):
            mtp_exps[role] = _add_bf16(gw, f"blk.1.ffn_{role}_exps.weight", rng.standard_normal((ne, sh[1], sh[0])), sh)

        orig = (convert.load_vision_helper, convert.export_tokenizer)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tdir = Path(tmp)
                gguf_path = gw.write(tdir / "Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00001.gguf")
                out_path = tdir / "out.basalt"
                convert.load_vision_helper = lambda: None
                def fake_tok(_, out_d):
                    d = Path(out_d) / "tokenizer"
                    d.mkdir(parents=True, exist_ok=True)
                    (d / "vocab.json").write_bytes(b'{"a":0}')
                    (d / "tokenizer.json").write_bytes(b'{"pre": "qwen4"}')
                    return sorted(d.iterdir())
                convert.export_tokenizer = fake_tok

                a = type("A", (), dict(
                    gguf=[str(gguf_path)], mmproj=None, out=str(out_path), mtp_source=None, mtp_dense=None,
                    draft_vocab=None, name=None, compat_bf16=False, no_vision=True, force=True, sections_from=None,
                    dspark=None, dry_run=False,
                ))()
                a.name = A.for_architecture("qwen4exp").default_name(gguf_path, {"general.name": "Qwen4-35B-A3B"})
                self.assertEqual(a.name, "Qwen4-35B-A3B UD-Q8_K_XL")
                convert.convert(a)

                mf = ModelFile(str(out_path))
                for sec in mf.names():
                    self.assertTrue(mf.verify(sec), sec)
                meta = json.loads(mf.read("meta"))

                # 1. Trunk metadata normalized: blk.1 stripped from trunk, block_count == 1, Apache-2.0 license
                self.assertEqual(meta["gguf_kv"]["qwen4exp.block_count"], 1)
                self.assertNotIn("qwen4exp.nextn_predict_layers", meta["gguf_kv"])
                self.assertEqual(meta["gguf_kv"]["qwen4exp.attention.recurrent_layers"], [False])
                self.assertEqual(meta["gguf_kv"]["qwen4exp.attention.compress_ratios"], [4])
                self.assertEqual(meta["license"]["spdx"], "Apache-2.0")
                self.assertFalse([n for n in meta["tensors"] if n.startswith("blk.1.")])

                # 2. BF16 trunk projections stay native BF16 in `gguf` (0 bytes in `dense`, 0 quantization!)
                dense_rows = {l.split()[0]: l.split() for l in mf.read("dense.index").decode().splitlines()
                              if l and not l.startswith("#")}
                gguf_sec = mf.read("gguf")
                for name, want_raw in (
                    ("blk.0.attn_q.weight", q_raw),
                    ("blk.0.attn_k.weight", k_raw),
                    ("blk.0.attn_v.weight", v_raw),
                    ("blk.0.attn_output.weight", o_raw),
                    ("blk.0.ffn_gate_shexp.weight", sg_raw),
                    ("token_embd.weight", emb_raw),
                    ("output.weight", out_raw),
                ):
                    self.assertEqual(dense_rows[name][4], "0", f"{name} must not be duplicated in dense")
                    ti = meta["tensors"][name]
                    self.assertEqual((ti["type"], ti["type_id"]), ("BF16", 30))
                    self.assertEqual(gguf_sec[ti["offset"]:ti["offset"] + ti["bytes"]], want_raw)

                # 3. Embedded MTP (`blk.1`) extracted with BF16 projections, BF16 experts, and hc8 entries
                self.assertEqual(meta["mtp"]["from"], "gguf blk.1")
                self.assertEqual(meta["mtp"]["expert_format"], "bf16")
                self.assertEqual((meta["mtp"]["expert_gu_type"], meta["mtp"]["expert_d_type"]), (30, 30))
                mtp_idx = {l.split()[0]: l.split() for l in mf.read("mtp/dense.index").decode().splitlines() if l}
                mtp_dense = mf.read("mtp/dense")
                self.assertEqual(mtp_idx["self_attn.q_proj.weight"][1], "bf16")
                q_off, q_nb = int(mtp_idx["self_attn.q_proj.weight"][4]), int(mtp_idx["self_attn.q_proj.weight"][5])
                self.assertEqual(mtp_dense[q_off:q_off + q_nb], mq_raw)
                # eh_proj halves match bit-for-bit without quantization
                eh2d = np.frombuffer(eh_raw, dtype=np.uint8).reshape(h, 2 * h * 2)
                fe_off, fe_nb = int(mtp_idx["fc_embedding.weight"][4]), int(mtp_idx["fc_embedding.weight"][5])
                fh_off, fh_nb = int(mtp_idx["fc_hidden.weight"][4]), int(mtp_idx["fc_hidden.weight"][5])
                self.assertEqual(mtp_dense[fe_off:fe_off + fe_nb], np.ascontiguousarray(eh2d[:, :h * 2]).tobytes())
                self.assertEqual(mtp_dense[fh_off:fh_off + fh_nb], np.ascontiguousarray(eh2d[:, h * 2:]).tobytes())
                # enorm kept exact 1.5 (no extra +1.0)
                en_off, en_nb = int(mtp_idx["pre_fc_norm_embedding.weight"][4]), int(mtp_idx["pre_fc_norm_embedding.weight"][5])
                np.testing.assert_array_equal(np.frombuffer(mtp_dense[en_off:en_off + en_nb], dtype="<f4"),
                                              np.full((h,), 1.5, dtype=np.float32))
                # MTP experts match exact BF16 [gate | up | down] concatenation
                want_exp = np.concatenate([np.frombuffer(mtp_exps[r], dtype=np.uint8).reshape(ne, -1)
                                           for r in ("gate", "up", "down")], axis=1).tobytes()
                self.assertEqual(mf.read("mtp/experts"), want_exp)
                # hc8 includes both trunk and mtp.* hyper-connection entries
                hc8_entries = H.read_table(mf.read("hc8"))
                self.assertIn("blk.0.hc_attn_down.weight", hc8_entries)
                self.assertIn("mtp.attn_hyper_connection.input_mix_weight_down.weight", hc8_entries)
                self.assertIn("mtp.hyper_connection_mixer.input_mix_weight_up.weight", hc8_entries)
        finally:
            convert.load_vision_helper, convert.export_tokenizer = orig


if __name__ == "__main__":
    unittest.main()
