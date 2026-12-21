"""MixH calibration, source scale and complete checkpoint regression tests on CPU."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen3MoeConfig

from ..e2e_diag_reconstruction.core.moe_semantic_hif4 import qdq_native_nvfp4
from ..fixed_rotations import apply_mixh, mixh_matrix, mixh_operand
from .calibration import gptq
from .checkpoint import Checkpoint
from .layers import Projection, TextBlocks
from .mixh import check_options, validate_config
from .mixh_convert import convert
from .mixh_fit import fit_group, native_multipliers
from .unpair import rotation


def source(folder):
    """One Qwen3 MoE layer, two routed experts and real ModelOpt tensor layouts."""
    folder.mkdir()
    config = Qwen3MoeConfig(vocab_size=8, hidden_size=64, num_hidden_layers=1,
                            num_attention_heads=2, num_key_value_heads=2,
                            moe_intermediate_size=64, num_experts=2, num_experts_per_tok=1)
    config.save_pretrained(folder)
    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0, "a": 1, "b": 2}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]").save_pretrained(folder)
    gen = torch.Generator().manual_seed(23)
    layer = "model.layers.0."
    values = {"model.embed_tokens.weight": torch.randn(8, 64, generator=gen).bfloat16(),
              layer + "mlp.gate.weight": torch.randn(2, 64, generator=gen).bfloat16(),
              layer + "input_layernorm.weight": torch.ones(64).bfloat16(),
              layer + "post_attention_layernorm.weight": torch.ones(64).bfloat16(),
              layer + "self_attn.q_norm.weight": torch.ones(32).bfloat16(),
              layer + "self_attn.k_norm.weight": torch.ones(32).bfloat16()}
    names = [f"self_attn.{p}_proj" for p in ("q", "k", "v", "o")]
    names += [f"mlp.experts.{i}.{p}_proj" for i in (0, 1) for p in ("gate", "up", "down")]
    for suffix in names:
        name = layer + suffix
        values[name + ".weight"] = torch.randint(256, (64, 32), dtype=torch.uint8, generator=gen)
        values[name + ".weight_scale"] = torch.ones(64, 4).to(torch.float8_e4m3fn)
        values[name + ".weight_scale_2"] = torch.tensor(.03125)
        values[name + ".input_scale"] = torch.tensor(.25 if suffix.endswith("1.down_proj") else .125)
    shard = "model-00001-of-00001.safetensors"
    save_file(values, folder / shard)
    (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": dict.fromkeys(values, shard)}))
    (folder / "hf_quant_config.json").write_text(json.dumps({"quantization": {"quant_algo": "NVFP4", "group_size": 16}}))


class MixHConversionTest(unittest.TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.src = self.root / "nv"
        source(self.src)

    def test_invalid_options(self):
        for args in (("mixh", "a", None), ("mixh_gptq", None, None),
                     ("mixh_gptq", "a", .1), ("mixh_unpair_gptq", "xr", 0),
                     ("mixh_unpair_gptq", "a", float("nan"))):
            with self.subTest(args=args), self.assertRaises(ValueError):
                check_options(*args)
        with self.assertRaises(ValueError):
            convert(self.src, self.root / "direct", "mixh", smoke_text="a b")
        with self.assertRaises(ValueError):
            convert(self.src, self.root / "gptq", "mixh_gptq", stats="xr")

    def test_statistics_and_weight_direction(self):
        self.assertTrue(torch.equal(rotation("mxfp4", "cpu"), mixh_matrix()))
        gen = torch.Generator().manual_seed(125)
        xs = [torch.randn(n, 64, generator=gen).bfloat16() for n in (45, 65)]
        a = [mixh_operand(x).float() for x in xs]
        with Checkpoint(self.src) as ck:
            for unpair in (False, True):
                for stats in ("a", "xr"):
                    method = "mixh_unpair_gptq" if unpair else "mixh_gptq"
                    node = Projection(ck, "model.layers.0.self_attn.q_proj", "cpu")
                    z = a if stats == "a" else [apply_mixh(x) for x in xs]
                    w = node.weight.detach().clone()
                    target = apply_mixh(w)
                    multipliers = native_multipliers(node, ck)
                    if unpair:
                        # Independent ridge solve in output space, with the paired weight as prior.
                        s = torch.cat([qdq_native_nvfp4(x, multipliers[node.name]) for x in xs])
                        parts = []
                        for ab, sb, wb, prior in zip(torch.cat(a).chunk(2, 1), s.chunk(2, 1),
                                                     w.chunk(2, 1), target.chunk(2, 1), strict=True):
                            g = ab.T @ ab
                            lam = .01 * g.diag().mean()
                            rhs = ab.T @ sb.float() @ wb.float().T + lam * prior.T
                            parts.append(torch.linalg.solve(g + lam * torch.eye(32), rhs).T)
                        target = torch.cat(parts, 1)
                    expected = gptq(target, z, "mxfp4").weights[0]
                    report = fit_group([node], xs, "mxfp4", method, stats=stats,
                                       eta=.01 if unpair else None, multipliers=multipliers)
                    self.assertEqual(report["tokens"], 110)
                    self.assertTrue(torch.equal(expected, node.weight))
                    self.assertTrue(torch.equal(node(xs[0]), torch.nn.functional.linear(a[0].bfloat16(), expected)))

    def test_model_roundtrip(self):
        with Checkpoint(self.src) as ck:
            layer = TextBlocks(ck, "cpu").load(0)
            scales = native_multipliers(layer, ck)
            for i in (0, 1):
                self.assertEqual(scales[f"model.layers.0.mlp.experts.{i}.down_proj"].item(), 4.)
            for method, stats, eta in (("mixh", None, None), ("mixh_gptq", "xr", None),
                                       ("mixh_unpair_gptq", "a", .01)):
                output = self.root / method
                convert(self.src, output, method, smoke_text="a b a b" if stats else None)
                spec = json.loads((output / "config.json").read_text())["quantization_config"]
                validate_config(spec)
                self.assertEqual(set(spec["nvfp4"]), ck.native)
                info = json.loads((output / "conversion.json").read_text())
                for data in (spec, info):
                    self.assertEqual((data["stats"], data["eta"]), (stats, eta))
                self.assertEqual(info["converted_projections"], 10)
                self.assertEqual(info["qualification"], stats is not None)
                if stats:
                    self.assertEqual(info["gptq_input"], "Q_MXFP4(XR)" if stats == "a" else "XR")
                    explicit = self.root / (method + "_explicit")
                    convert(self.src, explicit, method, stats=stats, eta=eta, smoke_text="a b a b")
                    control = json.loads((explicit / "conversion.json").read_text())
                    self.assertEqual(info["groups"], control["groups"])
                    self.assertEqual(info["shards_sha256"], control["shards_sha256"])
                    self.assertEqual({n for record in info["groups"] for n in record["names"]}, ck.native)
                    self.assertTrue(all(r["tokens"] == 4 for r in info["groups"]))
                index = json.loads((output / "model.safetensors.index.json").read_text())["weight_map"]
                tensors = {}
                for file in set(index.values()):
                    tensors.update(load_file(output / file))
                self.assertEqual(tensors.keys(), index.keys())
                for key, tensor in tensors.items():
                    name = key.removesuffix(".weight")
                    if name not in ck.native:
                        self.assertTrue(torch.equal(tensor, ck.tensor(key)))
                    elif not stats:
                        weight = Projection(ck, name, "cpu").weight
                        self.assertTrue(torch.equal(tensor, mixh_operand(weight)))
                with self.assertRaises(FileExistsError):
                    convert(self.src, output, "mixh")


if __name__ == "__main__":
    unittest.main()
