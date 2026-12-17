"""Small CPU checks called by manual_check.py after it selects local sd-scripts."""
from __future__ import annotations

from hashlib import sha256
import json
from unittest import TestCase
from unittest.mock import patch

import torch
from safetensors import safe_open
from torch import nn
from torch.utils.checkpoint import checkpoint

from dataset import load_batch
from lora_adapter import create_adapter, export_adapter
from lora_condition import load_condition
from lora_export import export_pair
from lora_state import VERSION, make_optimizer, restore_state, save_state
from manual_captions import CPUEncoder
from trainer import Run, accumulate, resolve_resume, train


class MossImageBlock(nn.Module):
    """Only the class name and projection paths matter for sd-scripts discovery."""
    def __init__(self):
        super().__init__()
        self.proj = nn.ModuleDict({key: nn.Linear(4, 4, bias=False) for key in "qkvo"})
        self.proj["ffn_up_gate"] = nn.Linear(4, 8, bias=False)
        self.proj["ffn_down"] = nn.Linear(4, 4, bias=False)

    def forward(self, x):
        p = self.proj
        x = x + p.o(p.q(x) + p.k(x) + p.v(x))
        up, gate = p.ffn_up_gate(x).chunk(2, -1)
        return x + p.ffn_down(up * gate)


class TinyDiT(nn.Module):
    device = torch.device("cpu")

    def __init__(self):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(12)
            self.layers = nn.ModuleList([MossImageBlock()])
            self.text_embedder = nn.Linear(4, 4)

    def predict(self, x_t, sigma, context, mask):
        self.condition = context, mask
        x = context[:, :, :4].float().mean(1)
        # As in MOSS, checkpointing must work even when no input needs gradients.
        y = checkpoint(self.layers[0], x, use_reentrant=False)
        return y.mean(1).view(-1, 1, 1, 1).expand_as(x_t)


def check_lora(table, names, entries, config):
    check = TestCase()
    k = config["vectors"]
    target = "attention" if k == 1 else "all"
    c = dict(config, lora_rank=2, lora_alpha=1.5, lora_target=target, lora_steps=3,
             lora_lr=0.001, lora_weight_decay=0.01, lora_optimizer="AdamW")
    original_bytes = table.read_bytes()
    with check.assertRaises(ValueError):
        load_condition(table, [*names, "missing"])
    # Request rows in reverse vocabulary order, then batch in the original order.
    weight, info = load_condition(table, [name.replace("_", " ") for name in names[::-1]])
    with safe_open(str(table), framework="pt", device="cpu") as source:
        expected = source.get_tensor("weight").reshape(len(names), k, 4096)
    check.assertEqual(info["keywords"], names[::-1])
    check.assertEqual(info["sha256"], sha256(original_bytes).hexdigest())
    check.assertTrue(torch.equal(weight, expected.flip(0)) and weight.dtype == torch.float32)
    check.assertFalse(weight.requires_grad)
    batch = [(len(names) - 1 - i, item) for i, item in entries]
    _, caption, mask = load_batch([item for _, item in batch])

    model = TinyDiT()
    probe = torch.ones(1, 4)
    before = model.layers[0](probe).detach()
    adapter = create_adapter(model, c)
    check.assertTrue(torch.equal(before, model.layers[0](probe)), "LoRA の初期差分")
    check.assertTrue(all(not p.requires_grad for p in model.parameters()))
    check.assertTrue(all(p.requires_grad and p.dtype == torch.float32 for p in adapter.parameters()))
    opt = make_optimizer(adapter, c)
    accumulate(model, weight, batch, torch.Generator().manual_seed(19), c, lora=True)
    context, actual_mask = model.condition
    check.assertTrue(torch.equal(context, torch.cat((expected.bfloat16(), caption), dim=1)))
    check.assertTrue(torch.equal(actual_mask, torch.cat((mask.new_ones((len(names), k)), mask), dim=1)))
    check.assertFalse(context.requires_grad)
    check.assertTrue(weight.grad is None and all(p.grad is None for p in model.parameters()))
    check.assertTrue(all(p.grad is not None for p in adapter.parameters()))
    opt.step()
    check.assertFalse(torch.equal(before, model.layers[0](probe)), "LoRA の更新")
    check.assertTrue(torch.equal(weight, expected.flip(0)) and table.read_bytes() == original_bytes)

    metadata = {"condition_sha256": info["sha256"], "step": "1"}
    path = table.parent / "manual-lora.safetensors"
    export_adapter(adapter, path, metadata)
    with check.assertRaises(FileExistsError):
        export_adapter(adapter, path, metadata)
    projections = list("qkvo") + (["ffn_up_gate", "ffn_down"] if target == "all" else [])
    keys = {f"lora_unet_layers_0_proj_{p}.{suffix}" for p in projections
            for suffix in ("lora_up.weight", "lora_down.weight", "alpha")}
    with safe_open(str(path), framework="pt", device="cpu") as source:
        check.assertEqual(set(source.keys()), keys)
        meta = source.metadata()
        check.assertEqual(meta["condition_sha256"], info["sha256"])
        check.assertEqual(meta["ss_network_dim"], "2")
        check.assertEqual(meta["ss_network_alpha"], "1.5")
        trained = adapter.state_dict()
        for key in keys:
            value = source.get_tensor(key)
            check.assertTrue(torch.equal(value, trained[key]))
            if key.endswith(".alpha"):
                check.assertEqual(value.item(), 1.5)
        # Apply one exported delta directly, including ComfyUI's alpha / rank scale.
        q = model.layers[0].proj.q
        down = source.get_tensor("lora_unet_layers_0_proj_q.lora_down.weight")
        up = source.get_tensor("lora_unet_layers_0_proj_q.lora_up.weight")
        merged = q.weight + (1.5 / 2) * (up @ down)
        torch.testing.assert_close(q(probe), nn.functional.linear(probe, merged))

    state = table.parent / "manual-lora-state.safetensors"
    sig = info["sha256"]
    save_state(state, adapter, opt, 1, sig, c, metadata)
    with safe_open(str(state), framework="pt", device="cpu") as source:
        check.assertEqual(source.metadata()["format"], VERSION)
        check.assertEqual(source.metadata()["condition_sha256"], sig)
    model2 = TinyDiT()
    resumed = create_adapter(model2, c)
    opt2 = make_optimizer(resumed, c)
    with check.assertRaises(ValueError):
        restore_state(state, resumed, opt2, "different", c)
    with check.assertRaises(ValueError):
        restore_state(state, resumed, opt2, sig, dict(c, lora_alpha=2.0))
    check.assertEqual(restore_state(state, resumed, opt2, sig, c), 1)
    check.assertTrue(torch.equal(model.layers[0](probe), model2.layers[0](probe)), "LoRA の復元")
    for module, optimizer in ((adapter, opt), (resumed, opt2)):
        optimizer.zero_grad(set_to_none=True)
        sum(p.sum() for p in module.parameters()).backward()
        optimizer.step()
    for key, value in adapter.state_dict().items():
        check.assertTrue(torch.equal(value, resumed.state_dict()[key]), f"AdamW 再開後の重み {key}")
    print(f"OK  LoRA {target}  K={k}  辞書の固定、勾配、出力キー、AdamW の再開")


def check_handoff(config, records, data_id):
    """Exercise both stages and the export paths inside the manual check's temp directory."""
    c = dict(config, mode="chain", steps=1, lora_steps=2, lora_save_every=1, lora_rank=2,
             lora_alpha=2.0, lora_target="attention", preview_every=0)
    check = TestCase()
    stages = []
    prefixes = []

    class Session(CPUEncoder):
        device = torch.device("cpu")

        def load_dit(self):
            self.dit = TinyDiT().requires_grad_(False)

        def predict(self, x_t, sigma, context, mask):
            lora = getattr(self.dit, "_loom_lora_attached", False)
            if lora:
                check.assertFalse(context.requires_grad)
                prefixes.append(context[:, :c["vectors"]].clone())
            expected = [f"{r['name']}, {r['caption']}" if lora else r["caption"] for r in records]
            actual = context[:, c["vectors"]]
            check.assertTrue(torch.equal(actual, torch.stack([self.encode_text(s)[0] for s in expected])),
                             "LoRA 段階だけ登録名を先頭に追加")
            return self.dit.predict(x_t, sigma, context, mask)

    def message(event, **data):
        if event == "phase":
            stages.append(data["phase"])

    with (patch("kohya_backend.KohyaBackend", return_value=Session()),
          patch("trainer.emit", side_effect=message),
          patch("torch.cuda.max_memory_allocated", return_value=0)):
        run = Run(c)
        train(c, records, data_id, None, run)

    check.assertEqual(stages, ["embedding", "lora"])
    check.assertEqual(len(prefixes), 2)
    table, lora = run.last_table[1], run.last_lora[1]
    with safe_open(str(table), framework="pt", device="cpu") as f:
        final = f.get_tensor("weight").reshape(2, c["vectors"], 4096).bfloat16()
    check.assertTrue(all(torch.equal(value, final) for value in prefixes))
    pair = json.loads((run.folder / "pairing.json").read_text(encoding="utf-8"))
    check.assertEqual(pair["embedding"]["sha256"], sha256(table.read_bytes()).hexdigest())
    check.assertEqual(pair["lora_trigger"], "keyword")
    check.assertEqual(pair["triggers"], [r["name"] for r in records])
    with safe_open(str(lora), framework="pt", device="cpu") as f:
        check.assertEqual(f.metadata()["lora_trigger"], pair["lora_trigger"])
        check.assertEqual(json.loads(f.metadata()["triggers_json"]), pair["triggers"])
    state = resolve_resume(run.path)
    check.assertEqual(state, run.folder / "lora_state.safetensors")
    models = run.path / "mock" / "models"
    models.mkdir(parents=True)
    with check.assertRaises(ValueError):
        export_pair(table, state, models)
    dst = export_pair(table, lora, models)
    check.assertEqual(dst, (models / "embeddings" / table.name, models / "loras" / lora.name))
    check.assertEqual(dst, export_pair(table, lora, models))
    check.assertEqual(dst[0].read_bytes(), table.read_bytes())
    check.assertEqual(dst[1].read_bytes(), lora.read_bytes())
    print("OK  Embedding → LoRA  自動移行、最終辞書の挿入、トリガーの切り替え、ペアの書き出し")
