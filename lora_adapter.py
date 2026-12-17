"""Train and export MOSS-Image DiT adapters using sd-scripts v0.13.1."""
from __future__ import annotations

from pathlib import Path

import torch

from tables import _publish


_ATTENTION = ("q", "k", "v", "o")
_TARGETS = {"attention": _ATTENTION, "all": _ATTENTION + ("ffn_up_gate", "ffn_down")}


def create_adapter(dit: torch.nn.Module, config: dict) -> torch.nn.Module:
    """Attach once, after KohyaBackend has loaded the DiT and added sd-scripts to sys.path.

    The base stays in training mode for non-reentrant gradient checkpointing. The
    caller uses BF16 autocast for both prediction and sampling on a BF16 model.
    """
    rank, alpha, target = config["lora_rank"], config["lora_alpha"], config["lora_target"]
    if type(rank) is not int or not 1 <= rank <= 128:
        raise ValueError("LoRA のランクは 1 ～ 128 の整数で指定してください。")
    limits = torch.finfo(torch.float32)
    if type(alpha) not in (float, int) or not limits.tiny <= alpha <= limits.max:
        raise ValueError("LoRA の alpha は FP32 で表せる正の有限値で指定してください。")
    if target not in _TARGETS:
        raise ValueError("LoRA の対象は attention または all を指定してください。")
    if getattr(dit, "_loom_lora_attached", False):
        raise RuntimeError("この DiT には既に LoRA を適用しています。")
    if not getattr(dit, "layers", None):
        raise ValueError("MOSS-Image の DiT ブロックが見つかりません。")

    from networks import lora_generic

    if config.get("backend") and Path(lora_generic.__file__).resolve().parent != (
            Path(config["backend"]).expanduser().resolve() / "networks"):
        raise RuntimeError("別の sd-scripts が読み込まれています。新しいプロセスで起動してください。")

    projections = _TARGETS[target]
    # network_base uses include_patterns only to override exclusions.
    pattern = rf"layers\.\d+\.proj\.({'|'.join(projections)})"
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(config.get("seed", 42))
        adapter = lora_generic.create_network(
            multiplier=1.0, network_dim=rank, network_alpha=float(alpha),
            vae=None, text_encoder=[], unet=dit,
            exclude_patterns=repr([".*"]), include_patterns=repr([pattern]),
        )
    # Both native and fused-QKV ComfyUI checkpoints accept these separate keys.
    expected = {f"lora_unet_layers_{i}_proj_{p}" for i in range(len(dit.layers)) for p in projections}
    if {layer.lora_name for layer in adapter.unet_loras} != expected:
        raise RuntimeError("LoRA の対象層が MOSS-Image の構成と一致しません。sd-scripts と DiT を確認してください。")

    dit.requires_grad_(False).train()
    # apply_to removes the base Linear modules from the adapter before .to().
    adapter.apply_to([], dit, apply_text_encoder=False, apply_unet=True)
    dit._loom_lora_attached = True
    return adapter.to(device=next(dit.parameters()).device, dtype=torch.float32).train()


def export_adapter(adapter: torch.nn.Module, path: Path, metadata: dict[str, str]) -> Path:
    """Publish only LoRA weights and per-projection alpha, without optimizer state."""
    from safetensors.torch import save_file

    rank, alpha = adapter.lora_dim, adapter.alpha
    expected_alpha = torch.tensor(alpha, device="cpu", dtype=torch.float32)
    tensors = {}
    for name, value in adapter.state_dict().items():
        tensor = value.detach().cpu().contiguous()
        if not torch.isfinite(tensor).all():
            raise FloatingPointError(f"LoRA に NaN または無限大が含まれています。{name}")
        if name.endswith(".alpha") and not torch.equal(tensor, expected_alpha):
            raise ValueError(f"LoRA の alpha が学習時の設定と異なります。{name}")
        tensors[name] = tensor
    info = {
        **metadata, "ss_base_model_version": "moss_image", "ss_network_module": "networks.lora_generic",
        "ss_network_dim": str(rank), "ss_network_alpha": str(alpha),
    }
    return _publish(Path(path), lambda tmp: save_file(tensors, str(tmp), metadata=info))
