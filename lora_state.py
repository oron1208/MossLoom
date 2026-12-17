"""LoRA worker checkpoints. Only tensors and string metadata cross the file boundary."""
from __future__ import annotations

import json
import os
from pathlib import Path
import uuid


VERSION = "moss-loom-lora-state-1"
_MIN_8BIT = 4096
_BLOCK = 256
_SETTINGS = ("model_variant", "lora_target", "lora_rank", "lora_alpha", "lora_optimizer",
             "lora_lr", "lora_weight_decay", "lora_steps")


def make_optimizer(adapter, config):
    import torch

    options = dict(lr=config["lora_lr"], weight_decay=config["lora_weight_decay"])
    name = config["lora_optimizer"]
    if name == "AdamW":
        return torch.optim.AdamW(adapter.parameters(), foreach=False, **options)
    if name != "AdamW8bit":
        raise ValueError("LoRA の最適化手法は AdamW または AdamW8bit を選んでください。")
    try:
        from bitsandbytes.cextension import lib
        from bitsandbytes.optim import AdamW8bit

        # bitsandbytes can import successfully even when its CUDA DLL failed to load.
        if any(p.is_cuda for p in adapter.parameters()) and not getattr(lib, "compiled_with_cuda", False):
            raise RuntimeError("bitsandbytes の CUDA ライブラリを読み込めません。")
        return AdamW8bit(adapter.parameters(), min_8bit_size=_MIN_8BIT, **options)
    except Exception as exc:
        raise RuntimeError("AdamW8bit を初期化できません。bitsandbytes と CUDA の対応を確認するか、"
                           f"AdamW を選んで新規に学習してください。\n{exc}") from exc


def _settings(config):
    # Compare against the canonical JSON verbatim. No file-supplied optimizer options are executed.
    return json.dumps({k: config[k] for k in _SETTINGS}, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _moments(param, eight_bit):
    import torch

    if not eight_bit:
        return dict.fromkeys(("exp_avg", "exp_avg_sq"), (param.shape, param.dtype))
    if param.numel() < _MIN_8BIT:
        return dict.fromkeys(("state1", "state2"), (param.shape, torch.float32))
    blocks = (param.numel() + _BLOCK - 1) // _BLOCK
    return dict(state1=(param.shape, torch.uint8), state2=(param.shape, torch.uint8),
                absmax1=((blocks,), torch.float32), absmax2=((blocks,), torch.float32))


def _maps(optimizer):
    # The two immutable codebooks are shared by all quantized parameters.
    return dict(qmap1=optimizer.name2qmap["dynamic"], qmap2=optimizer.name2qmap["udynamic"])


def _checked(key, tensor, shape, dtype):
    import torch

    if tensor.shape != shape or tensor.dtype != dtype:
        raise ValueError(f"LoRA の再開情報の形状または型が一致しません。{key}")
    value = tensor.detach().cpu().contiguous()
    if value.is_floating_point():
        if not torch.isfinite(value).all():
            raise ValueError(f"LoRA の再開情報に非有限値があります。{key}")
        if key.startswith(("exp_avg_sq.", "state2.", "absmax1.", "absmax2.")) and (value < 0).any():
            raise ValueError(f"LoRA の再開情報の分散または量子化係数が不正です。{key}")
    return value


def save_state(path: Path, adapter, optimizer, step: int, signature: str, config: dict, metadata: dict[str, str]):
    from safetensors.torch import save_file

    if type(step) is not int or not 0 < step <= config["lora_steps"]:
        raise ValueError("LoRA の保存位置が不正です。")
    meta = dict(metadata, format=VERSION, signature=signature, step=str(step), lora_config=_settings(config))
    tensors = {f"adapter.{k}": _checked(f"adapter.{k}", t, t.shape, t.dtype)
               for k, t in adapter.state_dict().items()}
    eight_bit = config["lora_optimizer"] == "AdamW8bit"
    for name, param in adapter.named_parameters():
        state = optimizer.state.get(param, {})
        fields = _moments(param, eight_bit)
        maps = _maps(optimizer) if "absmax1" in fields else {}
        if set(state) != {"step", *fields, *maps} or state["step"] != step:
            raise ValueError(f"LoRA の最適化状態または更新回数が一致しません。{name}")
        for field, (shape, dtype) in fields.items():
            key = f"{field}.{name}"
            tensors[key] = _checked(key, state[field], shape, dtype)
        for key, table in maps.items():
            if state[key] is not table:
                raise ValueError(f"AdamW8bit の量子化テーブルが一致しません。{name}")
            if key not in tensors:
                tensors[key] = _checked(key, table, table.shape, table.dtype)

    tmp = path.with_name(f".{uuid.uuid4().hex}.tmp")
    try:
        save_file(tensors, str(tmp), metadata=meta)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def restore_state(path: Path, adapter, optimizer, signature: str, config: dict) -> int:
    import torch
    from safetensors import safe_open

    with safe_open(str(path), framework="pt", device="cpu") as source:
        meta = source.metadata() or {}
        if meta.get("format") != VERSION:
            raise ValueError("MOSS Loom の LoRA 学習用の再開ファイルを指定してください。")
        if meta.get("signature") != signature or meta.get("lora_config") != _settings(config):
            raise ValueError("再開元とデータ・モデル・LoRA の学習設定が一致しません。")
        raw = meta.get("step", "")
        if not (raw.isascii() and raw.isdecimal() and len(raw) <= len(str(config["lora_steps"]))
                and 0 < int(raw) < config["lora_steps"]):
            raise ValueError("この LoRA 学習は既に完了しているか、再開位置が不正です。")
        step = int(raw)
        remaining = set(source.keys())

        def read(key, shape, dtype):
            if key not in remaining or source.get_slice(key).get_shape() != list(shape):
                raise ValueError(f"LoRA の再開情報の項目または形状が一致しません。{key}")
            remaining.remove(key)
            return _checked(key, source.get_tensor(key), shape, dtype)

        weights = {}
        for key, ref in adapter.state_dict().items():
            value = read(f"adapter.{key}", ref.shape, ref.dtype)
            # sd-scripts also caches alpha/rank in the forward function's Python state.
            if key.endswith(".alpha") and not torch.equal(value, ref.cpu()):
                raise ValueError(f"LoRA の alpha が一致しません。{key}")
            weights[key] = value

        eight_bit = config["lora_optimizer"] == "AdamW8bit"
        states, maps = {}, {}
        for name, param in adapter.named_parameters():
            state = {"step": step if eight_bit else torch.tensor(float(step), dtype=torch.float32, device="cpu")}
            fields = _moments(param, eight_bit)
            for field, (shape, dtype) in fields.items():
                state[field] = read(f"{field}.{name}", shape, dtype).to(param.device, copy=True)
            if "absmax1" in fields:
                if not maps:
                    for key, ref in _maps(optimizer).items():
                        if not torch.equal(read(key, ref.shape, ref.dtype), ref.cpu()):
                            raise ValueError(f"AdamW8bit の量子化テーブルが一致しません。{key}")
                        maps[key] = ref.to(param.device)
                state.update(maps)
            states[param] = state
        if remaining:
            raise ValueError("LoRA の再開情報に不明な項目があります。")

    # Commit only after the entire file has passed validation.
    adapter.load_state_dict(weights, strict=True)
    if maps:
        optimizer.name2qmap.update(dynamic=maps["qmap1"], udynamic=maps["qmap2"])
    optimizer.state.clear()
    optimizer.state.update(states)
    return step
