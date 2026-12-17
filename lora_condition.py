"""Match and freeze a MOSS Loom dictionary before training any adapter."""
from __future__ import annotations

import hashlib
from pathlib import Path

from tables import DIM, inspect_table


def match_condition(path: Path, names: list[str]) -> dict:
    from comfyui.moss_loom.prefix import _resolve

    info = inspect_table(path)
    if not names:
        raise ValueError("Embedding を適用するキーワードがありません。")
    try:
        # Use the same normalization and disambiguation as the bundled inference node.
        rows = _resolve(info["artists"], names)
    except ValueError as exc:
        raise ValueError(f"{exc}\nフォルダ名または単独のキーワードを辞書の登録名に合わせてください。") from exc
    return dict(table=path.name, rows=rows, keywords=[info["artists"][i] for i in rows],
                vectors=info["vectors"], base_model=info["metadata"].get("base_model", ""),
                variant=info["metadata"].get("model_variant", ""), strength=1.0)


def load_condition(path: Path, names: list[str]):
    """Detach the actual saved rows, even for a chained run. No random fallback."""
    import torch
    from safetensors import safe_open

    path = Path(path)
    before = path.stat()
    info = match_condition(path, names)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    info["sha256"] = digest.hexdigest()
    with safe_open(str(path), framework="pt", device="cpu") as source:
        weight = source.get_tensor("weight")[info["rows"]]
        weight = weight.reshape(len(names), info["vectors"], DIM).float().contiguous().detach()
    after = path.stat()
    if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
        raise RuntimeError("読み込み中に Embedding 辞書が変更されました。")
    effective = weight.bfloat16()
    if not torch.isfinite(effective).all() or (effective == 0).all(dim=-1).any():
        raise ValueError("選択した Embedding に非有限値またはゼロベクトルがあります。LoRA を開始できません。")
    return weight, info
