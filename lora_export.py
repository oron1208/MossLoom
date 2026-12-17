"""Publish a matching MOSS Loom embedding and inference LoRA to ComfyUI."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil

from tables import _check_output, _publish, _sidecars, inspect_table


def _sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _check_lora(path: Path, digest: str, vectors: int) -> None:
    from safetensors import SafetensorError, safe_open

    try:
        with safe_open(str(path), framework="np") as source:
            meta = source.metadata() or {}
            keys = set(source.keys())
    except SafetensorError as exc:
        raise ValueError(f"LoRA のヘッダーを読み込めません。{path}") from exc
    modules = {k.removesuffix(".lora_down.weight") for k in keys if k.endswith(".lora_down.weight")}
    expected = {f"{name}.{suffix}" for name in modules for suffix in ("lora_down.weight", "lora_up.weight", "alpha")}
    if (meta.get("trainer") != "MOSS Loom" or meta.get("format") != "moss-loom-lora-1"
            or not modules or keys != expected):
        raise ValueError("MOSS Loom が書き出した生成用 LoRA を選んでください。学習再開用ファイルは使えません。")
    if meta.get("embedding_sha256") != digest or meta.get("vectors_per_concept", str(vectors)) != str(vectors):
        raise ValueError("LoRA の学習時に使った Embedding 辞書と一致しません。元の辞書を選んでください。")


def _needs_copy(path: Path, digest: str) -> bool:
    if os.path.lexists(path.parent) and not path.parent.is_dir():
        raise FileExistsError(f"書き出し先に同名のファイルがあります。{path.parent}")
    if not os.path.lexists(path):
        _check_output(path)
        return True
    if not path.is_file() or _sha256(path) != digest:
        raise FileExistsError(f"内容の異なる同名ファイルは上書きできません。{path}")
    return False


def _copy(source: Path, target: Path, digest: str) -> None:
    def write(tmp: Path) -> None:
        shutil.copyfile(source, tmp)
        if _sha256(tmp) != digest:
            raise ValueError(f"コピー中にファイルが変わりました。{source}")

    _publish(target, write)


def export_pair(table: Path, lora: Path, models: Path) -> tuple[Path, Path]:
    """Preflight both destinations before publishing either file without overwrite."""
    table, lora, models = Path(table), Path(lora), Path(models)
    if not models.is_dir():
        raise ValueError("ComfyUI の models フォルダを選んでください。")
    for path in (table, lora):
        if path.suffix.lower() != ".safetensors" or not path.is_file():
            raise ValueError(f"学習済みの .safetensors を選んでください。{path}")
    # Hash first so a change after header inspection cannot pass the copy check.
    table_sha = _sha256(table)
    try:
        info = inspect_table(table)
    except (json.JSONDecodeError, UnicodeError) as exc:
        raise ValueError(f"Embedding 辞書のヘッダーまたは外部辞書を読み込めません。{table}") from exc
    lora_sha = _sha256(lora)
    _check_lora(lora, table_sha, info["vectors"])

    dst_table = models / "embeddings" / table.name
    dst_lora = models / "loras" / lora.name
    for sidecar in _sidecars(dst_table):
        if os.path.lexists(sidecar):
            raise FileExistsError(f"書き出し先に ComfyUI が優先する外部辞書があります。{sidecar}")
    copy_table = _needs_copy(dst_table, table_sha)
    copy_lora = _needs_copy(dst_lora, lora_sha)
    if copy_table:
        _copy(table, dst_table, table_sha)
    if copy_lora:
        _copy(lora, dst_lora, lora_sha)
    return dst_table, dst_lora
