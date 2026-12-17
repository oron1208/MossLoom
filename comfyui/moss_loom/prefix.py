# SPDX-License-Identifier: Apache-2.0
"""Read MOSS Loom rows and prepend them to encoded MOSS-Image conditioning."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open


WIDTH = 4096


def sidecars(path: Path):
    return path.with_suffix(".json"), path.with_name(path.stem + "_artists.json")


def _counts(vocab: dict, names: list[str]) -> list[int]:
    raw = vocab.get("counts", {})
    if isinstance(raw, list) and len(raw) == len(names):
        raw = dict(zip(names, raw))
    if not isinstance(raw, dict) or any(type(v) is not int or v < 0 for v in raw.values()):
        raise ValueError("辞書の counts にはキーワードごとの画像枚数が必要です。")
    return [raw.get(name, 0) for name in names]


def _vocabulary(meta: dict, rows: int, path: Path) -> tuple[list[str], list[int]]:
    vocab = json.loads(meta.get("vocab_json", "null"))
    if not isinstance(vocab, dict) or vocab.get("version", 1) != 1:
        raise ValueError("vocab_json を内蔵したバージョン 1 のテーブルを選んでください。")
    names = vocab.get("artists")
    if (not isinstance(names, list) or len(names) != rows
            or any(not isinstance(n, str) or not n for n in names)
            or vocab.get("num_artists", rows) != rows
            or meta.get("num_artists", str(rows)) != str(rows)):
        raise ValueError("vocab_json のキーワードまたは行数が weight と一致しません。")

    ordered = json.dumps({"version": 1, "artists": names}, ensure_ascii=False, separators=(",", ":"))
    digest = hashlib.sha256(ordered.encode("utf-8")).hexdigest()
    hashes = [v for v in (vocab.get("sha256"), meta.get("vocab_sha256")) if v is not None]
    if not hashes or any(v != digest for v in hashes):
        raise ValueError("辞書の SHA-256 がないか、キーワードの並びと一致しません。")

    counts = _counts(vocab, names)
    for file in sidecars(path):
        if not file.is_file():
            continue
        external = json.loads(file.read_text(encoding="utf-8"))
        if isinstance(external, list):
            external = {"artists": external}
        if (not isinstance(external, dict) or external.get("version", 1) != 1
                or external.get("artists") != names or external.get("sha256", digest) != digest
                or _counts(external, names) != counts):
            raise ValueError(f"埋め込み辞書と外部辞書 {file.name} が一致しません。")
    return names, counts


def _key(text: str) -> str:
    plain = text.strip().removeprefix("@").strip().lower()
    return " ".join(plain.replace("_", " ").split()) or plain


def _resolve(names: list[str], queries: list[str]) -> list[int]:
    index = {}
    for row, name in enumerate(names):
        index.setdefault(_key(name), []).append(row)
    rows = []
    for query in queries:
        candidates = index.get(_key(query), [])
        if not candidates:
            raise ValueError(f"未登録のキーワード {query!r} です。テーブルと登録名を確認してください。")
        if len(candidates) > 1:
            exact = [i for i in candidates if names[i] == query]
            plain = query.removeprefix("@").strip()
            candidates = exact or [i for i in candidates if names[i] == plain]
            if len(candidates) != 1:
                raise ValueError(f"{query!r} の候補が複数あります。辞書の正確な表記を指定してください。")
        rows.append(candidates[0])
    return rows


def _describe_table(file, path: Path):
    """Use the same dictionary checks for completion and inference, without loading weights."""
    if file.keys() != ["weight"]:
        raise ValueError("weight のみを含む MOSS Loom テーブルを選んでください。")
    meta = file.metadata() or {}
    if meta.get("requires_lora", "false").lower() != "false":
        raise ValueError("LoRA が必要なテーブルは使用できません。")
    variant = meta.get("model_variant")
    if variant not in (None, "base", "sft", "custom"):
        raise ValueError("辞書に未対応のモデル種別が記録されています。")
    tensor = file.get_slice("weight")
    shape = tensor.get_shape()
    if (len(shape) not in (2, 3) or shape[0] < 1 or shape[-1] != WIDTH
            or (len(shape) == 3 and not 1 <= shape[1] <= 16)):
        raise ValueError("weight は [N,4096] または [N,K,4096]（K は 1～16）が必要です。")
    k = 1 if len(shape) == 2 else shape[1]
    if meta.get("vectors_per_concept", str(k)) != str(k):
        raise ValueError("vectors_per_concept と weight の形状が一致しません。")
    names, counts = _vocabulary(meta, shape[0], path)
    return names, counts, k, variant


def keyword_list(path: Path) -> dict:
    with safe_open(str(path), framework="pt", device="cpu") as file:
        names, counts, k, variant = _describe_table(file, path)
    return {"names": names, "counts": counts, "vectors": k, "variant": variant}


def _read_prefix(path: Path, queries: list[str]):
    with safe_open(str(path), framework="pt", device="cpu") as file:
        names, _, k, variant = _describe_table(file, path)
        weight = file.get_tensor("weight")
        if weight.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise ValueError("weight は FP16、BF16 または FP32 が必要です。")
        rows = _resolve(names, queries)
        # Copy just the selected rows, preserving both concept order and within-row order.
        prefix = weight[rows].reshape(-1, WIDTH)
    if not torch.isfinite(prefix).all().item():
        raise ValueError("選択したベクトルに NaN または無限大が含まれています。")
    resolved = ", ".join(names[i] for i in rows)
    details = f"K={k} · {len(prefix)} tokens"
    if variant:
        details += f" · {variant}"
    return prefix, f"{resolved}\n{details}"


def apply_prefix(conditioning, path: Path | str, keywords: str):
    """Keep scheduled entries and auxiliary data independent of the source conditioning."""
    queries = [s.strip() for s in keywords.replace(",", "\n").splitlines() if s.strip()]
    if not queries:
        return conditioning, "OFF"
    prefix, resolved = _read_prefix(Path(path), queries)
    out = []
    for context, metadata in conditioning:
        if (not isinstance(context, torch.Tensor) or not context.is_floating_point()
                or context.ndim != 3 or context.shape[-1] != WIDTH):
            raise ValueError("MOSS-Image のテキスト条件 [B,T,4096] を接続してください。")
        tokens = prefix.to(context).unsqueeze(0).expand(context.shape[0], -1, -1)
        info = metadata.copy()
        for field, value in (("attention_mask", 1), ("context_attention_bias", 0)):
            old = info.get(field)
            if old is None:
                continue
            if not isinstance(old, torch.Tensor) or old.ndim != 2 or old.shape[-1] != context.shape[1]:
                raise ValueError(f"{field} の形状 [B,T] と元のテキスト長を確認してください。")
            padding = old.new_full((old.shape[0], len(prefix)), value)
            info[field] = torch.cat((padding, old), dim=1)
        out.append([torch.cat((tokens, context), dim=1), info])
    return out, resolved
