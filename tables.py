# Adapted for MOSS Loom, 2026-12-16. See NOTICE.
"""MOSS Loom prefix dictionaries. Header inspection needs only the standard library."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    import torch


DIM = 4096
MAX_VECTORS = 16
BASE_MODEL = "MOSS-Image"
# Retain the attribution of legacy dictionaries when their weights are merged.
_LEGACY_MODEL = "lodestones/Kromoss (kromoss-v3-bbox-69800)"
_LEGACY_SOURCE = "https://huggingface.co/lodestones/kromoss-artist-embeddings"
_RESERVED = re.compile(r"^(?:con|prn|aux|nul|com[1-9¹²³]|lpt[1-9¹²³])(?:\.|$)", re.I)
_UNSAFE = re.compile(r'[<>:"/\\|?*\x00-\x1f\x7f]')


def normalize_name(name: str) -> str:
    """Clean new names only. Existing vocabulary rows must keep their spelling."""
    if not isinstance(name, str):
        raise ValueError("キーワードは文字列で指定してください。")
    name = name.strip().removeprefix("@").strip()
    if (not name or _UNSAFE.search(name) or any(c in name for c in ",@")
            or name.endswith(".") or name in {".", ".."} or _RESERVED.match(name)):
        raise ValueError(f"キーワードが空か、区切り記号・パス用の文字を含んでいます。{name!r}")
    return " ".join(name.split())


def name_key(name: str) -> str:
    """Conservatively treat alternate spellings as possible ComfyUI collisions."""
    name = name.strip().removeprefix("@").strip().lower()
    return " ".join(name.replace("_", " ").split()) or name


def _json(data) -> str:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def _vocab_sha(names: list[str]) -> str:
    # artist_store.compute_vocab_sha256 hashes the ordered names, excluding counts.
    return hashlib.sha256(_json({"version": 1, "artists": names}).encode("utf-8")).hexdigest()


def _counts(names: list[str], raw) -> dict[str, int]:
    if isinstance(raw, list) and len(raw) == len(names):
        raw = dict(zip(names, raw))
    if not isinstance(raw, dict) or any(type(c) is not int or c < 0 for c in raw.values()):
        raise ValueError("キーワードごとの画像枚数は 0 以上の整数で指定してください。")
    return {name: raw.get(name, 0) for name in names}


def _sidecars(path: Path):
    # These two take priority over vocab_json. A directory-wide artists.json does not.
    return path.with_suffix(".json"), path.with_name(path.stem + "_artists.json")


def _vector_count(shape) -> int:
    if (not isinstance(shape, (list, tuple)) or len(shape) not in (2, 3)
            or any(type(d) is not int or d < 1 for d in shape) or shape[-1] != DIM
            or (len(shape) == 3 and shape[1] > MAX_VECTORS)):
        raise ValueError(f"weight は [N, {DIM}] または [N, K, {DIM}]、K は 1 ～ {MAX_VECTORS} が必要です。")
    return 1 if len(shape) == 2 else shape[1]


def _check_metadata(meta, vectors: int) -> None:
    if meta.get("vectors_per_concept", str(vectors)) != str(vectors):
        raise ValueError("ヘッダーの vectors_per_concept と weight のベクトル数が一致しません。")
    if meta.get("model_variant", "custom") not in ("base", "sft", "custom"):
        raise ValueError("model_variant は base、sft、custom のいずれかが必要です。")


def inspect_table(path: Path) -> dict:
    """Read only the safetensors header and verify its self-contained vocabulary."""
    path = Path(path)
    with path.open("rb") as f:
        size = os.fstat(f.fileno()).st_size
        length = int.from_bytes(f.read(8), "little")
        if not 0 < length <= min(size - 8, 100_000_000):
            raise ValueError(f"ヘッダー長が不正です。{path}")
        header = json.loads(f.read(length).decode("utf-8"))
    if not isinstance(header, dict) or set(header) != {"weight", "__metadata__"}:
        raise ValueError(f"weight とメタデータだけを含む辞書を指定してください。{path}")
    tensor, meta = header["weight"], header["__metadata__"]
    if not isinstance(tensor, dict) or not isinstance(meta, dict) or any(
            not isinstance(v, str) for v in meta.values()):
        raise ValueError(f"辞書のヘッダー形式が不正です。{path}")
    shape = tensor.get("shape")
    width = {"F32": 4, "BF16": 2, "F16": 2}.get(str(tensor.get("dtype")))
    if not width:
        raise ValueError(f"weight は FP32、BF16、FP16 のいずれかが必要です。{path}")
    vectors = _vector_count(shape)
    _check_metadata(meta, vectors)
    nbytes = shape[0] * vectors * DIM * width
    if tensor.get("data_offsets") != [0, nbytes] or size != 8 + length + nbytes:
        raise ValueError(f"weight の長さとファイルサイズが一致しません。{path}")
    if meta.get("requires_lora", "false").lower() != "false":
        raise ValueError(f"LoRA が必要な辞書は扱えません。{path}")
    vocab = json.loads(meta.pop("vocab_json", "null"))
    if not isinstance(vocab, dict) or vocab.get("version", 1) != 1:
        raise ValueError(f"バージョン 1 の埋め込み辞書 vocab_json が必要です。{path}")
    names = vocab.get("artists")
    if (not isinstance(names, list) or any(not isinstance(n, str) or not n for n in names)
            or len(names) != shape[0] or vocab.get("num_artists", len(names)) != len(names)
            or meta.get("num_artists", str(len(names))) != str(len(names))):
        raise ValueError(f"辞書のキーワードまたは項目数が不正です。{path}")
    sha = _vocab_sha(names)
    hashes = [v for v in (vocab.get("sha256"), meta.get("vocab_sha256")) if v is not None]
    if not hashes or any(v != sha for v in hashes):
        raise ValueError(f"キーワードの並びと SHA-256 が一致しないか、ハッシュがありません。{path}")
    counts = _counts(names, vocab.get("counts", {}))
    for sidecar in _sidecars(path):
        if sidecar.is_file():
            external = json.loads(sidecar.read_text(encoding="utf-8"))
            if isinstance(external, list):
                external = {"artists": external}
            if (not isinstance(external, dict) or external.get("artists") != names
                    or external.get("version", 1) != 1 or external.get("sha256", sha) != sha
                    or _counts(names, external.get("counts", {})) != counts):
                raise ValueError(f"ComfyUI が優先する外部辞書と内容が異なります。{sidecar}")
    return {"artists": names, "counts": counts, "sha256": sha, "metadata": meta,
            "shape": shape, "vectors": vectors}


def _check_output(path: Path) -> None:
    if (path.suffix.lower() != ".safetensors" or _UNSAFE.search(path.name)
            or _RESERVED.match(path.name) or not path.stem.strip(". ")):
        raise ValueError("出力には新しい .safetensors ファイル名を指定してください。")
    for item in (path, *_sidecars(path)):
        if os.path.lexists(item):
            raise FileExistsError(f"既存ファイルと衝突します。別の出力名を指定してください。{item}")


def _publish(path: Path, write: Callable[[Path], None]) -> Path:
    """Publish a complete file atomically without replacing a concurrent writer."""
    _check_output(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=".loom-", suffix=".tmp", dir=path.parent)
    os.close(fd)
    tmp = Path(temp)
    try:
        write(tmp)
        _check_output(path)
        if os.name == "nt":
            os.rename(tmp, path)  # Windows fails if the destination already exists.
        else:
            os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def _checked_weight(weight: torch.Tensor, rows: int) -> torch.Tensor:
    import torch

    vectors = _vector_count(weight.shape)
    if not weight.is_floating_point() or len(weight) != rows:
        raise ValueError(f"weight は {rows} 項目の浮動小数点テンソルが必要です。")
    result = weight.detach().to(device="cpu", dtype=torch.float32).contiguous()
    for chunk in result.view(-1, DIM).split(1024):
        if not torch.isfinite(chunk).all().item():
            raise ValueError("ベクトルに NaN または無限大が含まれています。")
    # K=1 stays readable by consumers of the original rank-two format.
    return result.view(rows, DIM) if vectors == 1 else result


def _load(path: Path, info: dict) -> torch.Tensor:
    from safetensors import safe_open

    with safe_open(str(path), framework="pt", device="cpu") as f:
        if ((f.metadata() or {}).get("vocab_sha256", info["sha256"]) != info["sha256"]
                or f.get_slice("weight").get_shape() != info["shape"]):
            raise ValueError(f"読み込み中に辞書が変わりました。{path}")
        return _checked_weight(f.get_tensor("weight"), len(info["artists"]))


def _write(path, names, counts, weight, extra) -> Path:
    from safetensors.torch import save_file

    weight = _checked_weight(weight, len(names))
    vectors = _vector_count(weight.shape)
    _check_metadata(extra or {}, vectors)
    sha = _vocab_sha(names)
    vocab = {"version": 1, "num_artists": len(names), "sha256": sha,
             "artists": names, "counts": _counts(names, counts)}
    meta = {"base_model": BASE_MODEL, "model_variant": "custom", "method": f"moss_image_prefix_k{vectors}",
            **(extra or {}), "vectors_per_concept": str(vectors),
            "requires_lora": "false", "num_artists": str(len(names)),
            "vocab_sha256": sha, "vocab_json": _json(vocab)}
    return _publish(Path(path), lambda tmp: save_file({"weight": weight}, str(tmp), metadata=meta))


def save_table(path: Path, names: list[str], counts: dict[str, int], weight: torch.Tensor,
               extra: dict[str, str] | None = None) -> Path:
    clean = [normalize_name(n) for n in names]
    if len(set(map(name_key, clean))) != len(clean):
        raise ValueError("キーワードが重複しています。大文字小文字・空白・下線の違いも確認してください。")
    clean_counts = {n: counts.get(old, counts.get(n, 0)) for old, n in zip(names, clean)}
    return _write(path, clean, clean_counts, weight, extra)


def _source(path: Path, info: dict) -> dict:
    meta = info["metadata"]
    source = {"file": path.name, "vocab_sha256": info["sha256"], "vectors_per_concept": str(info["vectors"])}
    for key in ("base_model", "model_variant", "method", "source", "license", "license_url",
                "attribution", "artist_source"):
        if key in meta:
            source[key] = meta[key]
    if "source_tables" in meta:
        # Keep the attribution of earlier merges without repeatedly escaping their JSON.
        try:
            source["source_tables"] = json.loads(meta["source_tables"])
        except json.JSONDecodeError:
            source["source_tables"] = meta["source_tables"]
    if (meta.get("base_model") == _LEGACY_MODEL
            and meta.get("method") == "pure_artist_embed_seqpack_k1_20k_wsd10pct_nowm"):
        source["artist_source"] = _LEGACY_SOURCE
        source.setdefault("license", "CC-BY-NC-4.0")
    return source


def merge_tables(base: Path, addition: Path, output: Path, replace: bool = False) -> Path:
    """Preserve original row order, names and counts, including unusual legacy aliases."""
    import torch

    base, addition, output = Path(base), Path(addition), Path(output)
    _check_output(output)
    left, right = inspect_table(base), inspect_table(addition)
    if left["vectors"] != right["vectors"]:
        raise ValueError(f"ベクトル数が異なる辞書は結合できません。元 {left['vectors']} 本、追加 {right['vectors']} 本")
    names, counts = left["artists"].copy(), left["counts"].copy()
    index = defaultdict(list)
    for i, name in enumerate(names):
        index[name_key(name)].append(i)

    replacements, appended, seen = [], [], set()
    for i, name in enumerate(right["artists"]):
        key = name_key(name)
        if key in seen:
            raise ValueError(f"追加する辞書に同名の候補が複数あります。{name!r}")
        seen.add(key)
        matches = index.get(key, [])
        if len(matches) > 1:
            raise ValueError(f"置換先を一意に特定できません。{name!r}")
        if matches:
            if not replace:
                raise ValueError(f"既に登録済みです。{name!r}。置換する場合のみ --replace を指定してください。")
            replacements.append((matches[0], i))
            dest = names[matches[0]]
        else:
            appended.append(i)
            names.append(name)
            dest = name
        counts[dest] = right["counts"][name]

    a, b = _load(base, left), _load(addition, right)
    # Never write to the file-backed input tensors, even when replacing a row.
    result = torch.empty((len(names), *a.shape[1:]), device="cpu", dtype=torch.float32)
    result[:len(a)].copy_(a)
    for dest, src in replacements:
        result[dest].copy_(b[src])
    if appended:
        result[len(a):] = b[appended]

    sources = [_source(base, left), _source(addition, right)]
    models = {s["base_model"] for s in sources if s.get("base_model")}
    variants = {s.get("model_variant", "custom") for s in sources}
    extra = {"method": "moss_loom_merge", "source_tables": _json(sources),
             "model_variant": next(iter(variants)) if len(variants) == 1 else "custom",
             "base_model": next(iter(models)) if len(models) == 1 else "see source_tables",
             "changes": f"Appended {len(appended)} rows and replaced {len(replacements)} rows."}
    if any(s.get("artist_source") == _LEGACY_SOURCE for s in sources):
        extra.update(artist_source=_LEGACY_SOURCE, attribution="lodestones / kromoss-artist-embeddings",
                     license="CC-BY-NC-4.0", license_url="https://creativecommons.org/licenses/by-nc/4.0/")
    return _write(output, names, counts, result, extra)


def export_table(source: Path, output: Path) -> Path:
    """Copy byte-for-byte, validating the actual copy before it becomes visible."""
    source, output = Path(source), Path(output)
    _check_output(output)
    original = inspect_table(source)

    def copy(tmp: Path) -> None:
        shutil.copyfile(source, tmp)
        info = inspect_table(tmp)
        if info != original:
            raise ValueError("コピー中に元の辞書が変わりました。")
        _load(tmp, info)

    return _publish(output, copy)


def main() -> None:
    parser = argparse.ArgumentParser(description="MOSS Loom 辞書の確認・結合・書き出し")
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect", help="辞書とヘッダーを確認")
    inspect.add_argument("file", type=Path)
    inspect.add_argument("--json", action="store_true", help="全キーワードと件数を含む JSON を出力")
    merge = commands.add_parser("merge", help="同じベクトル数の辞書 2 つを新しいファイルに結合")
    merge.add_argument("base", type=Path)
    merge.add_argument("addition", type=Path)
    merge.add_argument("output", type=Path)
    merge.add_argument("--replace", action="store_true", help="同名の 1 行を結合結果の中だけで置換")
    export = commands.add_parser("export", aliases=["copy"], help="新しい名前で ComfyUI に書き出し")
    export.add_argument("source", type=Path)
    export.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "inspect":
            info = inspect_table(args.file)
            if args.json:
                print(_json(info))
            else:
                print(f"{args.file}  |  {len(info['artists'])} 項目 × {info['vectors']} 本  |  weight {info['shape']}")
                print(f"辞書 SHA-256  {info['sha256']}")
                print(json.dumps(info["metadata"], indent=2, ensure_ascii=False))
        elif args.command == "merge":
            print(merge_tables(args.base, args.addition, args.output, args.replace))
        else:
            print(export_table(args.source, args.output))
    except Exception as exc:
        parser.exit(1, f"辞書の処理に失敗しました。{exc}\n")


if __name__ == "__main__":
    main()
