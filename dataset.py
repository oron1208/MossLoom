# Adapted for MOSS Loom, 2026-12-16. See NOTICE.
"""Inspect a dataset without torch and cache CPU tensors in the training worker."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
import os
import re
from pathlib import Path
import stat
import tempfile

from captions import caption_plan, with_trigger
from tables import DIM, name_key, normalize_name


_IMAGES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
_VERSION = 1  # Change when the encoding or preprocessing convention changes.


def _plain(path, *, directory=False):
    info = path.lstat()
    if (stat.S_ISLNK(info.st_mode)
            or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        raise ValueError(f"リンクやジャンクションは使用できません。\n{path}")
    if not (stat.S_ISDIR if directory else stat.S_ISREG)(info.st_mode):
        raise ValueError(f"通常のファイルまたはフォルダを指定してください。\n{path}")
    return info


def _bucket(width, height, resolution):
    # Keep at most resolution² pixels, in 32 px increments, up to a 4:1 crop.
    ratio = max(width, height) / min(width, height)
    pairs = ((w, resolution ** 2 // w // 32 * 32)
             for w in range(resolution, 2 * resolution + 1, 32))
    long, short = min(pairs, key=lambda p: abs(math.log(p[0] / p[1] / ratio)))
    return (long, short) if width >= height else (short, long)


def _record(path, sidecar, name, resolution, fallback):
    from PIL import Image

    info = _plain(path)
    try:
        with Image.open(path) as image:
            w, h = image.size
            if image.getexif().get(274) in (5, 6, 7, 8):
                w, h = h, w
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as e:
        raise ValueError(f"画像のサイズを読み取れません。\n{path}\n{e}") from e
    width, height = _bucket(w, h, resolution)
    caption = ""
    if sidecar:
        _plain(sidecar)
        try:
            caption = sidecar.read_text(encoding="utf-8-sig").strip()
        except (UnicodeError, OSError) as e:
            raise ValueError(f"キャプションを UTF-8 で読み取れません。\n{sidecar}\n{e}") from e
    return dict(name=name, path=str(path), caption=caption or fallback, has_caption=bool(caption),
                width=width, height=height, size=info.st_size, mtime_ns=info.st_mtime_ns)


def _walk_error(error):
    raise ValueError(f"学習フォルダを読み取れません。\n{error}") from error


def scan(config: dict) -> list[dict]:
    """Default to the folder name. Nested folders share the first-level keyword."""
    if not config["dataset"]:
        raise ValueError("学習画像のあるフォルダを指定してください。")
    root = Path(config["dataset"]).expanduser().absolute()
    _plain(root, directory=True)
    rows, owners = [], {}
    flat = False
    for current, dirs, files in os.walk(root, onerror=_walk_error, followlinks=False):
        folder = Path(current)
        for subdir in dirs:
            _plain(folder / subdir, directory=True)
        images, captions = {}, {}
        for filename in files:
            path = folder / filename
            ext = path.suffix.lower()
            if ext not in _IMAGES and ext != ".txt":
                continue
            entries = captions if ext == ".txt" else images
            stem = path.stem.casefold()
            if stem in entries:
                raise ValueError(f"同名のファイルを区別できません。\n{entries[stem]}\n{path}")
            entries[stem] = path
        if not images:
            continue
        if folder != root and flat:
            raise ValueError("直下の画像とキーワード別フォルダの画像は混在できません。")
        flat = folder == root
        owner = root if flat else root / folder.relative_to(root).parts[0]
        name = normalize_name((config["single_name"].strip() or owner.name) if flat else owner.name)
        prior = owners.setdefault(name_key(name), owner)
        if prior.name != owner.name:
            raise ValueError(f"同じキーワードになるフォルダがあります。\n{prior}\n{owner}")
        for stem, path in images.items():
            rows.append(_record(path, captions.get(stem), name, config["resolution"],
                                config["fallback_caption"]))
    if not rows:
        raise ValueError("学習画像がありません。PNG・JPEG・WebP・BMP に対応しています。")
    return sorted(rows, key=lambda r: (name_key(r["name"]), r["path"].casefold(), r["path"]))


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _identity(path):
    path = Path(path)
    info = path.stat()
    return str(path.absolute()), str(path.resolve()), info.st_size, info.st_mtime_ns


def _weights(path):
    """Follow sd-scripts' split checkpoints, including changes beyond the first shard."""
    path = Path(path)
    match = re.fullmatch(r"(.*?)(\d+)-of-(\d+)\.safetensors", path.name)
    if not match:
        return [_identity(path)]
    count = int(match[3])
    if not 1 <= count <= 10000:
        raise ValueError(f"分割数が不正です。{path.name}")
    return [_identity(path.with_name(f"{match[1]}{i:05d}-of-{count:05d}.safetensors"))
            for i in range(1, count + 1)]


def _encoders(config):
    backend, tokenizer = Path(config["backend"]), Path(config["tokenizer"])
    library = backend / "library"
    sources = [*library.glob("moss_image*.py"), library / "flux2_vae.py",
               backend / "configs/moss_image_qwen35_9b/config.json"]
    common = [_VERSION, str(backend), [_identity(p) for p in sorted(sources) if p.is_file()]]
    tokens = [_identity(p) for p in sorted(tokenizer.iterdir()) if p.is_file()]
    return (_digest([common, _weights(config["te"]), str(tokenizer), tokens]),
            _digest([common, _weights(config["vae"])]))


def fingerprint(config: dict, records: list[dict]) -> str:
    """Resume depends on the training inputs, never the cache location or preview prompts."""
    fields = ("name", "path", "size", "mtime_ns", "width", "height", "caption", "has_caption")
    return _digest([_encoders(config), _weights(config["dit"]), config["resolution"],
                    [[r[k] for k in fields] for r in records]])


def _pixels(row):
    import numpy as np
    import torch
    from PIL import Image, ImageOps

    try:
        with Image.open(row["path"]) as source:
            image = ImageOps.exif_transpose(source)
            if "A" in image.getbands() or "transparency" in image.info:
                rgba = image.convert("RGBA")
                image = Image.new("RGB", rgba.size, "white")
                image.paste(rgba, mask=rgba.getchannel("A"))
            image = ImageOps.fit(image.convert("RGB"), (row["width"], row["height"]),
                                 method=Image.Resampling.LANCZOS)
            pixels = np.array(image, dtype=np.float32)
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as e:
        raise ValueError(f"画像の読み込みに失敗しました。\n{row['path']}\n{e}") from e
    return torch.from_numpy(pixels).permute(2, 0, 1).contiguous().div_(127.5).sub_(1)


def _shape_ok(shape, row):
    if row is None:
        return len(shape) == 2 and 0 < shape[0] <= 4096 and shape[1] == DIM
    return tuple(shape) == (128, row["height"] // 16, row["width"] // 16)


def _cached(path, row):
    from safetensors import safe_open, SafetensorError

    try:
        if _plain(path).st_size < 8:
            return False
        with safe_open(str(path), framework="pt", device="cpu") as file:
            if (file.metadata() or {}).get("key") != path.stem or file.keys() != ["data"]:
                return False
            data = file.get_slice("data")
            return (_shape_ok(data.get_shape(), row)
                    and data.get_dtype() == ("BF16" if row is None else "F32"))
    except (FileNotFoundError, SafetensorError):
        return False


def _publish(path, value, row):
    import torch
    from safetensors.torch import save_file

    dtype = torch.bfloat16 if row is None else torch.float32
    data = value.detach().to(device="cpu", dtype=dtype).contiguous()
    if not _shape_ok(data.shape, row) or not torch.isfinite(data).all().item():
        raise ValueError(f"エンコーダーの出力サイズまたは数値が不正です。\n{tuple(data.shape)}\n{path}")
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    os.close(fd)
    try:
        save_file({"data": data}, tmp, metadata={"key": path.stem})
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def _check_source(row):
    info = _plain(Path(row["path"]))
    if (info.st_size, info.st_mtime_ns) != (row["size"], row["mtime_ns"]):
        raise ValueError(f"確認後に画像が変更されました。もう一度開始してください。\n{row['path']}")


def _prepare_stage(stage, jobs, load, encode, unload, notify, check_stop):
    loaded = False
    try:
        for index, (path, item) in enumerate(jobs, 1):
            check_stop()
            row = item if stage == "image" else None
            if row is not None:
                _check_source(row)
            hit = _cached(path, row)
            if not hit:
                if not loaded:
                    notify(stage, index - 1, len(jobs), "モデルを読み込んでいます")
                    loaded = True
                    load()
                    check_stop()
                if row is not None:
                    item = _pixels(row)
                    _check_source(row)
                _publish(path, encode(item), row)
            detail = "キャッシュを再利用" if hit else "キャッシュを作成"
            if row is not None:
                detail += "  " + Path(row["path"]).name
            notify(stage, index, len(jobs), detail)
    finally:
        if loaded:
            unload()


def _read(path):
    from safetensors.torch import load_file

    return load_file(str(path), device="cpu")["data"]


def prepare(config: dict, records: list[dict], backend, notify, check_stop, *,
            keywords=None, preview_ids=None) -> tuple[list[dict], dict]:
    """Encode unique captions and images in separate passes so only one model is needed."""
    check_stop()
    root = Path(config["cache"])
    texts, images = root / "text", root / "images"
    for folder in (root, texts, images):
        folder.mkdir(parents=True, exist_ok=True)
        _plain(folder, directory=True)
    te, vae = _encoders(config)
    mode = config["mode"]
    counts = Counter(r["name"] for r in records)
    names = list(counts)
    if mode == "embedding" or config.get("lora_trigger", "off") == "off":
        keywords = {}
    elif mode == "chain":
        keywords = {name: name for name in names}
    elif not keywords:
        from lora_condition import match_condition
        info = match_condition(Path(config["lora_table"]), names)
        keywords = dict(zip(names, info["keywords"], strict=True))

    paths = {}

    def cache_path(text):
        if text not in paths:
            paths[text] = texts / (_digest([te, text]) + ".safetensors")
        return str(paths[text])

    steps = config["lora_steps"] if mode == "lora" else config["steps"]
    if mode == "chain" and not keywords:
        steps = max(steps, config["lora_steps"])
    image_jobs, result = [], []
    for index, r in enumerate(records):
        if index % 128 == 0:
            check_stop()
        name = r["name"]
        keyword = keywords[name] if keywords else None
        plan = caption_plan(config, r, keyword=keyword if mode == "lora" else None)
        plan = plan.cached(cache_path, math.ceil(steps / counts[name]))
        lora_plan = plan
        if mode == "chain" and keywords:
            lora_plan = caption_plan(config, r, keyword=keyword)
            lora_plan = lora_plan.cached(cache_path, math.ceil(config["lora_steps"] / counts[name]))
        key = _digest([vae, r["path"], r["size"], r["mtime_ns"], r["width"], r["height"]])
        path = images / (key + ".safetensors")
        image_jobs.append((path, r))
        result.append(dict(r, text_cache=plan.at(0), text_plan=plan, lora_plan=lora_plan,
                           image_cache=str(path)))

    prompt = config["preview_prompt"]
    prompts = {}
    if mode != "lora" or not keywords:
        prompts["positive"] = cache_path(prompt)
    prompts["negative"] = cache_path(config["negative_prompt"])
    if keywords:
        ids = range(len(names)) if preview_ids is None else preview_ids
        positives = {i: cache_path(with_trigger(config, prompt, keywords[names[i]])) for i in ids}
    _prepare_stage("text", [(path, s) for s, path in paths.items()], backend.load_te,
                   backend.encode_text, backend.unload_te, notify, check_stop)
    _prepare_stage("image", image_jobs, backend.load_vae, backend.encode_image,
                   backend.unload_vae, notify, check_stop)
    check_stop()
    prompts = {key: _read(path) for key, path in prompts.items()}
    if keywords:
        # Load only the selected keyword at render time, even for an all-keywords preview.
        prompts["lora_positive"] = positives
    return result, prompts


def preview_positive(prompts: dict, index: int, *, lora=False):
    if lora and "lora_positive" in prompts:
        return _read(prompts["lora_positive"][index])
    return prompts["positive"]


def load_batch(records: list[dict]):
    """Return CPU latents, right-padded CPU embeddings, and a valid-token mask."""
    import torch
    from torch.nn.utils.rnn import pad_sequence

    if len({(r["width"], r["height"]) for r in records}) != 1:
        raise ValueError("同じ画像サイズのデータを1件以上まとめてください。")
    latents = torch.stack([_read(r["image_cache"]) for r in records])
    unique = {p: _read(p) for p in dict.fromkeys(r["text_cache"] for r in records)}
    texts = [unique[r["text_cache"]] for r in records]
    padded = pad_sequence(texts, batch_first=True)
    lengths = torch.tensor([len(t) for t in texts], device="cpu")
    mask = torch.arange(padded.shape[1], device="cpu")[None, :] < lengths[:, None]
    return latents, padded, mask.to(torch.int32)
