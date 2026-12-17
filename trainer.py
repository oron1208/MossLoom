# Adapted for MOSS Loom, 2026-12-16. See NOTICE.
"""MOSS Loom prefix and prefix-conditioned LoRA trainer. Torch runs in the worker."""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import sys
import time
import traceback
import uuid

from settings import CAPTION_FIELDS, TRIGGERS, check_paths, model_title, parse, read_config, save_json, defaults
from captions import trigger_for
from dataset import scan, fingerprint, prepare, load_batch, preview_positive
from tables import DIM, name_key, save_table
from lora_condition import load_condition

PREFIX = "@@LOOM "
VERSION = "moss-loom-state-1"


def emit(event, **data):
    print(PREFIX + json.dumps(dict(event=event, **data), ensure_ascii=False, allow_nan=False), flush=True)


def summarize(records):
    totals = collections.Counter(r["name"] for r in records)
    missing = collections.Counter(r["name"] for r in records if not r["has_caption"])
    return [dict(name=name, count=count, missing=missing[name]) for name, count in totals.items()]


def signature(c, data_id, names):
    keys = ("lr", "schedule", "logit_mean", "logit_std", "max_grad", "seed", "init_std",
            "steps", "batch", "resolution", "gradient_checkpointing", "vectors", "model_variant", "dit")
    settings = {k: c[k] for k in keys}
    # Keep previous checkpoints usable for unchanged captions and trigger-free LoRA.
    if c.get("del_tokens") or c.get("tag_dropout") or c.get("caption_dropout"):
        settings.update({k: c[k] for k in CAPTION_FIELDS})
    if c.get("remove_keyword_tags"):
        settings["remove_keyword_tags"] = True
    if c.get("mode") == "lora" and c.get("lora_trigger", "off") != "off":
        settings["lora_trigger"] = c["lora_trigger"]
    obj = [VERSION, data_id, names, settings]
    payload = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


class Cancelled(Exception):
    pass


class Run:
    def __init__(self, config):
        self.config = config
        folder = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
        self.path = Path(config["output"]) / f"{config['name']}-{folder}"
        self.path.mkdir(parents=True, exist_ok=False)
        self.control = self.path / "control"
        self.control.mkdir()
        self.step = 0
        self.last_table = self.last_lora = None
        self.folder = self.path
        self.phase = "lora" if config["mode"] == "lora" else "embedding"
        self.interrupted = False
        self.paused_time = 0.0
        save_json(self.path / "config.json", config)
        emit("run", path=str(self.path), total=config["lora_steps"] if self.phase == "lora" else config["steps"])

    def log(self, message):
        emit("log", text=str(message))

    def progress(self, stage, current, total, detail=""):
        emit("progress", stage=stage, current=current, total=total, text=str(detail))

    def requested(self, command):
        return (self.control / command).is_file()

    def consume(self, command):
        p = self.control / command
        if not p.is_file():
            return False
        p.unlink(missing_ok=True)
        return True

    def check_stop(self):
        if self.interrupted or self.requested("stop"):
            raise Cancelled()
        if not self.requested("pause"):
            return
        emit("paused", paused=True)
        start = time.monotonic()
        while self.requested("pause"):
            if self.interrupted or self.requested("stop"):
                raise Cancelled()
            time.sleep(0.25)
        self.paused_time += time.monotonic() - start
        emit("paused", paused=False)


class Sampling:
    """One shuffled example per keyword and update, with stable replay across resumes."""
    def __init__(self, records, names, seed):
        self.data = {n: [] for n in names}
        for r in records:
            self.data[r["name"]].append(r)
        self.seed = seed
        self.orders = {}

    def at(self, step, batch, *, lora=False):
        buckets = collections.defaultdict(list)
        for idx, (name, data) in enumerate(self.data.items()):
            epoch, offset = divmod(step, len(data))
            last_epoch, order = self.orders.get(idx, (None, None))
            if epoch != last_epoch:
                order = list(range(len(data)))
                random.Random(f"{self.seed}/{name}/{epoch}").shuffle(order)
                self.orders[idx] = epoch, order
            image = data[order[offset]]
            plan = image.get("lora_plan" if lora else "text_plan")
            if plan is not None:
                text_cache = plan.at(epoch)
                if text_cache != image["text_cache"]:
                    image = dict(image, text_cache=text_cache)
            buckets[image["height"], image["width"]].append((idx, image))
        for group in buckets.values():
            for start in range(0, len(group), batch):
                yield group[start:start + batch]


def lr_at(c, completed):
    n = c["steps"]
    if c["schedule"] == "constant":
        return c["lr"]
    # Decay over the final 10% of the scheduled updates. The LR reaches zero after update n.
    return c["lr"] * min(1.0, (n - completed) / max(1, n // 10))


def preview_indices(config, names):
    target = config["preview_artist"].strip()
    if not target:
        return [0]
    if target == "*":
        return list(range(len(names)))
    for i, name in enumerate(names):
        if name_key(name) == name_key(target):
            return [i]
    raise ValueError(f"プレビュー対象の「{target}」は画像フォルダにありません。空欄なら先頭の項目を使います。")


def restore(path, sig, weight, optimizer, config):
    import torch
    from safetensors import safe_open
    with safe_open(str(path), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        if meta.get("format") != VERSION:
            raise ValueError("MOSS Loom の再開ファイルを指定してください。")
        if meta.get("vectors_per_concept") != str(config["vectors"]):
            raise ValueError("再開元とキーワードあたりのベクトル数が異なります。")
        if (meta.get("model_variant") != config["model_variant"]
                or meta.get("base_model") != Path(config["dit"]).name or meta.get("signature") != sig):
            raise ValueError("再開情報とデータ・モデル・学習設定が一致しません。元の画像と設定を確認してください。")
        step = int(meta["step"])
        if not 0 < step < config["steps"]:
            raise ValueError("この学習は既に完了しているか、再開位置が不正です。")
        tensors = {}
        for key in ("prefix", "exp_avg", "exp_avg_sq"):
            if f.get_slice(key).get_shape() != list(weight.shape):
                raise ValueError("再開情報の項目数または次元が一致しません。")
            t = f.get_tensor(key)
            if t.dtype != torch.float32 or not torch.isfinite(t).all():
                raise ValueError("再開情報の数値が不正です。")
            tensors[key] = t.to(weight.device)
        if (tensors["exp_avg_sq"] < 0).any():
            raise ValueError("再開情報の分散が不正です。")
    with torch.no_grad():
        weight.copy_(tensors.pop("prefix"))
    optimizer.state[weight] = {"step": torch.tensor(float(step), dtype=torch.float32), **tensors}
    return step


def snapshot(run, sig, names, counts, weight, opt):
    """Write a standalone inference table and atomically refresh only this run's state."""
    from safetensors.torch import save_file
    if not run.step or (run.last_table and run.last_table[0] == run.step):
        return
    c = run.config
    state = opt.state[weight]
    values = weight.detach().cpu().contiguous()
    model_info = dict(base_model=Path(c["dit"]).name, model_variant=c["model_variant"],
                      vectors_per_concept=str(c["vectors"]))
    tmp = run.path / (uuid.uuid4().hex + ".tmp")
    target = run.path / "state.safetensors"
    try:
        save_file(dict(prefix=values, exp_avg=state["exp_avg"].detach().cpu().contiguous(),
                       exp_avg_sq=state["exp_avg_sq"].detach().cpu().contiguous()), str(tmp),
                  metadata={"format": VERSION, "step": str(run.step), "signature": sig, **model_info})
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)
    filename = run.path / f"{c['name']}-s{run.step:06d}.safetensors"
    save_table(filename, names, counts, values, extra=dict(
        trainer="MOSS Loom", **model_info,
        step=str(run.step), resolution=str(c["resolution"]), optimizer="Adam", schedule=c["schedule"]))
    run.last_table = (run.step, filename)
    emit("saved", step=run.step, path=str(filename), state=str(target))


def make_previews(run, model, names, ids, weight, prompts):
    import torch
    c = run.config
    size = c["resolution"] // 16
    folder = run.folder / "previews"
    folder.mkdir(exist_ok=True)
    for position, i in enumerate(ids, 1):
        run.check_stop()
        run.progress("preview", position, len(ids), f"{names[i]}   •   {run.step:,} 更新")
        path = folder / f"s{run.step:06d}-k{i+1:03d}.png"
        if not path.exists():
            with torch.no_grad():
                positive = preview_positive(prompts, i, lora=run.phase == "lora")
                pos = positive.to(device=model.device, dtype=torch.bfloat16)
                negative = prompts["negative"].to(device=model.device, dtype=torch.bfloat16)
                pos = torch.cat((weight[i].to(pos.dtype), pos), dim=0)
                image = model.render((128, size, size), pos.unsqueeze(0), negative.unsqueeze(0),
                                     c["seed"], c["preview_steps"], c["preview_cfg"], c["preview_shift"])
            tmp = path.with_suffix(".tmp")
            image.save(tmp, format="PNG")
            os.replace(tmp, path)
        emit("preview", path=str(path), step=run.step, name=names[i])


def accumulate(model, weight, entries, generator, c, *, lora=False):
    import torch
    from library.flux_train_utils import sample_truncated_logit_normal_indices

    if lora and (weight is None or weight.requires_grad or weight.ndim != 3 or weight.shape[1] < 1):
        raise ValueError("LoRA 学習には固定した Embedding が必要です。")
    index, examples = zip(*entries)
    latents, context, mask = load_batch(list(examples))
    dev = model.device
    latents = latents.to(dev, dtype=torch.float32)
    context = context.to(dev, dtype=torch.bfloat16)
    mask = mask.to(dev, dtype=torch.int32)
    rows = torch.tensor(index, dtype=torch.long, device=dev)
    prefix = weight.index_select(0, rows).to(context.dtype)  # [batch, K, DIM]
    context = torch.cat((prefix, context), dim=1)
    mask = torch.cat((mask.new_ones(prefix.shape[:2]), mask), dim=1)
    t = sample_truncated_logit_normal_indices(len(entries), 1000, c["logit_mean"], c["logit_std"], .95, .01)
    sigma = (1000 - t).to(dev, dtype=torch.float32) / 1000
    noise = torch.randn(latents.shape, generator=generator, device=dev, dtype=torch.float32)
    noisy = torch.lerp(latents, noise, sigma[:, None, None, None])
    pred = model.predict(noisy, sigma, context, mask)
    per_sample = (pred.float() - (noise - latents)).square().flatten(1).mean(dim=1)
    # One update covers every keyword exactly once, across all shape buckets.
    # Embeddings own separate rows. The shared adapter needs the mean over all rows.
    (per_sample.sum() / (len(weight) if lora else 1)).backward()
    return per_sample.detach().sum()


def gradient_norms(weight, total_loss, max_grad, first_step):
    """Check and clip each keyword's full K-by-D gradient, returning pre-clip norms."""
    import torch

    grad = weight.grad
    if grad is None:
        raise RuntimeError("ベクトルへ勾配が流れていません。モデルの設定を確認してください。")
    norms = torch.linalg.vector_norm(grad.flatten(1), dim=1)
    if not (torch.isfinite(norms).all() & torch.isfinite(total_loss)):
        raise FloatingPointError("損失または勾配が非有限値になりました。直前の保存分は保持しています。")
    if first_step and (norms == 0).any():
        raise RuntimeError("初回の勾配がゼロの項目があります。重みと入力を確認してください。")
    if max_grad > 0:
        scale = (max_grad / norms.clamp_min(torch.finfo(norms.dtype).tiny)).clamp_max(1)
        grad.mul_(scale[:, None, None])
    return norms


def train_stage(c, run, model, sampler, gen, names, ids, prompts, w, opt, save, adapter=None):
    import torch

    last_stat, last_time = run.step, time.monotonic()
    run.paused_time = 0.0
    speed = 0.0
    n = len(names)
    is_lora = run.phase == "lora"
    if is_lora != (adapter is not None) or w.requires_grad == is_lora:
        raise RuntimeError("学習対象と Embedding の固定設定が一致しません。")
    params = list(adapter.parameters()) if is_lora else [w]
    run.log(f"{n} 項目 × {w.shape[1]} ベクトル  /  学習パラメータ {sum(p.numel() for p in params):,} 個  /  {c['steps']:,} 更新")
    try:
        with (run.folder / "metrics.jsonl").open("x", encoding="utf-8") as metrics:
            while run.step < c["steps"]:
                run.check_stop()
                # Independent per-round RNG streams make resume and manual previews order-independent.
                seed = c["seed"] + (run.step + 1) * 1000003 + (17071 if is_lora else 0)
                torch.random.default_generator.manual_seed(seed)
                gen.manual_seed(seed)
                opt.zero_grad(set_to_none=True)
                lr = lr_at(c, run.step)
                for group in opt.param_groups:
                    group["lr"] = lr
                total_loss = torch.zeros((), device=model.device)
                for entries in sampler.at(run.step, c["batch"], lora=is_lora):
                    run.check_stop()
                    total_loss += accumulate(model, w, entries, gen, c, lora=is_lora)
                if is_lora:
                    if not torch.isfinite(total_loss) or any(p.grad is None for p in params):
                        raise RuntimeError("LoRA の損失が非有限値か、勾配のない層があります。")
                    norms = torch.nn.utils.clip_grad_norm_(params, c["max_grad"] or float("inf"),
                                                          error_if_nonfinite=True)
                    if run.step == 0 and norms == 0:
                        raise RuntimeError("LoRA に勾配が流れていません。")
                else:
                    norms = gradient_norms(w, total_loss, c["max_grad"], run.step == 0)
                opt.step()
                run.step += 1
                now = time.monotonic()
                elapsed = now - last_time - run.paused_time
                if elapsed >= 1 or not speed:
                    current = (run.step - last_stat) * n / max(elapsed, 0.001)
                    speed = .8 * speed + .2 * current if speed else current
                    last_time, last_stat = now, run.step
                    run.paused_time = 0.0
                m = dict(phase=run.phase, step=run.step, total=c["steps"], loss=float(total_loss) / n, lr=lr,
                         grad=float(norms.mean()), speed=speed, images=run.step * n,
                         eta=(c["steps"] - run.step) * n / max(speed, 1e-8),
                         vram=torch.cuda.max_memory_allocated(model.device) / 2**30)
                metrics.write(json.dumps(m, allow_nan=False) + "\n")
                if run.step % 10 == 0:
                    metrics.flush()
                emit("metric", **m)
                final = run.step == c["steps"]
                manual_preview = run.consume("preview")
                preview = manual_preview or (c["preview_every"] and (final or run.step % c["preview_every"] == 0))
                if run.consume("save") or final or (c["save_every"] and run.step % c["save_every"] == 0):
                    save()
                if preview and not run.interrupted and not run.requested("stop"):
                    begin = time.monotonic()
                    try:
                        make_previews(run, model, names, ids, w.detach(), prompts)
                    except Cancelled:
                        raise
                    except Exception:
                        run.log("プレビューを作成できませんでした。学習は継続します。\n" + traceback.format_exc())
                        torch.cuda.empty_cache()
                    last_time += time.monotonic() - begin
    except Cancelled:
        opt.zero_grad(set_to_none=True)
        save()
        raise Cancelled() from None


def train_lora(c, run, model, sampler, gen, names, ids, prompts, condition, data_id, resume):
    from lora_adapter import create_adapter, export_adapter
    from lora_state import make_optimizer, restore_state, save_state

    frozen, info = condition
    if frozen.requires_grad or tuple(frozen.shape) != (len(names), info["vectors"], DIM):
        raise RuntimeError("対応する固定 Embedding を読み込めませんでした。")
    run.phase, run.step = "lora", 0
    c = dict(c, vectors=info["vectors"])
    run.folder = run.path / "lora"
    run.folder.mkdir()
    trigger_mode = c.get("lora_trigger", "off")
    triggers = [trigger_for(c, name) for name in info["keywords"]] if trigger_mode != "off" else []
    save_json(run.folder / "config.json", c)
    save_json(run.folder / "pairing.json", dict(embedding=info, dataset_keywords=names,
                                               lora_trigger=trigger_mode, triggers=triggers,
                                               dit=Path(c["dit"]).name, target=c["lora_target"]))
    emit("phase", phase="lora", total=c["lora_steps"], table=c["lora_table"], vectors=info["vectors"])
    run.log(f"LoRA  /  固定辞書 {info['table']}  × 1.0  /  SHA-256 {info['sha256'][:12]}")
    run.log("キーワード  " + "、".join(info["keywords"][:20]) + (" …" if len(names) > 20 else ""))
    run.log(f"LoRA トリガー  {TRIGGERS[trigger_mode]}  " + "、".join(triggers[:20])
            + (" …" if len(triggers) > 20 else ""))
    if info["variant"] and info["variant"] != c["model_variant"]:
        run.log("注意  辞書の学習元と今回の DiT が異なります。生成時は今回の DiT を使ってください。")
    stage = dict(c, init_std=0.0)
    for key in ("steps", "lr", "schedule", "max_grad", "save_every"):
        stage[key] = c["lora_" + key]
    sig = signature(stage, data_id + info["sha256"], names)
    w = frozen.to(model.device).detach()
    run.check_stop()
    adapter = create_adapter(model.dit, c)
    if any(p.requires_grad for p in model.dit.parameters()):
        raise RuntimeError("DiT の固定を確認できないため LoRA 学習を中止します。")
    opt = make_optimizer(adapter, c)
    if resume:
        run.step = restore_state(resume, adapter, opt, sig, c)
        run.log(f"LoRA の {run.step:,} 更新目から再開します。")
    run.log(f"Rank {c['lora_rank']}  /  Alpha {c['lora_alpha']:g}  /  {c['lora_target']}  /  {c['lora_optimizer']}")
    meta = dict(trainer="MOSS Loom", base_model=Path(c["dit"]).name, model_variant=c["model_variant"],
                lora_target=c["lora_target"], requires_embedding="true", embedding_file=info["table"],
                embedding_sha256=info["sha256"], embedding_strength="1.0", vectors_per_concept=str(info["vectors"]),
                lora_trigger=trigger_mode, triggers_json=json.dumps(triggers, ensure_ascii=False),
                keywords_json=json.dumps(info["keywords"], ensure_ascii=False))

    def save():
        if not run.step or (run.last_lora and run.last_lora[0] == run.step):
            return
        state = run.folder / "lora_state.safetensors"
        save_state(state, adapter, opt, run.step, sig, c, meta)
        target = run.folder / f"{c['name']}-lora-s{run.step:06d}.safetensors"
        export_adapter(adapter, target, dict(meta, step=str(run.step), format="moss-loom-lora-1"))
        run.last_lora = run.step, target
        emit("lora_saved", step=run.step, path=str(target), state=str(state), table=c["lora_table"])

    train_stage(stage, run, model, sampler, gen, names, ids, prompts, w, opt, save, adapter)


def train(c, records, data_id, resume, run):
    import torch
    from kohya_backend import KohyaBackend

    stats = summarize(records)
    names = [r["name"] for r in stats]
    counts = {r["name"]: r["count"] for r in stats}
    ids = preview_indices(c, names)
    save_json(run.path / "dataset-summary.json", stats)
    emit("dataset", artists=stats)
    run.check_stop()
    condition = None
    if c["mode"] == "lora":
        # Fail before expensive cache/model work, including when resuming.
        condition = load_condition(Path(c["lora_table"]), names)
    else:
        emit("phase", phase="embedding", total=c["steps"], vectors=c["vectors"])
    model = KohyaBackend(c, run.log)
    gen = torch.Generator(device=model.device)
    gen.manual_seed(c["seed"])
    if condition is None:
        sig = signature(c, data_id, names)
        w = torch.nn.Parameter(torch.randn((len(names), c["vectors"], DIM), dtype=torch.float32,
                                           device=model.device, generator=gen) * c["init_std"])
        opt = torch.optim.Adam([w], lr=c["lr"], foreach=False)
        if resume:
            run.step = restore(resume, sig, w, opt, c)
            run.log(f"Embedding の {run.step:,} 更新目から再開します。")
    if c.get("remove_keyword_tags") or any(c.get(k) for k in ("del_tokens", "keep_tokens", "tag_dropout", "caption_dropout")):
        cleanup = "登録名を全削除 → " if c.get("remove_keyword_tags") else ""
        run.log(f"キャプション  Del {c['del_tokens']} → {cleanup}Keep {c['keep_tokens']}  /  "
                f"残り一括 {c['caption_dropout']:g}%  /  タグごと {c['tag_dropout']:g}%"
                + (f"  /  最大 {c['tag_variants']} パターン" if 0 < c["tag_dropout"] < 100 else ""))
    keywords = dict(zip(names, condition[1]["keywords"], strict=True)) if condition is not None else None
    prepared, prompts = prepare(c, records, model, run.progress, run.check_stop,
                                keywords=keywords, preview_ids=ids)
    run.check_stop()
    sampler = Sampling(prepared, names, c["seed"])
    run.progress("model", 0, 1, f"{model_title(c['model_variant'], c['dit'])} を読み込み中")
    model.load_dit()
    run.check_stop()
    if condition is None:
        train_stage(c, run, model, sampler, gen, names, ids, prompts, w, opt,
                    lambda: snapshot(run, sig, names, counts, w, opt))
        if c["mode"] == "embedding":
            return
        run.check_stop()
        if not run.last_table or run.last_table[0] != c["steps"]:
            raise RuntimeError("最終 Embedding が未保存のため LoRA に進めません。")
        del opt, w
        table = run.last_table[1]
        c = dict(c, mode="lora", lora_table=str(table))
        condition = load_condition(table, names)
        resume = None
        run.log("Embedding 完了  /  最終辞書を固定し、準備済みの画像とキャプションで LoRA に進みます。")
    train_lora(c, run, model, sampler, gen, names, ids, prompts, condition, data_id, resume)


def resolve_resume(path):
    path = Path(path).expanduser().resolve()
    if path.is_dir():
        path = next((p for p in (path / "lora/lora_state.safetensors", path / "lora_state.safetensors",
                                path / "state.safetensors") if p.is_file()), path)
    if not path.is_file() or path.name not in ("state.safetensors", "lora_state.safetensors"):
        raise ValueError("実行フォルダ、state.safetensors または lora_state.safetensors を選んでください。")
    return path


def main():
    ap = argparse.ArgumentParser(description="MOSS Loom で MOSS-Image 用のキーワードを学習")
    ap.add_argument("--config", type=Path, help="学習設定 JSON")
    ap.add_argument("--stdio-config", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--resume", type=Path, help="再開元フォルダまたは各段階の再開ファイル")
    ap.add_argument("--scan", action="store_true", help="画像・キャプションの集計のみ")
    ap.add_argument("--check", action="store_true", help="パスとデータセットの確認のみ")
    ap.add_argument("--accept-backend", action="store_true", help="既定以外の信頼済み sd-scripts パスを明示許可")
    args = ap.parse_args()
    resume = resolve_resume(args.resume) if args.resume else None
    if not args.config and not resume and not args.stdio_config:
        ap.error("--config または --resume を指定してください。")
    raw = (json.load(sys.stdin) if args.stdio_config
           else read_config(args.config or resume.parent / "config.json", resume=bool(resume)))
    if resume:
        raw.setdefault("lora_trigger", "off")
    c = parse(raw)
    if resume and (resume.name == "lora_state.safetensors") != (c["mode"] == "lora"):
        raise ValueError("再開データの段階と学習モードが異なります。再開データと同じ場所の config.json を使ってください。")
    check_paths(c, training=not args.scan)
    records = scan(c)
    if not records:
        raise ValueError("対象の画像が見つかりません。")
    report = summarize(records)
    names = [row["name"] for row in report]
    if args.scan or args.check:
        emit("dataset", artists=report)
        if args.check:
            preview_indices(c, names)
            if c["mode"] == "lora":
                _, info = load_condition(Path(c["lora_table"]), names)
                emit("log", text=f"固定 Embedding  /  {info['table']}  /  {len(names)} 項目 × {info['vectors']} ベクトル")
                if info["variant"] and info["variant"] != c["model_variant"]:
                    emit("log", text="注意  辞書と今回の DiT は学習元が異なります。")
            elif c["mode"] == "chain":
                emit("log", text="Embedding が最終更新まで完了した時点で、その辞書を固定して LoRA に進みます。")
        emit("done", text="フォルダを集計しました。" if args.scan else "画像と指定先を確認しました。モデルの実行はしていません。")
        return
    if not args.accept_backend and Path(c["backend"]) != Path(defaults()["backend"]).resolve():
        raise ValueError("指定先の sd-scripts を信頼できる場合のみ --accept-backend を指定してください。")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      TOKENIZERS_PARALLELISM="false", HF_HUB_DISABLE_PROGRESS_BARS="1")
    data_id = fingerprint(c, records)
    preview_indices(c, names)
    run = Run(c)
    # Ctrl+C requests a stop at a safe boundary. Never interrupt the Adam update or a save.
    signal.signal(signal.SIGINT, lambda *_: setattr(run, "interrupted", True))
    try:
        train(c, records, data_id, resume, run)
    except (Cancelled, KeyboardInterrupt):
        if run.last_lora:
            reason = "LoRA と再開用データを保存して終了しました。"
        elif run.last_table:
            reason = "Embedding を保存して終了しました。LoRA の新しい重みはありません。"
        else:
            reason = "初回更新前に中止しました。元のデータは保持されています。"
        emit("stopped", text=reason)
        return
    emit("done", text="学習が完了しました。")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        traceback.print_exc()
        hint = ""
        if "out of memory" in str(exc).lower():
            hint = "  VRAM 不足です。他のモデルを解放し、解像度512・同時処理1枚・再計算オンから試してください。"
        emit("error", text=f"{type(exc).__name__}  {exc}{hint}")
        sys.exit(1)
