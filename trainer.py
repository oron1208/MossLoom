# Adapted for MOSS Loom, 2026-12-16. See NOTICE.
"""MOSS Loom single-device prefix trainer. Import torch only in the worker."""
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

from settings import MODEL_TITLES, check_paths, parse, read_config, save_json, defaults
from dataset import scan, fingerprint, prepare, load_batch
from tables import DIM, name_key, save_table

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
    obj = [VERSION, data_id, names, {k: c[k] for k in keys}]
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
        self.last_table = None
        self.interrupted = False
        self.paused_time = 0.0
        save_json(self.path / "config.json", config)
        emit("run", path=str(self.path), total=config["steps"])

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

    def at(self, step, batch):
        buckets = collections.defaultdict(list)
        for idx, (name, data) in enumerate(self.data.items()):
            epoch, offset = divmod(step, len(data))
            last_epoch, order = self.orders.get(idx, (None, None))
            if epoch != last_epoch:
                order = list(range(len(data)))
                random.Random(f"{self.seed}/{name}/{epoch}").shuffle(order)
                self.orders[idx] = epoch, order
            image = data[order[offset]]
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
    folder = run.path / "previews"
    folder.mkdir(exist_ok=True)
    for position, i in enumerate(ids, 1):
        run.check_stop()
        run.progress("preview", position, len(ids), f"{names[i]}   •   {run.step:,} 更新")
        path = folder / f"s{run.step:06d}-k{i+1:03d}.png"
        if not path.exists():
            with torch.no_grad():
                pos = prompts["positive"].to(device=model.device, dtype=torch.bfloat16)
                negative = prompts["negative"].to(device=model.device, dtype=torch.bfloat16)
                pos = torch.cat((weight[i].to(pos.dtype), pos), dim=0)
                image = model.render((128, size, size), pos.unsqueeze(0), negative.unsqueeze(0),
                                     c["seed"], c["preview_steps"], c["preview_cfg"], c["preview_shift"])
            tmp = path.with_suffix(".tmp")
            image.save(tmp, format="PNG")
            os.replace(tmp, path)
        emit("preview", path=str(path), step=run.step, name=names[i])


def accumulate(model, weight, entries, generator, c):
    import torch
    from library.flux_train_utils import sample_truncated_logit_normal_indices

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
    # Each keyword appears once per update. Summation preserves its gradient scale across batches.
    per_sample.sum().backward()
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


def train(c, records, sig, resume, run):
    import torch
    from kohya_backend import KohyaBackend

    stats = summarize(records)
    names = [r["name"] for r in stats]
    counts = {r["name"]: r["count"] for r in stats}
    ids = preview_indices(c, names)
    save_json(run.path / "dataset-summary.json", stats)
    emit("dataset", artists=stats)
    run.check_stop()
    model = KohyaBackend(c, run.log)
    gen = torch.Generator(device=model.device)
    gen.manual_seed(c["seed"])
    w = torch.nn.Parameter(torch.randn((len(names), c["vectors"], DIM), dtype=torch.float32, device=model.device,
                                       generator=gen) * c["init_std"])
    opt = torch.optim.Adam([w], lr=c["lr"], foreach=False)
    if resume:
        run.step = restore(resume, sig, w, opt, c)
        run.log(f"前回の {run.step:,} 更新目から再開します。")
    prepared, prompts = prepare(c, records, model, run.progress, run.check_stop)
    run.check_stop()
    sampler = Sampling(prepared, names, c["seed"])
    run.progress("model", 0, 1, f"{MODEL_TITLES[c['model_variant']]} を読み込み中")
    model.load_dit()
    run.check_stop()
    last_stat, last_time = run.step, time.monotonic()
    run.paused_time = 0.0
    speed = 0.0
    n = len(names)
    run.log(f"{n} 項目 × {c['vectors']} ベクトル  /  学習パラメータ {w.numel():,} 個  /  {c['steps']:,} 更新")
    try:
        with (run.path / "metrics.jsonl").open("x", encoding="utf-8") as metrics:
            while run.step < c["steps"]:
                run.check_stop()
                # Independent per-round RNG streams make resume and manual previews order-independent.
                seed = c["seed"] + (run.step + 1) * 1000003
                torch.random.default_generator.manual_seed(seed)
                gen.manual_seed(seed)
                opt.zero_grad(set_to_none=True)
                lr = lr_at(c, run.step)
                opt.param_groups[0]["lr"] = lr
                total_loss = torch.zeros((), device=model.device)
                for entries in sampler.at(run.step, c["batch"]):
                    run.check_stop()
                    total_loss += accumulate(model, w, entries, gen, c)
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
                m = dict(step=run.step, total=c["steps"], loss=float(total_loss) / n, lr=lr,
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
                    snapshot(run, sig, names, counts, w, opt)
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
        snapshot(run, sig, names, counts, w, opt)
        raise Cancelled() from None


def resolve_resume(path):
    path = Path(path).expanduser().resolve()
    if path.is_dir():
        path = path / "state.safetensors"
    if not path.is_file() or path.name != "state.safetensors":
        raise ValueError("再開する実行フォルダ、またはフォルダ内の state.safetensors を指定してください。")
    return path


def main():
    ap = argparse.ArgumentParser(description="MOSS Loom で MOSS-Image 用のキーワードを学習")
    ap.add_argument("--config", type=Path, help="学習設定 JSON")
    ap.add_argument("--stdio-config", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--resume", type=Path, help="再開元フォルダまたは state.safetensors")
    ap.add_argument("--scan", action="store_true", help="画像・キャプションの集計のみ")
    ap.add_argument("--check", action="store_true", help="パスとデータセットの確認のみ")
    ap.add_argument("--accept-backend", action="store_true", help="既定以外の信頼済み sd-scripts パスを明示許可")
    args = ap.parse_args()
    resume = resolve_resume(args.resume) if args.resume else None
    if not args.config and not resume and not args.stdio_config:
        ap.error("--config または --resume を指定してください。")
    c = parse(json.load(sys.stdin) if args.stdio_config else read_config(args.config or resume.parent / "config.json"))
    check_paths(c, training=not args.scan)
    records = scan(c)
    if not records:
        raise ValueError("対象の画像が見つかりません。")
    report = summarize(records)
    if args.scan or args.check:
        emit("dataset", artists=report)
        if args.check:
            preview_indices(c, [row["name"] for row in report])
        emit("done", text="フォルダを集計しました。" if args.scan else "画像と指定先を確認しました。モデルの実行はしていません。")
        return
    if not args.accept_backend and Path(c["backend"]) != Path(defaults()["backend"]).resolve():
        raise ValueError("指定先の sd-scripts を信頼できる場合のみ --accept-backend を指定してください。")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      TOKENIZERS_PARALLELISM="false", HF_HUB_DISABLE_PROGRESS_BARS="1")
    data_id = fingerprint(c, records)
    names = [row["name"] for row in report]
    preview_indices(c, names)
    run = Run(c)
    # Ctrl+C requests a stop at a safe boundary. Never interrupt the Adam update or a save.
    signal.signal(signal.SIGINT, lambda *_: setattr(run, "interrupted", True))
    try:
        train(c, records, signature(c, data_id, names), resume, run)
    except (Cancelled, KeyboardInterrupt):
        emit("stopped", text="保存して終了しました。" if run.last_table else "開始前または初回更新前に中止しました。元のデータは保持されています。")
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
