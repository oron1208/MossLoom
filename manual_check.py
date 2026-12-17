# Adapted for MOSS Loom, 2026-12-16. See NOTICE.
"""Optional CPU-only check, explicitly launched by the user. Never starts ComfyUI."""
from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile

os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")

import torch
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from settings import MODEL_FILES, defaults, model_path, model_title, parse, preset_for, read_config, save_json
from dataset import scan, prepare, load_batch, fingerprint
from tables import save_table, inspect_table, export_table, merge_tables
from trainer import (Run, Sampling, snapshot, restore, signature, summarize, accumulate,
                     gradient_norms, make_previews)
from comfyui.moss_loom.prefix import apply_prefix
from manual_captions import CPUEncoder, check_captions
import studio  # import the GUI without opening a window


def require(value, message):
    if not value:
        raise RuntimeError(message)


def expect_error(error, func, *args):
    try:
        func(*args)
    except error:
        return
    raise RuntimeError(f"{func.__name__} が {error.__name__} を返しませんでした。")


class Stub(CPUEncoder):
    """Dummy encoders and a differentiable output for checking shapes and gradient routing."""
    device = torch.device("cpu")

    def __init__(self, vectors):
        self.vectors = vectors
        self.preview = None

    def predict(self, x_t, sigma, context, mask):
        k = self.vectors
        require(context.shape == (2, k + 4, 4096), "prefix の形状")
        require(mask.tolist() == [[1] * (k + 3) + [0], [1] * (k + 4)], "マスクの追加")
        return context[:, :k, 0].float().mean(1).view(-1, 1, 1, 1).expand_as(x_t)

    def render(self, latent_shape, positive, negative, *args):
        self.preview = positive, negative
        return Image.new("RGB", (8, 8))


def check_node(path, weight, k):
    original = torch.zeros(1, 2, 4096)
    info = {"attention_mask": torch.tensor([[1, 0]]), "context_attention_bias": torch.tensor([[0., -1.]])}
    conditioning = [[original, info]]
    out, resolved = apply_prefix(conditioning, path, "ミナ, blue sky")
    target = weight[[2, 1]].reshape(1, 2 * k, 4096)
    context, meta = out[0]
    require(torch.equal(context, torch.cat((target, original), dim=1)), "ノードでの挿入順")
    require("ミナ" in resolved and "blue_sky" in resolved and f"K={k}" in resolved, "ノードの解決結果")
    require(meta["attention_mask"].tolist() == [[1] * (2 * k + 1) + [0]]
            and meta["context_attention_bias"].tolist() == [[0.] * (2 * k + 1) + [-1.]], "ノードのマスク")
    require(info["attention_mask"].shape == (1, 2) and apply_prefix(conditioning, path, "")[0] is conditioning,
            "元の条件の保持と空欄での無効化")


def check_vectors(folder, config, records, names):
    from manual_lora import check_handoff, check_lora

    k = config["vectors"]
    data_id = fingerprint(config, records)
    sig = signature(config, data_id, names)
    dummy = Stub(k)
    data, prompts = prepare(config, records, dummy, lambda *_: None, lambda: None)
    batches = list(Sampling(data, names, 42).at(0, 2))
    require(len(batches) == 1 and load_batch(data)[2].sum() == 7, "バッチとキャッシュ")
    initial = torch.ones(2, k, 4096)
    initial[:, :, 1] = torch.arange(2 * k).view(2, k)  # Identify individual tokens and their order.
    w = torch.nn.Parameter(initial)
    opt = torch.optim.Adam([w], lr=0.05, foreach=False)
    loss = accumulate(dummy, w, batches[0], torch.Generator().manual_seed(42), config)
    require((w.grad[:, :, 0] != 0).all() and (w.grad[:, :, 1:] == 0).all(), "全ベクトルの勾配")
    before = w.grad.flatten(1).norm(dim=1)
    limit = float(before.min()) / 2
    norms = gradient_norms(w, loss, limit, True)
    require(torch.allclose(before, norms) and torch.allclose(w.grad.flatten(1).norm(dim=1),
            torch.full_like(before, limit)), "キーワード単位の勾配クリッピング")
    opt.step()
    run = Run(config)
    run.step = 1
    snapshot(run, sig, names, dict.fromkeys(names, 1), w, opt)
    make_previews(run, dummy, names, [1], w.detach(), prompts)
    positive, negative = dummy.preview
    require(torch.equal(positive[0], torch.cat((w[1].bfloat16(), prompts["positive"])))
            and torch.equal(negative[0], prompts["negative"]), "プレビュー条件")

    state = run.path / "state.safetensors"
    w2 = torch.nn.Parameter(torch.zeros_like(w))
    opt2 = torch.optim.Adam([w2], lr=0.05, foreach=False)
    for changed in (dict(config, vectors=2), dict(config, model_variant="custom"), dict(config, dit="other.bin"),
                    dict(config, tag_dropout=20.0)):
        other_sig = signature(changed, data_id, names)
        require(other_sig != sig, "学習条件の変更検出")
        expect_error(ValueError, restore, state, other_sig, w2, opt2, changed)
    require(restore(state, sig, w2, opt2, config) == 1 and torch.equal(w, w2), "再開時の重み")
    trained = run.last_table[1]
    table = inspect_table(trained)
    shape = [2, 4096] if k == 1 else [2, k, 4096]
    saved = load_file(str(trained))["weight"]
    require(table["shape"] == shape and table["vectors"] == k and list(saved.shape) == shape
            and torch.equal(saved.view_as(w), w), "保存後の形状と重み")
    require(table["metadata"]["model_variant"] == config["model_variant"]
            and table["metadata"]["vectors_per_concept"] == str(k), "モデルとベクトル数の記録")
    with safe_open(str(trained), framework="pt", device="cpu") as file:
        meta = file.metadata()
    mismatch = folder / f"mismatch-{k}.safetensors"
    save_file({"weight": saved}, str(mismatch), metadata=dict(meta, vectors_per_concept="2"))
    expect_error(ValueError, inspect_table, mismatch)
    if k == 1:
        old = folder / "legacy.safetensors"
        meta.pop("vectors_per_concept")
        meta.pop("model_variant")
        save_file({"weight": saved}, str(old), metadata=meta)
        require(inspect_table(old)["vectors"] == 1, "従来の 2 次元辞書の読み取り")
    for param, optim in ((w, opt), (w2, opt2)):
        optim.zero_grad(set_to_none=True)
        param.sum().backward()
        optim.step()
    require(torch.equal(w, w2), "更新再開後の Adam")
    print(f"OK  K={k}  疑似入力の勾配、マスク、プレビュー条件、保存と再開")

    base = save_table(folder / f"base-{k}.safetensors", ["demo"], {"demo": 2}, torch.zeros_like(saved[:1]),
                      extra={"model_variant": config["model_variant"], "base_model": Path(config["dit"]).name})
    out = merge_tables(base, trained, folder / f"combined-{k}.safetensors")
    result = export_table(out, folder / f"copy-{k}.safetensors")
    combined = inspect_table(result)
    require(combined["artists"] == ["demo", *names] and combined["counts"] == {"demo": 2, **table["counts"]}
            and combined["vectors"] == k, "辞書の結合")
    weight = load_file(str(result))["weight"]
    require(torch.equal(weight, torch.cat((torch.zeros_like(saved[:1]), saved))), "結合前の重みの保持")
    replacement = save_table(folder / f"new-{k}.safetensors", ["blue sky"], {"blue sky": 3},
                             torch.zeros_like(saved[:1]))
    updated = merge_tables(result, replacement, folder / f"replace-{k}.safetensors", True)
    expected = weight.clone()
    expected[1].zero_()
    require(torch.equal(load_file(str(updated))["weight"], expected)
            and inspect_table(updated)["counts"]["blue_sky"] == 3, "置換後の行順と画像枚数")
    expect_error(FileExistsError, export_table, out, result)
    check_node(result, weight, k)
    print(f"OK  K={k}  辞書の結合、書き出し、上書き防止、同梱ノードの検索と挿入")
    check_lora(trained, names, batches[0], config)
    if k == 4:
        check_handoff(config, records, data_id)
    return trained


def check_presets(folder):
    # Only touch empty placeholders in the manual check's temporary directory.
    for preset, filename in MODEL_FILES.items():
        path = folder / filename
        path.touch()
        require(Path(model_path(preset, folder / "previous.safetensors")) == path, "同じフォルダの DiT を優先")
        require(preset_for(path) == preset_for(filename.upper()) == preset, "モデル選択の自動判別")
        config = parse({"dit": str(path), "model_variant": preset})
        require(config["model_variant"] == ("custom" if preset == "kromoss" else preset), "学習形式の維持")
    require(preset_for("my-model.safetensors") == "custom", "別名の DiT は手動設定")
    saved = folder / "legacy-kromoss.json"
    save_json(saved, dict(defaults(), model_variant="custom", dit=str(folder / MODEL_FILES["kromoss"])))
    restored = parse(read_config(saved, resume=True))
    require(restored["model_variant"] == "custom" and preset_for(restored["dit"]) == "kromoss"
            and model_title(restored["model_variant"], restored["dit"]) == "Kromoss v3", "旧 Kromoss 設定の復元")
    expect_error(ValueError, parse, {"model_variant": "kromoss", "dit": MODEL_FILES["sft"]})
    print("OK  モデル選択と旧 Kromoss 設定の読み込み")


def check(folder):
    check_presets(folder)
    config = defaults()
    config.update(dataset=str(folder / "data"), output=str(folder / "runs"), cache=str(folder / "cache"),
                  steps=3, batch=2, resolution=512)
    for name, caption in (("blue_sky", "blue"), ("ミナ", "green")):
        directory = folder / "data" / name
        directory.mkdir(parents=True)
        Image.new("RGB", (64, 64), caption).save(directory / "one.png")
        (directory / "one.txt").write_text(caption, encoding="utf-8-sig")
    # Use tiny file placeholders for model identity. No actual model is opened.
    for key in ("te", "vae", "dit"):
        p = folder / (key + ".bin")
        p.touch()
        config[key] = str(p)
    tok = folder / "tokens"
    tok.mkdir()
    config["tokenizer"] = str(tok)
    records = scan(config)
    names = [s["name"] for s in summarize(records)]
    require(names == ["blue_sky", "ミナ"], "キーワードと順番")
    check_captions(config, records)
    backend = Path(config["backend"]).resolve()
    sys.path.insert(0, str(backend))
    import library
    require(Path(library.__file__).resolve().parent == backend / "library", "sd-scripts の読み込み先")
    from library import moss_image_utils, flux2_vae, moss_image_train_utils
    require(callable(moss_image_utils.load_moss_image_model) and callable(flux2_vae.load_flux2_vae)
            and callable(moss_image_train_utils.generate_latents), "MOSS の関数がありません。")
    print("OK  画像・説明文の読み取りと sd-scripts の関数")
    single = check_vectors(folder, dict(config, vectors=1, model_variant="base"), records, names)
    multi = check_vectors(folder, dict(config, vectors=4, model_variant="sft"), records, names)
    expect_error(ValueError, merge_tables, single, multi, folder / "incompatible.safetensors", True)
    print("OK  ベクトル数が異なる辞書の結合防止")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="loom-cpu-") as folder:
        check(Path(folder))
    print("PASS  CPU での確認が完了しました。実モデルでの学習・画像生成と ComfyUI の起動は対象外です。")
