# Adapted for MOSS Loom, 2026-12-16. See NOTICE.
"""MOSS Loom settings. Model discovery and validation require no CUDA imports."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import uuid

HOME = Path(__file__).resolve().parent
BACKEND = Path(os.getenv("LOOM_SD_SCRIPTS") or HOME / "sd-scripts").expanduser().resolve()
COMFY = Path(os.getenv("LOOM_COMFYUI") or HOME.parent / "ComfyUI").expanduser().resolve()
MODELS = COMFY / "models"
EMBEDDINGS = MODELS / "embeddings"
MODES = {"embedding": "Embedding", "chain": "Embedding → LoRA", "lora": "既存辞書 → LoRA"}
TRIGGERS = {"keyword": "登録名", "artist": "@登録名", "off": "追加しない"}
CAPTION_FIELDS = ("del_tokens", "keep_tokens", "tag_dropout", "caption_dropout", "tag_variants")
HF_HOME = Path(os.getenv("HF_HOME") or Path.home() / ".cache/huggingface")
TOKEN_ROOT = Path(os.getenv("HF_HUB_CACHE") or HF_HOME / "hub") / "models--OpenMOSS-Team--MOSS-Image-Base/snapshots"
LAST = HOME / "settings.local.json"
MODEL_FILES = {"base": "moss_image_base_bf16.safetensors", "sft": "moss_image_sft_bf16.safetensors",
               "kromoss": "kromoss_bf16_OPD-priming.safetensors"}
MODEL_TITLES = {"base": "MOSS-Image Base", "sft": "MOSS-Image SFT",
                "kromoss": "Kromoss v3", "custom": "手動設定"}


def preset_for(path):
    filename = Path(str(path).strip()).name.casefold()
    return next((key for key, val in MODEL_FILES.items() if filename == val.casefold()), "custom")


def variant_for(path):
    # Kromoss is a named GUI preset. Keep legacy state signatures and ComfyUI tables readable.
    preset = preset_for(path)
    return "custom" if preset == "kromoss" else preset


def model_title(variant, path):
    if variant == "custom" and preset_for(path) == "kromoss":
        return MODEL_TITLES["kromoss"]
    return MODEL_TITLES.get(variant, "DiT")


def model_path(variant, current=""):
    """Prefer a sibling checkpoint when switching between known variants."""
    filename = MODEL_FILES[variant]
    roots = [MODELS / "diffusion_models", MODELS / "diffusion_models/MOSS"]
    if variant == "kromoss":
        roots.append(MODELS / "diffusion_models/Kromoss")
    if current:
        roots.insert(0, Path(current).parent)
    return str(next((p / filename for p in roots if (p / filename).is_file()), roots[0] / filename))


def tokenizer_path():
    if os.getenv("LOOM_TOKENIZER"):
        return str(Path(os.environ["LOOM_TOKENIZER"]).expanduser().resolve())
    if (HOME / "models/tokenizer/tokenizer.json").is_file():
        return str(HOME / "models/tokenizer")
    for file in sorted(TOKEN_ROOT.glob("*/tokenizer/tokenizer.json"), reverse=True):
        if file.with_name("tokenizer_config.json").is_file():
            return str(file.parent)
    return ""


def defaults():
    return dict(
        dataset="", single_name="", fallback_caption="an illustration",
        del_tokens=0, remove_keyword_tags=False, keep_tokens=0, tag_dropout=0.0, caption_dropout=0.0, tag_variants=3,
        output=str(HOME / "runs"), cache=str(HOME / "cache"), name="loom",
        backend=str(BACKEND),
        model_variant="base", dit=model_path("base"), vectors=1,
        te=str(MODELS / "text_encoders/qwen3.5_9b_int8_convrot.safetensors"),
        vae=str(MODELS / "vae/flux2-vae.safetensors"), tokenizer=tokenizer_path(),
        gpu=default_gpu(), resolution=512, steps=1000, lr=0.05, seed=42, batch=1,
        gradient_checkpointing=True, save_every=200, preview_every=0,
        preview_steps=20, preview_cfg=4.0, preview_shift=5.0,
        preview_prompt="an illustration of a person in a blue coat walking along a sunlit riverside, trees, soft light",
        negative_prompt="watermark, signature, text", preview_artist="",
        logit_mean=-1.09, logit_std=0.95, max_grad=0.0, init_std=0.02,
        schedule="wsd", mode="embedding", lora_table="", lora_trigger="keyword",
        lora_steps=2000, lora_rank=4, lora_alpha=4.0, lora_lr=0.00002,
        lora_target="attention", lora_optimizer="AdamW", lora_weight_decay=0.01,
        lora_schedule="constant", lora_save_every=250, lora_max_grad=1.0,
    )


def default_gpu():
    value = os.environ.get("LOOM_GPU", "").strip()
    return int(value) if re.fullmatch(r"[0-9]{1,3}", value) and int(value) <= 127 else 0


LIMITS = dict(vectors=(1, 16),
    del_tokens=(0, 4096), keep_tokens=(0, 4096), tag_dropout=(0, 100),
    caption_dropout=(0, 100), tag_variants=(1, 8),
    lora_steps=(1, 2_000_000), lora_rank=(1, 128), lora_alpha=(1e-5, 1024),
    lora_lr=(1e-8, 1.0), lora_weight_decay=(0, 10), lora_max_grad=(0, 10000),
    lora_save_every=(0, 2_000_000),
    resolution=(512, 1024), steps=(1, 2_000_000), seed=(0, 2**31 - 1),
    batch=(1, 64), gpu=(0, 127), lr=(1e-8, 5.0), save_every=(0, 2_000_000),
    preview_every=(0, 2_000_000), preview_steps=(1, 150), preview_cfg=(1, 20),
    preview_shift=(0.1, 50), logit_mean=(-5, 5), logit_std=(0.05, 5),
    init_std=(0.00001, 10), max_grad=(0, 10000),
)
FIELDS = dict(vectors="ベクトル数", steps="更新回数", lr="学習率", seed="シード", batch="同時処理枚数",
              del_tokens="Del 先頭削除", keep_tokens="Keep 先頭保護", tag_dropout="タグごと (%)",
              caption_dropout="残り一括 (%)", tag_variants="抽選パターン数",
              save_every="保存間隔", preview_every="プレビュー間隔", preview_steps="生成ステップ",
              preview_cfg="CFG", preview_shift="シフト", gpu="GPU 番号", logit_mean="Logit 平均",
              logit_std="Logit 標準偏差", init_std="初期値の標準偏差", max_grad="勾配の上限",
              lora_steps="LoRA 更新回数", lora_rank="Rank", lora_alpha="Alpha",
              lora_lr="LoRA 学習率", lora_weight_decay="Weight decay", lora_max_grad="LoRA 勾配の上限",
              lora_save_every="LoRA 保存間隔", resolution="解像度")
PATHS = ("dataset", "output", "cache", "dit", "te", "vae", "tokenizer", "backend", "lora_table")


def read_config(path, *, resume=False):
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or not data.keys() & {"steps", "dataset", "single_name"}:
        raise ValueError("このツールで保存した学習設定 JSON を選択してください。")
    unknown = set(data) - defaults().keys()
    if unknown:
        raise ValueError("不明な設定項目 " + ", ".join(sorted(unknown)))
    if "model_variant" not in data and data.get("dit"):
        data["model_variant"] = variant_for(data["dit"])
    if not data.get("dit") and data.get("model_variant") in MODEL_FILES:
        data["dit"] = model_path(data["model_variant"])
    # Existing runs predate text triggers. Reproduce their original conditioning on resume.
    if resume:
        data.setdefault("lora_trigger", "off")
    return {**defaults(), **data}


def save_json(path, values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_text(json.dumps(values, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                       encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def valid_stem(name):
    name = name.strip()
    if (not re.fullmatch(r"[\w][\w .-]{0,79}", name) or name.endswith((".", " "))
            or Path(name).is_reserved()):
        raise ValueError("出力名は80文字以内の文字・数字・空白・_・-・. で指定してください。拡張子は不要です。")
    return name


def number(key, value, kind):
    low, high = LIMITS[key]
    try:
        if isinstance(value, bool) or (kind is int and isinstance(value, float) and not value.is_integer()):
            raise ValueError()
        result = kind(value)
        if not math.isfinite(result) or not low <= result <= high:
            raise ValueError()
        return result
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{FIELDS[key]} は {low} 〜 {high} の範囲で指定してください。") from None


def parse(values):
    config = defaults()
    mode = values.get("mode", "embedding")
    if mode not in MODES:
        raise ValueError("学習モードを選んでください。")
    for key, default in list(config.items()):
        # Ignore unfinished edits in hidden controls. Save valid values for future mode switches.
        hidden = ((mode == "embedding" and key.startswith("lora_")) or
                  (mode == "lora" and key in ("steps", "vectors", "lr", "init_std", "max_grad", "save_every")))
        v = values.get(key, default)
        if key in LIMITS:
            try:
                v = number(key, v, type(default))
            except ValueError:
                if hidden:
                    continue
                raise
        elif isinstance(default, bool):
            if type(v) is not bool:
                raise ValueError(f"{key} はオンまたはオフを選択してください。")
        elif not isinstance(v, str):
            raise ValueError(f"{key} の形式が不正です。")
        else:
            v = v.strip()
        config[key] = v
    if config["resolution"] not in (512, 768, 1024) or config["schedule"] not in ("wsd", "constant"):
        raise ValueError("解像度または学習率スケジュールの指定を確認してください。")
    if config["lora_trigger"] not in TRIGGERS:
        raise ValueError("LoRA のトリガーは登録名、@登録名、追加しないのいずれかを選択してください。")
    for field, choices in (("lora_schedule", ("constant", "wsd")), ("lora_target", ("attention", "all")),
                           ("lora_optimizer", ("AdamW", "AdamW8bit"))):
        if config[field] not in choices:
            raise ValueError(f"{field} の指定を確認してください。")
    config["name"] = valid_stem(config["name"])
    if config["model_variant"] not in MODEL_TITLES:
        raise ValueError("モデルは Base、SFT、Kromoss、手動設定のいずれかを選択してください。")
    if "dit" not in values and config["model_variant"] in MODEL_FILES:
        config["dit"] = model_path(config["model_variant"])
    if config["model_variant"] == "kromoss":
        if preset_for(config["dit"]) != "kromoss":
            raise ValueError("Kromoss v3 の DiT を指定するか、手動設定を選んでください。")
        config["model_variant"] = "custom"
    if config["dit"]:
        actual = variant_for(config["dit"])
        if "model_variant" not in values:
            config["model_variant"] = actual
        elif actual != config["model_variant"] and config["model_variant"] != "custom":
            raise ValueError("DiT とモデルの指定が異なります。モデルを選び直すか、手動設定を選んでください。")
    for key in PATHS:
        if config[key]:
            config[key] = str(Path(config[key]).expanduser().resolve())
    return config


def check_paths(config, training=True):
    if not config["dataset"] or not Path(config["dataset"]).is_dir():
        raise ValueError("学習画像のあるフォルダを選んでください。")
    if not training:
        return
    if config["mode"] == "lora":
        source = Path(config["lora_table"])
        if source.suffix.lower() != ".safetensors" or not source.is_file():
            raise ValueError("既存辞書 → LoRA には学習済みの Embedding 辞書（.safetensors）が必要です。")
    if config["mode"] != "embedding":
        if not (Path(config["backend"]) / "networks/lora_generic.py").is_file():
            raise ValueError("LoRA に必要な networks/lora_generic.py がありません。sd-scripts v0.13.1 を指定してください。")
        if config["lora_optimizer"] == "AdamW8bit":
            from importlib.util import find_spec
            if find_spec("bitsandbytes") is None:
                raise ValueError("AdamW8bit には bitsandbytes が必要です。標準の AdamW も選べます。")
    data = Path(config["dataset"])
    for key in ("output", "cache"):
        p = Path(config[key])
        if not config[key] or (p.exists() and not p.is_dir()) or p.is_relative_to(data):
            raise ValueError("保存先とキャッシュは学習用フォルダの外に指定してください。")
    if Path(config["output"]) == Path(config["cache"]):
        raise ValueError("出力とキャッシュには別のフォルダを選んでください。")
    for key, label in (("dit", "MOSS-Image DiT"), ("te", "Qwen3.5"), ("vae", "VAE")):
        p = Path(config[key])
        if p.suffix.lower() != ".safetensors" or not p.is_file():
            raise ValueError(f"{label} の .safetensors が見つかりません。\n{p}")
    if any(s in Path(config["dit"]).name.lower() for s in ("int8", "int4", "w4a8", "fp8", "nf4")):
        raise ValueError("学習用の DiT には MOSS-Image BF16 版を指定してください。")
    if "w4a8" in Path(config["te"]).name.lower():
        raise ValueError("W4A8 には未対応です。Qwen3.5-9B の int8_convrot または BF16 を指定してください。")
    if not config["backend"] or not (Path(config["backend"]) / "library/moss_image_models.py").is_file():
        raise ValueError("MOSS に対応した sd-scripts v0.13.1 のフォルダを指定してください。")
    if not config["tokenizer"] or not all((Path(config["tokenizer"]) / file).is_file()
                                         for file in ("tokenizer.json", "tokenizer_config.json")):
        raise ValueError("既存の MOSS-Image の tokenizer フォルダを選んでください。自動ダウンロードは行いません。")
    if not config["preview_prompt"]:
        raise ValueError("プレビュー用プロンプトを指定してください。")
