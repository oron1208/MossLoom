"""Adapter for the MOSS-Image backend in kohya-ss/sd-scripts v0.13.1."""

from __future__ import annotations

import gc
import sys
from pathlib import Path
from typing import Callable

import torch
from PIL import Image


class KohyaBackend:
    """A single-GPU worker. Load the encoders separately, then train on cached data."""

    def __init__(self, config: dict, log: Callable[[str], None]):
        self.config = config
        self.log = log
        root = Path(config["backend"]).expanduser().resolve()
        if not (root / "library" / "moss_image_utils.py").is_file():
            raise FileNotFoundError(f"MOSS-Image 対応の sd-scripts が見つかりません: {root}")
        if config.get("attention", "torch") not in ("torch", "sdpa"):
            raise ValueError("attention は torch (SDPA) を指定してください。")
        index = int(config.get("gpu", 0))
        if not 0 <= index < torch.cuda.device_count():
            raise RuntimeError(f"CUDA GPU {index} が見つかりません。GPU 番号と PyTorch の環境を確認してください。")
        self.device = torch.device("cuda", index)
        # Kohya's offloader, Triton kernels and some memory helpers use the current device.
        torch.cuda.set_device(self.device)
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError(f"GPU {index} は BF16 に対応していません。")

        # sd-scripts uses absolute imports, including lazy imports during checkpoint loading.
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        import library

        if Path(library.__file__).resolve().parent != root / "library":
            raise RuntimeError("別の sd-scripts が読み込まれています。新しいプロセスで起動してください。")
        from library import flux2_vae, moss_image_train_utils, moss_image_utils

        self.flux = flux2_vae
        self.sampler = moss_image_train_utils
        self.moss = moss_image_utils
        self.te = self.tokenizer = self.vae = self.dit = None
        self._stream_te = False

    def _load_tokenizer(self):
        from transformers import AutoTokenizer

        path = Path(self.config["tokenizer"]).expanduser()
        if not (path / "tokenizer_config.json").is_file():
            raise FileNotFoundError(f"tokenizer_config.json のあるフォルダを指定してください。\n{path}")
        self.log(f"Tokenizer: {path}")
        return AutoTokenizer.from_pretrained(str(path), local_files_only=True, trust_remote_code=False)

    def load_te(self) -> None:
        if self.te is not None:
            return
        self.tokenizer = self._load_tokenizer()
        self.log("Qwen3.5-9B を読み込んでいます。")
        te = self.moss.load_text_encoder(str(self.config["te"]), dtype=torch.bfloat16, device="cpu")
        te.requires_grad_(False).eval()
        size = sum(t.nbytes for t in te.parameters()) + sum(t.nbytes for t in te.buffers())
        free, _ = torch.cuda.mem_get_info(self.device)
        # Leave space for Qwen activations. Kohya streams frozen Linear weights from
        # CPU through a two-slot buffer when the whole encoder would crowd the GPU.
        self._stream_te = size + 2 * 1024**3 > free
        if self._stream_te:
            self.log("Qwen の重みを CPU からブロック単位で転送します。")
            self.moss.enable_text_encoder_block_swap(te, len(te.layers), self.device)
        else:
            te.to(self.device)
        self.te = te

    @torch.no_grad()
    def encode_text(self, caption: str) -> torch.Tensor:
        """Return Qwen's unpadded final hidden states, CPU BF16 [L, 4096]."""
        tokens = self.moss.tokenize_prompts(self.tokenizer, [caption])
        with torch.autocast("cuda", enabled=False):
            states = self.moss.encode_tokens(self.te, tokens, self.device)[0]
        return states.to(device="cpu", dtype=torch.bfloat16)

    def unload_te(self) -> None:
        if self.te is not None and self._stream_te:
            self.moss.disable_text_encoder_block_swap(self.te)
        self._stream_te = False
        self.te = self.tokenizer = None
        gc.collect()
        torch.cuda.empty_cache()

    def _read_vae(self, device: torch.device | str):
        model = self.flux.load_flux2_vae(str(self.config["vae"]), dtype=torch.float32, device=device)
        return model.requires_grad_(False).eval()

    def load_vae(self) -> None:
        if self.vae is None:
            self.log("FLUX.2 VAE を読み込んでいます。")
            self.vae = self._read_vae(self.device)

    @torch.no_grad()
    def encode_image(self, pixels: torch.Tensor) -> torch.Tensor:
        """RGB [-1, 1] -> patchified, BN-normalized CPU FP32 [128, H/16, W/16]."""
        if pixels.ndim != 3 or pixels.shape[0] != 3 or any(d % 16 for d in pixels.shape[-2:]):
            raise ValueError("VAE の入力は縦横が 16 の倍数の RGB 画像 [3,H,W] にしてください。")
        with torch.autocast("cuda", enabled=False):
            batch = pixels.unsqueeze(0).to(self.device, dtype=torch.float32)
            return self.vae.encode_for_dit(batch)[0].cpu()

    def unload_vae(self) -> None:
        self.vae = None
        gc.collect()
        torch.cuda.empty_cache()

    def load_dit(self) -> None:
        if self.dit is not None:
            return
        self.log(f"DiT を読み込んでいます: {self.config['dit']}")
        model = self.moss.load_moss_image_model(
            device=self.device,
            dit_path=str(self.config["dit"]),
            attn_mode="torch",
            split_attn=False,
            loading_device=self.device,
            dit_weight_dtype=torch.bfloat16,
        )
        # Kohya only checkpoints blocks in training mode. The model parameters stay
        # frozen, but gradients must traverse the text refiner and all DiT blocks.
        model.requires_grad_(False).train()
        if self.config.get("gradient_checkpointing", True):
            model.enable_gradient_checkpointing()
        self.dit = model

    def predict(
        self, x_t: torch.Tensor, sigma: torch.Tensor, context: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        """Predict velocity for sigma in [0, 1], preserving the gradient to context."""
        timesteps = sigma.to(self.device, dtype=torch.float32) * self.sampler.NUM_TRAIN_TIMESTEPS
        with torch.autocast("cuda", dtype=torch.bfloat16):
            prediction = self.dit(
                x_t.to(self.device, dtype=torch.bfloat16),
                timesteps,
                context.to(self.device, dtype=torch.bfloat16),
                mask.to(self.device, dtype=torch.int32),
            )
        return prediction.float()

    @torch.no_grad()
    def render(
        self,
        latent_shape: tuple[int, int, int],
        positive: torch.Tensor,
        negative: torch.Tensor,
        seed: int,
        steps: int,
        cfg: float,
        shift: float,
    ) -> Image.Image:
        """Preview a single pair of unpadded prompts with the native MOSS Euler sampler."""
        channels, h, w = latent_shape
        if channels != self.dit.latent_channels or min(h, w, steps, shift) <= 0:
            raise ValueError("プレビューの潜在変数サイズ、ステップ数、shift を確認してください。")
        training = self.dit.training
        self.dit.eval()
        try:
            # The LoRA projections stay FP32, as in the training forward pass.
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=getattr(self.dit, "_loom_lora_attached", False)):
                latents = self.sampler.generate_latents(
                    dit=self.dit,
                    prompt_embeds=positive,
                    prompt_mask=torch.ones(positive.shape[:2], dtype=torch.int32, device=self.device),
                    negative_embeds=negative,
                    negative_mask=torch.ones(negative.shape[:2], dtype=torch.int32, device=self.device),
                    height=h * 16,
                    width=w * 16,
                    steps=steps,
                    guidance_scale=cfg,
                    flow_shift=shift,
                    uncond_skip_layers=(() if self.config["model_variant"] == "sft"
                                        else self.sampler.DEFAULT_UNCOND_SKIP_LAYERS),
                    seed=seed,
                    device=self.device,
                    show_progress=False,
                ).cpu()
        finally:
            self.dit.train(training)

        # Avoid a second GPU model and keep VAE initialization out of the training RNG.
        with torch.random.fork_rng(devices=[]), torch.autocast("cpu", enabled=False):
            vae = self._read_vae("cpu")
            try:
                pixels = vae.decode_from_dit(latents.float())[0]
            finally:
                del vae
        rgb = ((pixels.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)
        return Image.fromarray(rgb.permute(1, 2, 0).contiguous().numpy())
