"""CPU-only caption and cache checks called by manual_check.py."""
from __future__ import annotations

from hashlib import sha256
from unittest import TestCase

import torch

from captions import caption_for, split_tags, trigger_for
from dataset import load_batch, prepare, preview_positive
from settings import parse
from trainer import Sampling, signature


class CPUEncoder:
    """Mark the first token so a cache hit identifies the exact text, even across instances."""

    def load_te(self):
        pass

    def unload_te(self):
        pass

    def load_vae(self):
        pass

    def unload_vae(self):
        pass

    def encode_image(self, pixels):
        if pixels.shape != (3, 512, 512):
            raise RuntimeError("画像の前処理")
        return torch.zeros(128, 32, 32)

    def encode_text(self, caption):
        # Vary the length for the existing padding check. Each digest byte fits exactly in BF16.
        data = torch.zeros(3 if caption == "blue" else 4, 4096, dtype=torch.bfloat16)
        data[0, -32:] = torch.tensor(list(sha256(caption.encode()).digest()))
        return data


def check_captions(config, records):
    check = TestCase()
    check.assertEqual(config["lora_trigger"], "keyword")
    check.assertIs(config["remove_keyword_tags"], False)
    for field, bad in (("del_tokens", -1), ("keep_tokens", -1), ("tag_variants", 0),
                       ("tag_variants", 9), ("tag_dropout", 101), ("caption_dropout", -0.1),
                       ("lora_trigger", "unknown"), ("remove_keyword_tags", "false")):
        with check.assertRaises(ValueError, msg=field):
            parse({"mode": "chain", field: bad})

    c = dict(config, del_tokens=1, keep_tokens=1)
    original = "remove, fixed, BLUE_SKY, @blue_sky, leaf"
    row = dict(records[0], caption=original)
    keyword = "Blue_Sky"
    check.assertEqual(split_tags(" a, , b, "), ["a", "b"])
    plain = "fixed, BLUE_SKY, @blue_sky, leaf"
    check.assertEqual(caption_for(c, row), plain)
    for mode, trigger in (("keyword", keyword), ("artist", "@" + keyword), ("off", "")):
        options = dict(c, lora_trigger=mode)
        check.assertEqual(trigger_for(options, keyword), trigger)
        expected = f"{trigger}, fixed, leaf" if trigger else plain
        check.assertEqual(caption_for(options, row, keyword=keyword), expected)
    for field in ("tag_dropout", "caption_dropout"):
        drop = dict(c, **{field: 100.0})
        check.assertEqual(caption_for(drop, row), "fixed")
        check.assertEqual(caption_for(drop, row, keyword=keyword), "Blue_Sky, fixed")
        check.assertEqual(caption_for(dict(drop, keep_tokens=0), row, keyword=keyword), keyword)
    check.assertEqual(row["caption"], original)

    # Del consumes the first match. Removing the next match must free the Keep slot.
    mixed = dict(row, caption="@BLUE_SKY, Blue Sky, fixed, @blue_sky, blue_sky_study, leaf")
    filtered = dict(config, remove_keyword_tags=True)
    legacy = {k: v for k, v in config.items() if k != "remove_keyword_tags"}
    names = [mixed["name"]]
    check.assertEqual(signature(config, "data", names), signature(legacy, "data", names))
    check.assertNotEqual(signature(config, "data", names), signature(filtered, "data", names))
    check.assertEqual(caption_for(config, mixed), mixed["caption"])
    check.assertEqual(caption_for(filtered, mixed), "fixed, blue_sky_study, leaf")
    check.assertEqual(caption_for(filtered, dict(mixed, name="ミナ")), mixed["caption"])
    only_name = dict(row, caption="blue sky, @BLUE_SKY")
    check.assertEqual(caption_for(filtered, only_name), "")
    check.assertEqual(caption_for(filtered, only_name, keyword=keyword), keyword)
    check.assertEqual(caption_for(dict(filtered, lora_trigger="off"), only_name, keyword=keyword), "")
    for field in ("tag_dropout", "caption_dropout"):
        drop = dict(c, remove_keyword_tags=True, **{field: 100.0})
        check.assertEqual(caption_for(drop, mixed), "fixed")
        check.assertEqual(caption_for(dict(drop, lora_trigger="artist"), mixed, keyword=keyword),
                          "@Blue_Sky, fixed")

    encoder = CPUEncoder()
    cleaned, _ = prepare(filtered, [mixed], encoder, lambda *_: None, lambda: None)
    _, text, _ = load_batch(cleaned)
    check.assertTrue(torch.equal(text[0], encoder.encode_text("fixed, blue_sky_study, leaf")))

    # Use a fixed path so that the deterministic dropout checks ignore the random temp folder.
    tags = "remove, fixed, " + ", ".join(f"tag{i}" for i in range(24))
    sample = dict(row, caption=tags, path="example.png")
    varying = dict(c, tag_dropout=50.0, tag_variants=3)
    variants = [caption_for(varying, sample, i) for i in range(3)]
    check.assertGreater(len(set(variants)), 1)
    check.assertEqual(variants, [caption_for(varying, sample, i) for i in range(3, 6)])
    whole = dict(c, caption_dropout=50.0, tag_variants=1)
    check.assertEqual({caption_for(whole, sample, i) for i in range(32)},
                      {"fixed", tags.removeprefix("remove, ")})

    # Existing tables may spell a keyword differently from the image folder.
    training = dict(varying, mode="lora", lora_trigger="artist", caption_dropout=35.0,
                    lora_steps=12, preview_prompt="sunrise")
    name = row["name"]
    sources = [dict(r, name=name, caption=tags) for r in records]
    data, prompts = prepare(training, sources, encoder, lambda *_: None, lambda: None,
                            keywords={name: keyword})
    sampler = Sampling(data, [name], training["seed"])
    for step in (0, 1, 2, 3, 4, 7, 11, 2):
        [(_, item)] = next(sampler.at(step, 1, lora=True))
        check.assertEqual(item["caption"], tags)
        _, text, _ = load_batch([item])
        expected = caption_for(training, item, step // len(sources), keyword=keyword)
        check.assertTrue(torch.equal(text[0], encoder.encode_text(expected)), f"学習キャプション {step}")
    check.assertTrue(torch.equal(preview_positive(prompts, 0, lora=True),
                                 encoder.encode_text("@Blue_Sky, sunrise")))
    print("OK  キャプションの削除・保護・ドロップ、再開時の選択、LoRA の登録名とプレビュー")
