"""Deterministic training captions shared by the GUI and the worker."""
from __future__ import annotations

from dataclasses import dataclass
import random

from tables import name_key


def split_tags(text: str) -> list[str]:
    return [tag.strip() for tag in text.split(",") if tag.strip()]


def _without_keyword(tags: list[str], keyword: str) -> list[str]:
    key = name_key(keyword)
    return [tag for tag in tags if name_key(tag) != key]


def cleaned_caption(config: dict, row: dict) -> tuple[str, int]:
    """Apply Del, then remove exact aliases of this image's keyword before Keep."""
    text = row["caption"]
    delete = config.get("del_tokens", 0)
    remove = config.get("remove_keyword_tags", False)
    if not delete and not remove:
        return text, 0
    tags = split_tags(text)[delete:]
    kept = _without_keyword(tags, row["name"]) if remove else tags
    removed = len(tags) - len(kept)
    # Preserve original whitespace (and the text-cache key) when nothing changed.
    return (", ".join(kept) if delete or removed else text), removed


def trigger_for(config: dict, keyword: str | None) -> str:
    mode = config.get("lora_trigger", "off")
    if keyword is None or mode == "off":
        return ""
    if mode == "artist":
        return "@" + keyword.lstrip(" @\t\r\n")
    return keyword


def with_trigger(config: dict, text: str, keyword: str | None) -> str:
    """Use the dictionary spelling once, without editing substrings in other tags."""
    trigger = trigger_for(config, keyword)
    if not trigger:
        return text
    tags = split_tags(text)
    rest = _without_keyword(tags, trigger)
    if not rest:
        return trigger
    return trigger + ", " + (text if len(rest) == len(tags) else ", ".join(rest))


@dataclass(frozen=True)
class CaptionPlan:
    """Cycle tag draws, independently drawing whole-caption dropout on every visit."""
    variants: tuple[str, ...]
    protected: str = ""
    rate: float = 0.0
    key: str = ""

    def at(self, epoch: int) -> str:
        if self.rate and random.Random(f"caption/{epoch}/{self.key}").random() < self.rate:
            return self.protected
        return self.variants[epoch % len(self.variants)]

    def cached(self, cache_path, epochs: int) -> CaptionPlan:
        """Replace texts with cache paths. Short runs only need their actual draws."""
        if epochs <= len(self.variants):
            return CaptionPlan(tuple(cache_path(self.at(i)) for i in range(epochs)))
        return CaptionPlan(tuple(map(cache_path, self.variants)),
                           cache_path(self.protected) if self.rate else "", self.rate, self.key)


def caption_plan(config: dict, row: dict, *, keyword: str | None = None) -> CaptionPlan:
    text, _ = cleaned_caption(config, row)
    keep = config.get("keep_tokens", 0)
    tag_rate = config.get("tag_dropout", 0) / 100
    caption_rate = config.get("caption_dropout", 0) / 100
    if not (tag_rate or caption_rate):
        return CaptionPlan((with_trigger(config, text, keyword),))

    tags = split_tags(text)
    head, tail = tags[:keep], tags[keep:]
    protected = with_trigger(config, ", ".join(head), keyword)
    if not tail or tag_rate == 1 or caption_rate == 1:
        return CaptionPlan((protected,))

    key = f"{config['seed']}/{row['path']}"
    variants = []
    for index in range(config.get("tag_variants", 3) if tag_rate else 1):
        kept = tail
        if tag_rate:
            rng = random.Random(f"tags/{index}/{key}")
            kept = [tag for tag in tail if rng.random() >= tag_rate]
        variants.append(with_trigger(config, ", ".join(head + kept), keyword))
    return CaptionPlan(tuple(variants), protected, caption_rate, key)


def caption_for(config: dict, row: dict, epoch: int = 0, *, keyword: str | None = None) -> str:
    """Preview the exact text for this image's zero-based pass within its keyword."""
    return caption_plan(config, row, keyword=keyword).at(epoch)
