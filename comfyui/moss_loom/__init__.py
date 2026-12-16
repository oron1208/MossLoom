# SPDX-License-Identifier: Apache-2.0
"""ComfyUI node for MOSS Loom prefix tables."""
from pathlib import Path

from .prefix import apply_prefix, sidecars


NO_TABLE = "(none)"


def _tables():
    import folder_paths

    return [name for name in folder_paths.get_filename_list("embeddings")
            if name.lower().endswith(".safetensors")]


def _table_path(table):
    import folder_paths

    if table == NO_TABLE:
        raise ValueError("キーワードを使うには table で学習済みテーブルを選択してください。")
    if table not in _tables():
        raise ValueError(f"models/embeddings に {table!r} がありません。一覧を更新してください。")
    return Path(folder_paths.get_full_path_or_raise("embeddings", table))


def _active(enabled, keywords):
    return enabled and bool(keywords and keywords.replace(",", "").strip())


class MossLoomApply:
    CATEGORY = "model/conditioning/moss_image"
    FUNCTION = "apply"
    RETURN_TYPES = ("CONDITIONING", "STRING")
    RETURN_NAMES = ("conditioning", "resolved")
    DESCRIPTION = "MOSS-Image のテキスト条件の先頭に、キーワードごとの学習済みベクトルを入力順に追加します。"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "conditioning": ("CONDITIONING",),
            "table": ([NO_TABLE, *_tables()], {"tooltip": "models/embeddings の MOSS Loom テーブル"}),
            "keywords": ("STRING", {"multiline": True, "default": "", "dynamicPrompts": False,
                                    "tooltip": "登録名を半角カンマか改行で区切ります。@ は省略できます。空欄なら適用しません。"}),
            "enabled": ("BOOLEAN", {"default": True}),
        }}

    @classmethod
    def VALIDATE_INPUTS(cls, table, keywords, enabled):
        # Permit a baseline run even if a previously selected file was moved.
        if _active(enabled, keywords) and table is not None:
            try:
                _table_path(table)
            except (OSError, ValueError) as error:
                return str(error)
        return True

    @classmethod
    def IS_CHANGED(cls, table, keywords, enabled, **kwargs):
        if table is None or keywords is None or enabled is None:
            return float("nan")  # Runtime-linked widgets have no constant filename here.
        if not _active(enabled, keywords):
            return "OFF"
        path = _table_path(table)
        stamps = []
        for file in (path, *sidecars(path)):
            try:
                stat = file.stat()
                stamps.append((stat.st_mtime_ns, stat.st_size))
            except FileNotFoundError:
                stamps.append(None)
        return str((path, stamps))

    def apply(self, conditioning, table, keywords, enabled):
        if not _active(enabled, keywords):
            return conditioning, "OFF"
        return apply_prefix(conditioning, _table_path(table), keywords)


NODE_CLASS_MAPPINGS = {"MossLoomApply": MossLoomApply}
NODE_DISPLAY_NAME_MAPPINGS = {"MossLoomApply": "MOSS Loom · Apply Prefix"}
