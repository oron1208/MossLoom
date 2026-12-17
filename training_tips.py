"""Read-only guidance available before a dataset is selected."""
from __future__ import annotations

from hashlib import sha256
import tkinter as tk
from tkinter import ttk

from settings import COMFY
from ui_widgets import (ACCENT, BG, CARD, FONT, INK, LIGHT, LINE, MUTED, TEAL,
                        button, frame, label, selector)


TOPICS = (("dataset", "データセット"), ("captions", "キャプション"),
          ("lora", "LoRA"), ("result", "ooo3 の結果"))

PAGES = {
    "dataset": (
        ("title", "絵柄をそろえて、描かれているものに変化をつける"),
        ("text", "まず、再現したい線や塗りがよく分かる絵を選びます。ooo3 では 578 枚を使いました。"
                 "これは一例です。枚数を増やす前に、似た絵が多すぎないか見てみましょう。"),
        ("heading", "同じものばかり写っていませんか？"),
        ("text", "赤いマフラーの絵ばかりだと、別の服を指定してもマフラーが出ることがあります。"
                 "服、人物、背景、顔の向き、顔のアップと全身の比率を見直しましょう。"
                 "同じ絵の差分や重複は代表の数枚に絞ります。"),
        ("heading", "何を覚えさせたいかで選び方を変える"),
        ("example", "絵柄　　線や色の雰囲気をそろえ、人物や場面を変える\n"
                    "キャラ　同じ人物で、服や表情、角度を変える\n"
                    "衣装　　同じ衣装で、着る人やポーズを変える"),
        ("heading", "画像と説明文をペアにする"),
        ("text", "同じ場所に 001.png と 001.txt（UTF-8）を置きます。単独ならフォルダ名か「単独のキーワード」が登録名です。"
                 "複数なら登録名ごとにサブフォルダを作り、親の直下には画像を置きません。"),
        ("heading", "開始前に「一覧を更新」"),
        ("text", "「説明なし」の件数を確認します。空の .txt や説明のない画像には代替文が使われます。"
                 "「画像とキャプション」で何組かシャッフルし、画像と説明が合っているか確認しましょう。"),
    ),
    "captions": (
        ("title", "絵柄を学ぶときは、作者名を外して内容を残す"),
        ("text", "人物、服、ポーズ、背景など、生成時に変えたいものを書きます。"
                 "辞書から絵柄を呼びたい場合は、本文に毎回入っている作者名を外すところから試せます。"),
        ("example", "原文の例　　 @OOO, 1girl, red scarf, sea, lighthouse\n"
                    "Embedding　 1girl, red scarf, sea, lighthouse"),
        ("heading", "作者名の場所で削除方法を選ぶ"),
        ("text", "毎回先頭の 1 タグだけが作者名なら「先頭 1 タグだけ削除」。ooo3 で使った方法です。"
                 "このボタンは Keep とドロップ率も 0 に戻し、登録名の全削除をオフにします。"),
        ("text", "位置が違う、重複する、名前のない画像も混ざる場合は Del 0 で「登録名と一致するタグをすべて削除」をオンにします。"
                 "登録名が blue sky なら @Blue_Sky も消えますが、blue sky at dusk は残ります。"),
        ("warning", "半角カンマで区切った 1 項目が 1 タグです。カンマのない英文や代替文は Del 1 で全文が消えます。"
                    "文中の名前はタグ全体と一致しないので、自動削除の対象外です。"),
        ("heading", "まずは Keep 0、両方のドロップ率 0% で確認"),
        ("text", "Del と登録名の削除を済ませた後、先頭から Keep 個を保護します。"
                 "「タグごと」は残りを 1 個ずつ、「残り一括」は保護していない部分をまとめて抽選します。"
                 "「抽選パターン数」はタグごとの抽選結果を何通り用意して周回するかです。"),
        ("text", "「処理前後をプレビュー」で、作者名だけが消え、服や背景の説明が残ったか確認します。"
                 "ドロップを使うときは「周目」も変えてみましょう。元の .txt は変わりません。"),
    ),
    "lora": (
        ("title", "辞書の登録名と、本文のトリガーを使い分ける"),
        ("text", "MOSS Loom は LoRA 学習中も辞書の Embedding を固定して使います。"
                 "「トリガーワード」は、それに加えて本文の先頭に何を書くかを選ぶ設定です。"),
        ("heading", "登録名 ooo で作者名を取り除いた例"),
        ("example", "Embedding　　　  1girl, red scarf, sea\n"
                    "LoRA「登録名」　　ooo, 1girl, red scarf, sea\n"
                    "LoRA「@登録名」　 @ooo, 1girl, red scarf, sea"),
        ("text", "トリガーはドロップ後に 1 回だけ付きます。「追加しない」は自動追加を止めます。"
                 "原文にある同名タグを消したいときは、キャプションの前処理を使います。"),
        ("heading", "学習前に見比べる"),
        ("text", "「Embedding → LoRA」では、画像プレビュー右上の切り替えで同じ画像の学習文を確認できます。"
                 "ooo3 は Embedding の本文から作者名を外し、LoRA 段階だけ「登録名」で ooo, を加えました。"),
        ("heading", "生成では 1 項目ずつ変える"),
        ("text", "先に辞書だけで生成し、必要なら同じ辞書と組み合わせた LoRA を試します。"
                 "LoRA の効果を見るときは、本文のトリガー、シード、モデルをそろえて LoRA だけを切り替えます。"),
        ("warning", "トリガーを省いても、読み込んだ LoRA の影響は残り得ます。ooo3 では、本文に名前のない場合も服やランタンが変わりました。"),
    ),
    "result": (
        ("title", "ooo3 ｜ 本文に作者名を入れず、辞書だけで比較"),
        ("text", "同じ灯台の英文とシードで、旧辞書 B から新辞書 B3 に切り替えました。"
                 "立体的な陰影から、細い髪の線と淡い色合いに変わりました。どちらも LoRA はオフです。"),
        ("pictures", ""),
        ("heading", "変えたのは学習時のキャプション"),
        ("text", "旧版は全 578 枚の先頭に @OOO, があり、生成時にも本文に @OOO, を足すと狙いに近づきました。"
                 "新版は Del 1 で先頭のタグを削除。生成時は辞書の登録名欄だけに @ooo を指定しました。"
                 "ooo3 は保存名です。"),
        ("example", "MOSS-Image Base　／　578 枚　／　解像度設定 512　／　1 ベクトル\n"
                    "Embedding　20,000 更新　学習率 0.05（WSD）　辞書 約 17 KB\n"
                    "前処理　　　Del 1、Keep 0、タグごと 0%、残り一括 0%"),
        ("heading", "LoRA とトリガーでどう変わった？"),
        ("text", "新辞書で本文の先頭に @OOO, または ooo, を加えると、どちらも横顔に寄りました。"
                 "同じ ooo, 付きで LoRA をオンにすると、人物の位置はほぼ同じまま、口元や髪の長さが変わりました。"),
        ("text", "追加の LoRA は 2,000 更新、Rank 4、Alpha 4、学習率 0.00002。比較時の強度は 1.0 です。"),
        ("warning", "灯台の 1 場面、生成シード 4218 での結果です。枚数や更新回数の目安を決めるときは、"
                    "別の場面やシードでも絵柄と指示の通りやすさを見比べてください。"),
    ),
}


# Only display the two original local renders. Other installations can reuse the
# same output names for unrelated pictures, and need no images to read the guide.
_EXAMPLES = (
    ("Base_OOO_AB/B_plain_on_00001_.png", "旧辞書 B　作者名を残して学習",
     "ff7d340b840246c1b66e0378650deeff2a5db8a68bbbdc0898bd31a6c4d4d142"),
    ("OOO3_0912/B3_plain_00001_.png", "新辞書 B3　作者名を外して学習",
     "c7d6e40a9a0a996d3300f24045bb810a995ebf3057b1746472c0b336e7c77ebe"),
)


def _comparison(body):
    photos = []
    try:
        for path, caption, digest in _EXAMPLES:
            with (COMFY / "output" / "MOSS_Loom" / path).open("rb") as source:
                data = source.read(2 * 1024 * 1024)
            if sha256(data).hexdigest() != digest:
                return
            image = tk.PhotoImage(master=body, data=data, format="png").subsample(5)
            photos.append((image, caption))
    except (OSError, tk.TclError):
        return
    pair = frame(body)
    for image, caption in photos:
        item = label(pair, caption, 9, INK, True, image=image, compound="top", wraplength=image.width())
        item.configure(anchor="center")
        item.image = image
        item.pack(side="left", padx=8)
        item.bind("<MouseWheel>", lambda e: body.yview_scroll(-int(e.delta / 120) * 3, "units"))
    start = body.index("end-1c")
    body.window_create("end", window=pair)
    body.insert("end", "\n")
    body.tag_add("center", start, "end-1c")


def show_tips(parent, topic):
    window = parent.children.get("training_tips")
    if window is None:
        window = _Tips(parent)
    window.show(topic)
    window.deiconify()
    window.lift()
    window.body.focus_set()


class _Tips(tk.Toplevel):
    def __init__(self, parent):
        super().__init__(parent, name="training_tips", bg=BG)
        self.title("MOSS Loom    /    学習のアドバイス")
        self.transient(parent)
        w = min(770, self.winfo_screenwidth() - 48)
        h = min(750, self.winfo_screenheight() - 100)
        self.geometry(f"{w}x{h}")
        self.minsize(min(560, w), min(380, h))
        self.topic = tk.StringVar(self)
        selector(self, self.topic, TOPICS, self.show).pack(fill="x", padx=16, pady=12)
        footer = frame(self)
        footer.pack(side="bottom", fill="x", padx=16, pady=12)
        button(footer, "閉じる", self.close, "primary").pack(side="right")
        label(footer, "設定や素材は変更しません。Esc で閉じます。", 9, MUTED).pack(
            side="left", fill="x", expand=True)
        card = frame(self, CARD, highlightthickness=1, highlightbackground=LINE)
        card.pack(fill="both", expand=True, padx=16)
        body = self.body = tk.Text(card, bg=CARD, fg=INK, font=(FONT, 11), wrap="char",
                                   padx=18, pady=12, relief="flat", spacing2=3, spacing3=7,
                                   width=1, height=1, takefocus=True, cursor="arrow")
        scroll = ttk.Scrollbar(card, command=body.yview)
        body.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        body.pack(fill="both", expand=True)
        body.tag_configure("title", font=(FONT, 14, "bold"), foreground=ACCENT, spacing3=10)
        body.tag_configure("heading", font=(FONT, 11, "bold"), foreground=TEAL, spacing1=9)
        body.tag_configure("example", background=LIGHT, lmargin1=8, lmargin2=8, spacing1=4)
        body.tag_configure("warning", background="#FFF5E8", foreground="#844015",
                           lmargin1=8, lmargin2=8, spacing1=6)
        body.tag_configure("center", justify="center")
        self.bind("<Escape>", self.close)
        self.protocol("WM_DELETE_WINDOW", self.close)
        # The caption preview owns a local grab. Give it back when help closes.
        self.from_preview = parent.grab_current() == parent
        if self.from_preview:
            self.grab_set()

    def show(self, topic):
        self.topic.set(topic)
        self.body.configure(state="normal")
        for child in self.body.winfo_children():
            child.destroy()
        self.body.delete("1.0", "end")
        for style, text in PAGES[topic]:
            if style == "pictures":
                _comparison(self.body)
            else:
                self.body.insert("end", text + "\n", style)
        self.body.configure(state="disabled")
        self.body.yview_moveto(0)

    def close(self, _event=None):
        parent = self.master
        self.destroy()
        if self.from_preview and parent.winfo_exists():
            parent.grab_set()
            parent.focus_set()
