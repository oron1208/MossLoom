# MOSS Loom の生成ワークフロー

**LoRA の学習中に固定していた Embedding 辞書を、生成時にも使います。** 辞書と LoRA の更新回数は別々に数えます。LoRA 学習時の DiT に合わせて JSON を開いてください。

| 学習した内容 | Base | SFT |
| --- | --- | --- |
| Embedding ＋ LoRA | [Base ＋ LoRA](MOSS_Loom_Base_LoRA.json) | [SFT ＋ LoRA](MOSS_Loom_SFT_LoRA.json) |
| Embedding のみ | [Base](MOSS_Loom_Base.json) | [SFT](MOSS_Loom_SFT.json) |

## LoRA と辞書を準備する

[専用ノードとモデルの導入手順](../comfyui/moss_loom/README.md) に従い、同梱の `moss_loom` ノードと MOSS-Image 対応の ComfyUI を用意します。LoRA は標準ノード `LoraLoaderModelOnly` で DiT に適用し、辞書は `MossLoomApply` でポジティブのテキスト条件に加えます。

まず学習フォルダーの `lora/pairing.json` を開きます。`dit` が LoRA 学習時のモデル、`embedding.table` が辞書のファイル名、`embedding.keywords` が使った登録名の一覧です。ワークフローでは手動で選択します。

- **Embedding → LoRA** では `lora/` の親フォルダーにある最終更新の辞書を使います。既定では辞書が 1,000 更新、LoRA が 2,000 更新です。途中の LoRA を試すときも辞書は同じです。
- **既存辞書 → LoRA** では学習時に指定したフォルダーの辞書を使います。同名の候補がある場合は辞書ファイルの SHA-256 を `embedding.sha256` と照合してください。LoRA 本体のメタデータにも `embedding_file` と `embedding_sha256` を記録しています。

たとえば学習名が `tram` で「Embedding → LoRA」を既定の回数まで学習した場合は次の 2 ファイルをコピーします。

| 出力ファイル | 例 | 配置先 |
| --- | --- | --- |
| `lora/<name>-lora-sXXXXXX.safetensors` | `lora/tram-lora-s002000.safetensors` | `ComfyUI/models/loras/` |
| `<name>-sXXXXXX.safetensors` | `tram-s001000.safetensors` | `ComfyUI/models/embeddings/` |

`state.safetensors` は Embedding、`lora/lora_state.safetensors` は LoRA の学習再開専用です。元の学習フォルダーに残してください。初回は ComfyUI を再起動し、以降はファイルを追加したら一覧を更新します。

## ペアで生成する

1. **01 LoRA** の `lora_name` で手元の LoRA を選び、`strength_model` を `1.0` にします。`YOUR_LORA.safetensors` は仮の名前です。
2. **02 プロンプト** に描きたい内容を入力します。トリガーを使った場合は `lora/pairing.json` の `triggers` から、使う登録名と同じ位置の文字列を先頭に入れます。例えば `@sample, a girl wearing a red scarf` とします。大文字・小文字や @ の有無も記録どおりにします。`triggers` が空か項目自体がない場合は、学習時のキャプションに合わせてください。辞書ノードのキーワードは通常プロンプトには自動挿入されません。
3. **03 MOSS Loom** の `table` を `(none)` から `embedding.table` に記録された辞書に変えます。`keywords` の `YOUR_KEYWORD` を `embedding.keywords` から選んだ登録名に置き換え、`enabled` をオンにします。複数の登録名は `@tram, @wash` のように半角カンマか改行で区切ります。
4. 実行後、`resolved` で登録名と追加したベクトル数を確認します。`OFF` の場合は `enabled` と `keywords` を確認してください。画像は `ComfyUI/output/MOSS_Loom/` に `Base_LoRA` または `SFT_LoRA` で始まる名前で保存されます。

## 効果を切り分ける

**04 KSampler** のシード（初期値 `4218`）、プロンプト、画像サイズ、ファイル選択を固定します。通常のペアで生成した画像を基準に、一度に片方だけ変更して見比べます。

| 目的 | 01 の `strength_model` | 03 の `enabled` |
| --- | --- | --- |
| 通常の生成 | 1.0 | オン |
| LoRA を外した差を見る | 0.0 | オン |
| 辞書を外した差を見る | 1.0 | オフ |
| 元のモデルを確認する | 0.0 | オフ |

片方を外すのは比較用です。強度を 0 にしたときも有効な LoRA ファイルを選んでおきます。Base では LoRA 適用後にネガティブ側の第 22 層をスキップし、SFT ではこの処理を使いません。
