# MOSS Loom を ComfyUI で使う

学習した辞書を選び、画像に反映したいキーワードを指定します。モデルと辞書の重みは別途用意してください。

## 導入

1. この `moss_loom` フォルダーを丸ごと `ComfyUI/custom_nodes/` にコピーします。`ComfyUI/custom_nodes/moss_loom/__init__.py` と `prefix.py` が並ぶ配置です。
2. 学習で書き出した辞書の `.safetensors` を `ComfyUI/models/embeddings/` に置きます。比較用の画像だけ生成する場合は省略できます。
3. 下表のモデルを用意して ComfyUI を再起動します。学習に使ったモデルに合わせて、プロジェクトの `workflows/` から [Base 用](../../workflows/MOSS_Loom_Base.json) または [SFT 用](../../workflows/MOSS_Loom_SFT.json) の JSON を開きます。

| ComfyUI/models/ 内の場所 | ワークフローの初期値 |
| --- | --- |
| `diffusion_models/` | `moss_image_base_bf16.safetensors` または `moss_image_sft_bf16.safetensors` |
| `text_encoders/` | `qwen3.5_9b_int8_convrot.safetensors` |
| `vae/` | `flux2-vae.safetensors` |

ファイル名やサブフォルダーが違う場合は、各ローダーで選び直します。CLIP の種類は `moss_image` です。

## キーワードの効果を比較する

1. **01** に描きたい内容を入力し、**02** の `keywords` は空欄で実行します。プレビューに `OFF` と表示されます。
2. **02** の `table` で辞書を選び、`keywords` に学習時の登録名を入力します。複数なら `@tram, @wash` のように半角カンマか改行で区切ります。`@` は省略できます。例の名前は手元の辞書に合わせて変更してください。
3. シードを固定したまま再実行します。`resolved` に登録名、1語あたりのベクトル数 K、追加した総数、辞書に記録されたモデル種別が表示されます。K=4 の辞書で2語なら、入力順に4個ずつ計8個を加えます。`enabled` をオフにすると指定を残して比較できます。

画像は `ComfyUI/output/MOSS_Loom/` に保存されます。初期設定は 1024 × 1024、25 ステップ、CFG 2.5、`er_sde`、`simple` です。Base 用ではネガティブ側で第22層をスキップします。

## 既存のワークフローに追加する

**CLIP Text Encode** のポジティブ出力と **KSampler** の `positive` の間に **MOSS Loom · Apply Prefix**（`MossLoomApply`）を接続します。`resolved` は **Preview as Text** につなぐと読めます。ノードはモデル種別を自動で切り替えません。

辞書は `vocab_json` 内蔵の `weight` 形式に対応します。K=1 の従来形式も読み込めます。未登録名や辞書の不一致があると処理が止まります。名前を確認し、同名の `.json` や `_artists.json` がある場合は、別の空のサブフォルダーに辞書本体だけを置いて一覧を更新してください。
