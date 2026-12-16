# MOSS Loom

MOSS-Image Base / SFT 用の Embedding 学習ツールです。Windows 上の日本語 GUI で、キーワードごとに 1〜16 本のベクトルを学習します。生成には同梱の ComfyUI ノードを使います。

**v0.1 実験版**　実機検証前の版です。まず小さなデータセットで、末尾の手動確認を行ってください。学習対象は追加ベクトルです。DiT、テキストエンコーダー、VAE を固定します。LoRA の学習・自動移行は含みません。

## はじめに

1. 専用の Python 環境を作る場合は下の「初回セットアップ」を行います。既存の環境を指定済みの場合はそのまま `start.bat` を開きます。
2. **01 ワークスペース** で Base または SFT を選びます。初回は 1 ベクトルが基準です。異なる本数で比較する場合は 4 を選んで別の学習を開始します。
3. 画像フォルダを選択し **一覧を更新** を押します。キーワード、枚数、説明なしの件数を確認します。画像や説明文のファイルには書き込みません。
4. **02 学習設定** で更新回数、学習率、保存間隔を指定します。回数欄には直接入力できます。試しに動作を見る場合は「確認 · 2」を選択します。
5. **03 モデルと GPU** で各ファイルと GPU 番号を確認します。「設定を確認」は画像とパスを読み取るだけです。実際の学習は「学習を開始」で確認画面を経て始まります。
6. **04 学習モニター** で進捗を確認します。「保存した辞書を確認」で **05 辞書と書き出し** に移ります。

## 初回セットアップ

Windows 10/11、Git for Windows、64 ビット版 Python 3.11（Tcl/Tk と Python Launcher を含む）、BF16 に対応する NVIDIA GPU と CUDA 12.8 対応ドライバーを想定しています。トレーナーと ComfyUI を同じ親フォルダに置くと標準のモデル配置を検索できます。

- 新規環境では `install.bat` を開きます。専用の `.venv`、[kohya-ss/sd-scripts v0.13.1](https://github.com/kohya-ss/sd-scripts/tree/v0.13.1)、PyTorch 2.11.0（cu128）、torchvision 0.26.0、Pillow と関連パッケージを用意します。既存の tokenizer が見つからない場合は [MOSS-Image-Base の tokenizer](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base/tree/main/tokenizer) を取得します。モデルの重みは別途用意してください。
- 既存環境を使う場合は `start.bat` と同じ場所に `local-env.cmd` を作り、必要な項目だけ指定します。個人のパスを含むため配布版には含めません。GPU 番号は 0 から始まります。既存の環境変数を優先するには各行の先頭に `if not defined 変数名` を追加します。

~~~bat
set "LOOM_PYTHON=D:\moss\.venv\Scripts\python.exe"
set "LOOM_SD_SCRIPTS=D:\moss\sd-scripts"
set "LOOM_COMFYUI=D:\ComfyUI"
set "LOOM_GPU=0"
~~~

`LOOM_SD_SCRIPTS` は `library` を含む信頼できるフォルダを指定してください。任意で `LOOM_TOKENIZER` に tokenizer フォルダも指定できます。保存した設定がある場合は画面の値が優先されます。

## モデルの準備

| 役割 | ComfyUI/models 内の配置 |
| --- | --- |
| [Base または SFT の DiT](https://huggingface.co/Comfy-Org/MOSS-Image/tree/main/diffusion_models) | `diffusion_models/moss_image_base_bf16.safetensors` または `diffusion_models/moss_image_sft_bf16.safetensors` |
| [Qwen3.5-9B](https://huggingface.co/Comfy-Org/MOSS-Image/tree/main/text_encoders) | `text_encoders/qwen3.5_9b_int8_convrot.safetensors` |
| [FLUX.2 VAE](https://huggingface.co/Comfy-Org/MOSS-Image/tree/main/vae) | `vae/flux2-vae.safetensors` |

Base / SFT ボタンは上記のファイル名で DiT を切り替えます。「手動」から別名の互換 BF16 ファイルを指定できます。種類の表示はファイル名による判別です。Qwen W4A8 と量子化 DiT は対象外です。Tokenizer 欄は tokenizer.json と tokenizer_config.json のあるフォルダを指定してください。

## キーワードの決め方

単独のフォルダに画像を直接入れると、フォルダ名を登録します。「単独のキーワード」で上書きできます。複数のキーワードを一緒に学習する場合は下の例の「素材」フォルダを選びます。

~~~text
素材/
  watercolor/
    001.png
    001.txt
  mina/
    001.jpg
    001.txt
  blue coat/
    coat.webp
    coat.txt
~~~

この場合は watercolor、mina、blue coat が各 1 件です。サブフォルダの中をさらに分けても、最初の階層をキーワードとして使います。親フォルダ直下の画像とサブフォルダ内の画像は混在できません。先頭の @ は省略でき、キャプションへの追記も不要です。

PNG・JPEG・WebP・BMP に対応します。同名の UTF-8 の .txt が空または欠けていれば設定の代替文を使います。既存キャプションはそのままエンコードします。学ばせたい対象以外の衣装、ポーズ、構図、背景に変化をつけ、説明文に書きます。別々の登録名で学習しても、特徴が独立して再現される保証はありません。

## ベクトル数と学習回数

**ベクトル数 K** は 1 キーワードに割り当てる長さです。全キーワードに同じ K を使います。各ベクトルは 4,096 次元の FP32 です。例として K=1 なら 16 KiB、K=4 なら 64 KiB、K=16 なら 256 KiB の重みを使います。ファイルのヘッダーや再開用の Adam 状態は含めていません。本数を増やせば必ず画質が上がるわけではありません。

1 更新で各キーワードから 1 枚ずつ選びます。3 件で 1,000 更新なら合計 3,000 枚を処理します。「同時処理枚数」は解像度の合う画像を一緒に処理する上限です。1 件の場合は常に 1 枚です。WSD は最後の 10% で学習率を下げます。

K を比較する際は、モデルと画像、キャプション、シード、学習率、更新回数を揃えます。短い指示と詳しい指示の両方で、同じシードの ON/OFF を見比べてください。Loss は画質を直接測定する値ではありません。

## 記録と再開

- 実行ごとに出力先に別のフォルダを作ります。設定は config.json、集計は dataset-summary.json、学習履歴は metrics.jsonl です。モニターの「＋ 比較」で以前の metrics.jsonl を開くと、20 更新の移動平均を比較できます。
- 「プレビューを生成」で次の更新後に画像を作ります。対象欄が空なら先頭のキーワード、* なら全件です。間隔 0 は手動のみです。設定保存は Ctrl+S、読み込みは Ctrl+O です。
- 「保存して終了」は最終更新までの途中結果を保存します。「途中から再開」で実行フォルダの state.safetensors を選びます。モデル、K、データ、学習計画が一致する未完了の MOSS Loom 学習のみ再開できます。以前のツールの再開データは引き継げません。
- 生成に使うのは `loom-s001000.safetensors` などの更新番号付き辞書です。名前検索、別名での書き出し、同じ K の辞書同士の結合ができます。重複時の置換を指定しても元ファイルは保持します。学習したモデルが同じ辞書同士の組み合わせを推奨します。

## ComfyUI で生成する

1. 「05 辞書と書き出し」→「専用ノードを追加」で ComfyUI 本体を指定し、新規配置を確認します。既存の同名フォルダは変更しません。手動では `comfyui/moss_loom` をフォルダごと `ComfyUI/custom_nodes/` にコピーします。
2. 辞書を `ComfyUI/models/embeddings/` に書き出します。初回は ComfyUI を再起動し、学習に使ったモデルに合わせて [Base 用](workflows/MOSS_Loom_Base.json) または [SFT 用](workflows/MOSS_Loom_SFT.json) を開きます。
3. **MOSS Loom · Apply Prefix** の table で辞書を選び、keywords に登録名を入力します。複数の名前は半角カンマか改行で区切ります。空欄や enabled オフでは挿入しません。通常のプロンプト中の単語を自動置換する方式ではありません。

詳しくは [ノードの導入ガイド](comfyui/moss_loom/README.md) を参照してください。K=1 は従来の [N,4096]、K>1 は [N,K,4096] で保存します。内蔵の vocab_json を読み、選んだ順に各 K 本を Qwen の出力の先頭に挿入します。

## 手動での確認

1. `Check_CPU.cmd` で疑似データを使った K=1、K=4 の保存・再開、辞書結合、ノードの挿入結果を確認します。終端は PASS です。実際のモデルと GUI は起動しません。
2. `start.bat` で Base と SFT を切り替え、DiT のファイル名を確認します。K を 1、4、任意の中間値に変え、表示のパラメータ数が変わることを確認します。
3. 画像数枚で「確認 · 2」を選んで学習します。辞書を開いて K と登録名を確認し、同梱のワークフローで OFF と ON を比較します。K=4 を 2 件指定した場合、resolved の追加数は 8 tokens です。

## ライセンスと謝辞

ツールと同梱ノードのソースは [Apache License 2.0](LICENSE) です。[MOSS-Image Base](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base/blob/main/LICENSE) と [MOSS-Image SFT](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT/blob/main/LICENSE) はそれぞれ配布元の条件を参照してください。モデル・学習画像・既存の辞書は同梱しません。辞書を結合する場合は元の各辞書の利用条件も確認してください。

MOSS-Image を公開した OpenMOSS チーム、読み込みやプレビューの基盤を開発した kohya さんと sd-scripts の貢献者の皆さん、埋め込み手法を公開した Lode さんに感謝します。改変元の記録は [NOTICE](NOTICE) にあります。
