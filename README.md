# MOSS Loom

MOSS-Image Base / SFT と Kromoss v3 に対応した Windows 学習ツールです。キーワードごとに 1〜16 本の Embedding を学習し、その辞書を使って LoRA を追加学習できます。日本語 GUI と ComfyUI 用ノード、Base / SFT 別のワークフローを同梱しています。

**[ZIP をダウンロード](https://github.com/oron1208/MossLoom/archive/refs/heads/main.zip)　·　[ComfyUI で OOO を試す](examples/ooo/README.md)　·　[自分の絵柄を学習する](#初回セットアップ)　·　[ベクトル数の比較 PDF](examples/ooo/metrics/Maid_K5000_Report.pdf)**

| 辞書 OFF | `@ooo` ON ・ 辞書 17,008 バイト |
| :---: | :---: |
| ![辞書なしで生成した海辺の灯台](examples/ooo/images/lighthouse-OFF.png) | ![同じシードで OOO の辞書を適用した灯台](examples/ooo/images/lighthouse-K1.png) |

同じプロンプト、同じシードで Kromoss の出力を比較しました。右は **1 本のベクトルに含まれる 4,096 個の数値**を学習した例です。LoRA は使っていません。約 17 KB は辞書単体のサイズです。生成には別途 [モデルの準備](#モデルの準備) が必要です。

**v0.3.2 実験版**　「01 ワークスペース」と「03 モデルと GPU」で Base・SFT・Kromoss・手動設定を選べます。どちらの画面で選んでも同じ DiT を指定します。

## 学習モード

**01 ワークスペース** と **02 学習設定** の上部で選べます。初めて辞書と LoRA を作るときは中央の **Embedding → LoRA** を選びます。

| モード | 学習内容 | 出力 |
| --- | --- | --- |
| Embedding | キーワードごとに追加ベクトルを学習 | 辞書 |
| Embedding → LoRA | 最終辞書の保存後、自動で読み直して固定し、同じ素材で LoRA を学習 | 辞書 ＋ LoRA |
| 既存辞書 → LoRA | 選択した辞書を固定して第 2 段階から開始 | LoRA と組み合わせ情報 |

**LoRA 学習には必ず固定した Embedding が入ります。** 新規の LoRA 学習では、画像の登録名を通常のキャプションの先頭にも追加します。Qwen で処理した後に、各画像のキーワードに対応する K 本のベクトルを先頭に挿入します。追加位置のマスクは 1 です。

~~~text
画像フォルダ名 → 辞書の該当行（固定、強度 1.0） ┐
                                                   ├→ [ K 本 | テキスト ] → DiT ＋ LoRA
登録名 ＋ 処理後の文 → Qwen の出力（キャッシュ） ┘                         ↑ 更新対象
~~~

両段階を通して DiT 本体、Qwen、VAE は固定します。第 2 段階で更新するのは DiT に加えた LoRA のみです。辞書がない場合、登録名が一致しない場合、指定行に非有限値やゼロベクトルがある場合は LoRA 学習を開始しません。

## はじめに

1. 専用の Python 環境を作る場合は下の「初回セットアップ」を行います。既存の環境を指定済みの場合はそのまま `start.bat` を開きます。
2. **01 ワークスペース** で Base、SFT、Kromoss のいずれかを選びます。別名のモデルは「手動設定」で DiT を指定します。初回は 1 ベクトルが基準です。
3. 画像フォルダを選択し **一覧を更新** を押します。キーワード、枚数、説明なしの件数を確認します。画像や説明文のファイルには書き込みません。
4. **02 学習設定** で更新回数、学習率、保存間隔を指定します。回数欄には直接入力できます。「各段階を 2 更新に設定」を押すと選択中の各段階が 2 更新、保存間隔が 1 になります。
5. **03 モデルと GPU** で各ファイルと GPU 番号を確認します。「設定を確認」では画像・パスと、既存辞書を指定した場合はその内容を読み取ります。モデルの読み込みは行いません。実際の学習は「学習を開始」で確認画面を経て始まります。
6. **04 学習モニター** で進捗を確認します。「保存した重みを確認」で **05 辞書と書き出し** に移ります。

## 初回セットアップ

[ZIP](https://github.com/oron1208/MossLoom/archive/refs/heads/main.zip) を展開し、`install.bat` があるフォルダを開きます。学習には kohya さんの **sd-scripts** を使います。kohya_ss の WebUI を起動する必要はありません。作例の生成だけなら [ComfyUI 用の手順](examples/ooo/README.md) へ進んでください。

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
| [Kromoss v3 の DiT](https://huggingface.co/lodestones/Kromoss/tree/main/diffusion_models) | `diffusion_models/kromoss_bf16_OPD-priming.safetensors` |
| [Qwen3.5-9B](https://huggingface.co/Comfy-Org/MOSS-Image/tree/main/text_encoders) | `text_encoders/qwen3.5_9b_int8_convrot.safetensors` |
| [FLUX.2 VAE](https://huggingface.co/Comfy-Org/MOSS-Image/tree/main/vae) | `vae/flux2-vae.safetensors` |

Base・SFT・Kromoss は現在の DiT と同じフォルダを優先して上記のファイルを探します。選択時に Qwen、VAE、GPU は変更しません。「手動設定」では「03 モデルと GPU」の DiT 欄から互換 BF16 ファイルを選べます。種類の表示はファイル名で判別します。Qwen W4A8 と量子化 DiT は対象外です。Tokenizer 欄は tokenizer.json と tokenizer_config.json のあるフォルダを指定してください。

Kromoss v3 は旧版で手動指定した辞書や再開データとの互換性を保つため、保存時の `model_variant` は `custom` です。設定の DiT と辞書の `base_model` に実ファイル名を残します。ComfyUI では Base 用または Base ＋ LoRA 用ワークフローの DiT を、学習時の Kromoss v3 に変更してください。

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

PNG・JPEG・WebP・BMP に対応します。同名の UTF-8 の .txt が空または欠けていれば設定の代替文を使います。学ばせたい対象以外の衣装、ポーズ、構図、背景に変化をつけ、説明文に書きます。別々の登録名で学習しても、特徴が独立して再現される保証はありません。

## 「？ アドバイス」で絵柄学習の例を見る

「01 ワークスペース」の **学習素材** と **キャプションの前処理**、「02 学習設定」の **LoRA**、画像プレビューの見出しから開けます。データセット未選択でもワークスペースから読めます。設定やファイルは変更しません。

- **データセット**　線や塗りの傾向が近い画像を選び、人物や服、構図の偏りと似た差分の重複を確認します。枚数は素材の内容に合わせて決めます。
- **キャプション**　作者名が毎回先頭の 1 タグなら Del 1。位置や有無がまちまちなら Del 0 で「登録名と一致するタグをすべて削除」をオンにします。カンマのない説明文は Del 1 で全文が消えるので、プレビューで確認してください。
- **LoRA**　辞書の登録名と本文のトリガーを区別し、Embedding と LoRA の学習文を見比べられます。
- **ooo3 の結果**　MOSS-Image Base、578 枚、解像度設定 512、1 ベクトル、20,000 更新での比較です。学習文の先頭から `@OOO,` を Del 1 で外したところ、生成時は辞書の登録名欄に `@ooo` を指定するだけで、髪の細い線と淡い色が出ました。生成時の本文は同じ英文で LoRA はオフです。灯台の 1 場面、シード 4218 での観察です。

比較画像は、設定済みの ComfyUI の出力先に当時の B と B3 の両方がある場合だけ表示します。画像がなくても条件と結果は読めます。

## 画像とキャプションを確認する

**01 ワークスペース** で画像フォルダを選び、**画像とキャプション** を押します。画像と原文、Qwen に渡す学習文を 3 枚ずつ見比べられます。「次へ」「シャッフル」やキーワードの絞り込みで別の画像を表示できます。画像は元の縦横比で表示します。モデルは読み込まず、元の画像と .txt は変更しません。

「Embedding → LoRA」では右上の切り替えで両段階の文を比較できます。「既存辞書 → LoRA」では先に **02 学習設定** で辞書を選びます。ダイアログの **設定を反映** は編集内容をメイン画面に戻します。「キャンセル」でダイアログ内の変更を破棄できます。

半角カンマで区切った空でないタグを 1 個と数えます。例えば `red scarf` は 1 個です。Qwen のサブワード数とは異なります。カンマのない英文に Del 1 を使うと文全体が消えます。代替文にも同じ処理を適用し、処理結果が空の場合は空文字をそのまま使います。

| 設定 | 初期値 | 動作 |
| --- | --- | --- |
| Del 先頭削除 | 0 | 先頭の N タグを削除。内容にかかわらず削除するので、先頭が統一されているか確認してください。 |
| 登録名と一致するタグをすべて削除 | オフ | 画像ごとに、Del の後でその画像の登録名と一致するタグを先頭・途中・末尾からすべて外します。 |
| Keep 先頭保護 | 0 | 先頭削除と登録名の削除の後に残った先頭 N タグを、両方のドロップから保護します。 |
| 残り一括 (%) | 0 | 画像を使うたびに指定確率で、保護した部分より後ろをすべて外します。 |
| タグごと (%) | 0 | 一括で落ちなかった場合、保護されていない各タグを指定確率で個別に外します。 |
| 抽選パターン数 | 3 | タグごとの抽選を画像あたり最大 1〜8 通り用意し、周回順に使います。同じ結果になる場合もあります。 |

**登録名が複数回出てくる場合** は Del を 0 にして「登録名と一致するタグをすべて削除」をオンにします。例えば登録名が `blue sky` の画像では、`@Blue Sky, sea, blue_sky, blue sky at dusk` から `sea, blue sky at dusk` が残ります。先頭の @、英字の大小、空白と下線の違いを吸収し、タグ全体が一致したものだけを削除します。ほかの登録名は対象外です。プレビューの原文欄に、Del の後で登録名として削除した個数を表示します。LoRA のトリガーが有効なら、ドロップ処理の後に指定の表記を文頭に 1 回だけ追加します。

**先頭 1 タグだけ削除** を選ぶと、Del が 1、Keep とドロップ率が 0 になり、登録名の全削除はオフになります。たとえば登録名が `sample` の場合、学習文は次のようになります。

| 入力・段階 | 文 |
| --- | --- |
| .txt の原文 | `@Sample, 1girl, red scarf, sea` |
| Embedding | `1girl, red scarf, sea` |
| LoRA で「登録名」 | `sample, 1girl, red scarf, sea` |
| LoRA で「@登録名」 | `@sample, 1girl, red scarf, sea` |

「周目」は、そのキーワード内で各画像を何回目に使うかを表します。シード、画像パス、周目から学習と同じ方法で抽選します。各学習段階は 1 周目から始まります。「シャッフル」は表示順だけを変えます。

学習前に、必要な通常文を両段階分まとめて Qwen に通します。処理後の文が同じ場合はキャッシュを共有し、画像の VAE キャッシュも再利用します。タグごとの抽選パターンを増やしたり、LoRA にトリガーを追加したりすると、初回のテキスト処理時間とキャッシュ容量が増えることがあります。

## ベクトル数と学習回数

**ベクトル数 K** は 1 キーワードに割り当てる長さです。全キーワードに同じ K を使います。各ベクトルは 4,096 次元の FP32 です。例として K=1 なら 16 KiB、K=4 なら 64 KiB、K=16 なら 256 KiB の重みを使います。ファイルのヘッダーや再開用の Adam 状態は含めていません。本数を増やせば必ず画質が上がるわけではありません。

1 更新で各キーワードから 1 枚ずつ選びます。3 件で 1,000 更新なら合計 3,000 枚を処理します。「同時処理枚数」は解像度の合う画像を一緒に処理する上限です。1 件の場合は常に 1 枚です。WSD は最後の 10% で学習率を下げます。

K を比較する際は、モデルと画像、キャプション、シード、学習率、更新回数を揃えます。短い指示と詳しい指示の両方で、同じシードの ON/OFF を見比べてください。Loss は画質を直接測定する値ではありません。

## LoRA の設定と使い分け

**02 学習設定** で LoRA を含むモードを選ぶと、LoRA 設定欄が現れます。既存辞書の場合はここで生成用の辞書ファイルを選びます。**05 辞書と書き出し** で辞書を開き「この辞書を固定して LoRA 学習へ」を押しても選択できます。K は辞書から自動で取得します。

**トリガーワード** は「登録名」（初期値）、「@登録名」、「追加しない」から選べます。キャラクターや衣装には登録名そのもの、絵師タグとして使う場合は @ 付きを選べます。既存辞書の場合は、フォルダ名と照合した辞書側の表記を使います。前処理の後で同名のタグを整理し、文頭に 1 回だけ追加します。トリガーはドロップ率が 100% でも残ります。「追加しない」は文への自動追加を止めます。どの選択でも固定 Embedding を使います。

学習モニターで画像を生成するときは、生成用プロンプトに Del・Keep・ドロップを適用しません。LoRA の段階では対象の登録名をトリガー設定に従って追加します。学習設定が旧版で保存された実行を「途中から再開」する場合は、自動追加を無効にして従来の条件を保ちます。

| 項目 | LoRA の初期値 | 調整の目安 |
| --- | --- | --- |
| 更新回数 / 学習率 | 2,000 / 0.00002 | 各段階で別々に指定します。まず途中保存版を比較します。 |
| Rank / Alpha | 4 / 4 | 差分の倍率は Alpha ÷ Rank です。Rank の範囲は 1〜128 です。 |
| 対象層 | Attention | メインブロックの Q・K・V・O に適用します。＋ FFN で up/gate と down も含めます。 |
| Optimizer | AdamW | AdamW8bit は CUDA 対応の bitsandbytes が必要です。 |
| 学習率の変化 / 保存間隔 | constant / 250 | wsd で最後の 10% を減衰。間隔 0 は最終版のみ自動保存します。 |
| Weight decay / 勾配の上限 | 0.01 / 1.0 | 勾配の上限 0 はクリッピングを無効化します。 |

初期値は比較を始めるための設定です。Embedding 学習の学習率は LoRA には引き継ぎません。LoRA 学習の VRAM と速度は Embedding 学習とは異なります。解像度・同時処理枚数・シード・プレビュー設定は共通です。

複数キーワードなら各画像にそのフォルダのベクトルだけを追加し、全キーワードの損失を均等に平均して **1 つの共有 LoRA** を更新します。辞書に学習対象外の名前が含まれていても構いません。別々の LoRA に分けたい場合は、各フォルダを単独で指定して実行します。推論と同じ名前解決を使うため、先頭の @、英字の大文字と小文字、空白と下線の違いも考慮されます。

## 記録と再開

- 実行ごとに出力先に別のフォルダを作ります。設定は config.json、集計は dataset-summary.json、学習履歴は metrics.jsonl です。モニターの「＋ 比較」で以前の metrics.jsonl を開くと、20 更新の移動平均を比較できます。
- 「プレビューを生成」で次の更新後に画像を作ります。対象欄が空なら先頭のキーワード、* なら全件です。間隔 0 は手動のみです。設定保存は Ctrl+S、読み込みは Ctrl+O です。
- 「保存して終了」は最終更新までの途中結果を保存します。「途中から再開」で Embedding なら `state.safetensors`、LoRA なら `lora/lora_state.safetensors` を選びます。LoRA の再開には元の辞書が必要で、ファイル全体の SHA-256 を照合します。モデル、K、データ、学習計画が一致する未完了の MOSS Loom 学習のみ再開できます。以前のツールの再開データは引き継げません。
- 生成に使うのは `loom-s001000.safetensors` などの更新番号付き辞書です。名前検索、別名での書き出し、同じ K の辞書同士の結合ができます。重複時の置換を指定しても元ファイルは保持します。学習したモデルが同じ辞書同士の組み合わせを推奨します。

自動移行時の出力例です。第 2 段階の開始時にグラフと更新番号が切り替わります。間隔 0 でも各段階の最終版は保存します。

~~~text
loom-日時-識別子/
  config.json
  dataset-summary.json
  metrics.jsonl
  state.safetensors
  loom-s001000.safetensors          ← 生成用の最終辞書
  lora/
    config.json                     ← 固定した辞書のパスを含む設定
    pairing.json                    ← 辞書名、SHA-256、使用した登録名、DiT
    metrics.jsonl
    lora_state.safetensors          ← LoRA 再開用
    loom-lora-s002000.safetensors    ← 生成用の LoRA
~~~

Embedding 学習を途中で終了した場合、自動移行は行いません。最終辞書の保存後、LoRA の最初の更新前に中断した場合は「既存辞書 → LoRA」でその辞書を指定できます。既存辞書から始めた場合や LoRA を途中再開した場合、元の辞書は元の場所に残ります。

### コマンドライン

GUI で保存した設定を使えます。`mode` は `embedding`、`chain`、`lora` のいずれかです。`lora` では `lora_table` が必須です。以下は専用環境をセットアップした場合の PowerShell の例です。最後の行は学習を再開する場合にだけ実行します。

~~~powershell
.\.venv\Scripts\python.exe .\trainer.py --config .\loom.json --check
.\.venv\Scripts\python.exe .\trainer.py --config .\loom.json
.\.venv\Scripts\python.exe .\trainer.py --resume .\runs\実行フォルダ\lora\lora_state.safetensors
~~~

## ComfyUI で生成する

**LoRA を使う場合** は「05 辞書と書き出し」で学習時の辞書と生成用 LoRA を選び、「2 ファイルを ComfyUI に書き出す」で ComfyUI の `models` フォルダを指定します。元の辞書の SHA-256 に一致するペアを `embeddings` と `loras` に配置します。異なる同名ファイルは上書きしません。初回は次の手順 1 でノードを追加し、再起動して [Base ＋ LoRA](workflows/MOSS_Loom_Base_LoRA.json) または [SFT ＋ LoRA](workflows/MOSS_Loom_SFT_LoRA.json) を開きます。[組み合わせと比較手順](workflows/README.md) に従い、LoRA と辞書の両方を選んでください。

1. 「05 辞書と書き出し」→「専用ノードを追加」で ComfyUI 本体を指定し、新規配置を確認します。既存の同名フォルダは変更しません。手動では `comfyui/moss_loom` をフォルダごと `ComfyUI/custom_nodes/` にコピーします。
2. 辞書を `ComfyUI/models/embeddings/` に書き出します。初回は ComfyUI を再起動し、学習に使ったモデルに合わせて [Base 用](workflows/MOSS_Loom_Base.json) または [SFT 用](workflows/MOSS_Loom_SFT.json) を開きます。
3. **MOSS Loom · Apply Prefix** の table で辞書を選ぶと、keywords で登録名と学習枚数を確認できます。名前は @ の有無を問わず検索できます。クリック、または ↑ ↓ と Enter で選びます。複数の名前は半角カンマか改行で区切ります。空欄や enabled オフでは挿入しません。旧版から更新した場合は、ノードに `web/keywords.js` が含まれていることを確認し、ComfyUI の再起動後に Ctrl + F5 でブラウザを更新してください。

詳しくは [ノードの導入ガイド](comfyui/moss_loom/README.md) を参照してください。K=1 は従来の [N,4096]、K>1 は [N,K,4096] で保存します。内蔵の vocab_json を読み、選んだ順に各 K 本を Qwen の出力の先頭に挿入します。

## 手動での確認

キャプションだけを確認するには、`start.bat` で起動し、素材を選んで「先頭 1 タグだけ削除」→「処理前後をプレビュー」と進みます。元の文の 2 個目のタグから表示されることを確認します。「Embedding → LoRA」なら LoRA 表示に切り替え、文頭に登録名が 1 個だけ追加されることを確認します。Keep 1・タグごと 100% では削除後の先頭 1 タグと、設定した場合の LoRA トリガーだけが残ります。確認後は「キャンセル」で戻れます。

1. `Check_CPU.cmd` で疑似データを使ったキャプション処理、段階別のトリガーとキャッシュ、K=1、K=4 の保存・再開、辞書結合、ノードの挿入結果、簡易モデルでの LoRA の勾配・固定辞書・AdamW の復元を確認します。終端は PASS です。実際のモデルと GUI は起動しません。
2. `start.bat` でモデルを選び、「01 ワークスペース」「03 モデルと GPU」の選択表示と DiT のファイル名を確認します。Kromoss なら `kromoss_bf16_OPD-priming.safetensors`、手動設定なら DiT の入力欄に移動します。設定保存後に再読込して表示も確認できます。
3. 画像数枚で「確認 · 2」を選んで学習します。辞書を開いて K と登録名を確認し、同梱のワークフローで OFF と ON を比較します。K=4 を 2 件指定した場合、resolved の追加数は 8 tokens です。
4. 「Embedding → LoRA」で「各段階を 2 更新に設定」を押し、学習開始後にモニターが 1 / 2 から 2 / 2 に切り替わることを確認します。最終辞書と LoRA、`lora/pairing.json` の登録名を確認します。
5. 「既存辞書 → LoRA」で単独のキーワードに未登録名を入れ、「設定を確認」で拒否されることを確認します。正しい名前に戻し、同じ辞書で学習できることを確認します。
6. 同梱の LoRA 用ワークフローで辞書を有効にしたまま、同じシードで LoRA 強度 0 と 1 を比較します。2 更新は処理確認用です。画質評価には十分に学習した重みを使います。

## ライセンスと謝辞

ツール、同梱ノード、[OOO の辞書 6 点と対応 LoRA](examples/ooo/README.md) を [Apache License 2.0](LICENSE) で配布します。モデル本体・学習素材・第三者の辞書は含みません。[MOSS-Image Base](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base/blob/main/LICENSE)、[MOSS-Image SFT](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT/blob/main/LICENSE)、[Kromoss](https://huggingface.co/lodestones/Kromoss) については各配布元の利用条件を参照してください。辞書を結合する場合は元の各辞書の利用条件も確認してください。

MOSS-Image を公開した OpenMOSS チーム、モデルの読み込み、プレビュー、LoRA の基盤を開発した kohya さんと sd-scripts の貢献者の皆さん、埋め込み手法を公開した Lode さんに感謝します。改変元の記録は [NOTICE](NOTICE) にあります。
