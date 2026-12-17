# OOO を ComfyUI で試す

学習済みの絵柄を `@ooo` で呼び出します。まずは **Kromoss v3 の K=1** で辞書のオン・オフを見比べてください。トレーナーのインストールや学習は不要です。

## 最初の 1 枚

1. [ZIP](https://github.com/oron1208/MossLoom/archive/refs/heads/main.zip) を展開します。[モデルの準備](../../README.md#モデルの準備) に沿って、MOSS-Image 対応の ComfyUI に Kromoss v3、Qwen3.5-9B、FLUX.2 VAE を用意します。
2. [moss_loom](../../comfyui/moss_loom/) をフォルダごと `ComfyUI/custom_nodes/` にコピーします。`custom_nodes/moss_loom/__init__.py` と `custom_nodes/moss_loom/web/keywords.js` があることを確認します。
3. [K=1 の辞書](embeddings/custom-k1-ooo_K1-s005000.safetensors) を `ComfyUI/models/embeddings/` にコピーします。ComfyUI を再起動し、ブラウザも再読み込みします。
4. [Kromoss_OOO_K1.json](workflows/Kromoss_OOO_K1.json) を ComfyUI にドロップします。モデル名が手元と違う場合は各ローダーで選び直してください。**MOSS Loom · Apply Prefix** の `table` が上記の辞書、`keywords` が `@ooo` になっていることを確認して実行します。
5. シードを固定し、同じノードの `enabled` だけをオフにして再実行します。辞書内の登録名は `ooo` です。このノードでは `@ooo` と `ooo` の両方で検索できます。

## Kromoss でベクトル数を比較する

K は 1 件の登録名に割り当てるベクトルの本数です。[embeddings](embeddings/) から `custom-` で始まる辞書 5 点を上と同じ場所に入れ、[6 条件をまとめて生成するワークフロー](workflows/Kromoss_OOO_compare.json) を開きます。各辞書を個別に試す場合は、最初のワークフローで `table` だけを切り替えます。

| OFF | K=1 | K=2 |
| :---: | :---: | :---: |
| ![OFF](images/lighthouse-OFF.png) | ![K=1](images/lighthouse-K1.png) | ![K=2](images/lighthouse-K2.png) |
| **K=4** | **K=8** | **K=16** |
| ![K=4](images/lighthouse-K4.png) | ![K=8](images/lighthouse-K8.png) | ![K=16](images/lighthouse-K16.png) |

灯台の生成条件は 1024 × 1024、シード 4218、37 ステップ、CFG 3.2、er_sde / simple です。Kromoss の比較では LoRA を使っていません。環境やバージョンによって出力は変わります。

### 同じ 578 枚で各 5,000 更新の実測

| K | 辞書のバイト数 | 直近 1,000 更新の平均 Loss | 記録時間 | ピーク割当量 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 17,008 | 0.43513 | 29分36秒 | 10.1065 GiB |
| 2 | 33,392 | 0.43589 | 29分17秒 | 10.1071 GiB |
| 4 | 66,160 | 0.43526 | 29分17秒 | 10.1090 GiB |
| 8 | 131,696 | 0.43469 | 29分23秒 | 10.1111 GiB |
| 16 | 262,776 | 0.43445 | 29分45秒 | 10.1147 GiB |

K=1 と K=16 の差は約 9 秒、ピーク割当量の差は約 8.4 MiB でした。時間は設定の保存から最終辞書の保存まで、メモリは学習時のピーク割当量です。各条件 1 回の記録で、環境やキャッシュ状態にも左右されます。Loss の差は小さく、好みの仕上がりは顔や線、背景を見比べて選ぶのがおすすめです。

[メイドの比較画像](images/01_Maid_Embedding.png) ・ [測定結果の図](images/02_Maid_Metrics.png) ・ [レポート PDF](metrics/Maid_K5000_Report.pdf) ・ [実測 CSV](metrics/Kromoss_K5000_metrics.csv)

![メイドの顔を同じ条件で比較](images/01_Maid_Embedding.png)

## Base で Embedding と LoRA を組み合わせる

こちらは **MOSS-Image Base** 用です。上の Kromoss 用辞書とは別に学習しました。次の 2 ファイルを組にして使います。

| ファイル | コピー先 |
| --- | --- |
| [Base の辞書・20,000 更新](embeddings/base-k1-ooo3-s020000.safetensors) | `ComfyUI/models/embeddings/` |
| [対応 LoRA・2,000 更新](loras/ooo3-lora-s002000.safetensors) | `ComfyUI/models/loras/` |

[辞書のみの例](workflows/Base_OOO_K1.json) は B3 です。[辞書と LoRA の例](workflows/Base_OOO_K1_LoRA.json) では、ノードの `@ooo` に加えて通常プロンプトの先頭にも `ooo, ` が入ります。LoRA の効果だけを見るときは後者を開き、**辞書を有効にしたまま** LoRA の強度を 0 と 1 に切り替えて E3 と F3 を比較します。

| B3 ・ 辞書 | E3 ・ 辞書＋文頭の ooo | F3 ・ E3＋LoRA |
| :---: | :---: | :---: |
| ![B3](images/base-B3_plain.png) | ![E3](images/base-E3_trigger.png) | ![F3](images/base-F3_trigger_lora.png) |

LoRA に記録された学習時の辞書名は `ooo3-s020000.safetensors` です。配布用のファイル名には `base-k1-` を付けています。中身は同一です。CSV の Kromoss 用辞書名にも配布時に `custom-k…-` を付けました。[SHA-256 一覧](SHA256SUMS) で照合できます。

OOO の辞書と対応 LoRA は [Apache License 2.0](../../LICENSE) です。モデル本体は各配布元から取得してください。詳しくは [ライセンスと謝辞](../../README.md#ライセンスと謝辞) をご覧ください。
