# Speech Enhancement Research Benchmark

**研究テーマ:** 実環境ノイズ下における深層学習ベース音声強調モデルの比較評価  
**Student:** Nguyen Huu Lam Giang / 23520408  
**Supervisor:** TS. Ha Minh Tan

このリポジトリは、卒業研究「現実環境ノイズにおける音声強調モデルの比較評価」を進めていることが分かるように作成した、再現可能な研究用コードベースです。単にモデルを動かすだけではなく、データ準備、SNR別ノイズ付与、baseline推論、評価指標計算、結果集計、図表生成までを一つの benchmark pipeline として整理しています。

## 研究の狙い

現実環境では、ノイズは非定常・多様・時間変化し、学習データと評価データの分布がずれることがあります。そのため、本研究では複数の音声強調モデルを同一条件で評価し、PESQ/STOI/SI-SDR/SNR/DNSMOS/話者性保持/推論コストなどの観点から、用途別にどのモデルが適しているかを分析します。

## 実装済みの内容

- synthetic demo dataset 生成: clean speech 風信号、white/fan/cafe/babble noise、SNR別 noisy audio
- baseline model: `identity`, `spectral_subtraction`, `wiener_filter`
- external model adapter: Wave-U-Net / CMGAN / MP-SENet / RWSA-MambaUNet / SGMSE+ / UDiffSE などの公開checkpointや外部スクリプトを差し替えるための共通インターフェース
- metrics: SNR, SNR improvement, Segmental SNR, SI-SDR, SI-SDR improvement, Log Spectral Distance
- optional metrics: PESQ, STOI/ESTOI, DNSMOS, speaker embedding similarity は依存ライブラリ導入後に拡張可能
- result reporting: CSV集計、noise type / SNR / model 別 summary、bar chart、heatmap
- portfolio用の日本語説明: `docs/project-card-ja.md`

## ディレクトリ構成

```text
speech_enhancement_research_benchmark/
├── configs/                 # 実験設定 YAML
├── data/                    # データ配置場所、demo manifest
├── docs/                    # 研究計画、モデル候補、portfolio説明
├── experiments/             # 実験メモ、run log
├── notebooks/               # 分析notebook置き場
├── results/                 # benchmark結果、enhanced wav、図表
├── scripts/                 # 実行しやすいwrapper script
├── src/se_research/         # メインPython package
└── tests/                   # 基本metricの単体テスト
```

## セットアップ

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

`pesq`, `pystoi`, `torch`, `torchaudio`, `speechbrain` は研究本番用の optional dependency です。まずは最小構成で demo benchmark が動くようにしています。

## Demo benchmark の実行

```bash
# 1. synthetic demo dataset を作成
python -m se_research.cli create-demo --out data/demo --samples 12 --duration 2.0

# 2. baseline benchmark を実行
python -m se_research.cli run --config configs/demo_benchmark.yaml

# 3. 結果を集計して図表を作成
python -m se_research.cli summarize --metrics results/demo_baseline_benchmark/metrics.csv --out results/demo_baseline_benchmark
```

生成される主な成果物:

```text
results/demo_baseline_benchmark/
├── enhanced/                # モデルごとの強調後音声
├── metrics.csv              # file-level metric
├── summary_by_model.csv     # model-level summary
├── summary_by_noise_snr.csv # noise type / SNR別 summary
└── plots/                   # bar chart, heatmap
```

## 外部モデルを接続する方法

公開checkpointや論文公式実装を使う場合は、`configs/research_models_template.yaml` の `external_command` を編集します。

```yaml
models:
  - name: cmgan_public_ckpt
    type: external_command
    command: "python external/CMGAN/infer.py --input {input} --output {output} --ckpt checkpoints/cmgan.pt"
```

この形式にすると、本benchmark側は入力wavと出力wavだけを管理し、各モデルの実装差分を adapter に閉じ込められます。これにより、公平な評価条件、同じmetric計算、同じsummary生成を保てます。

## 研究で追加する予定の項目

- VoiceBank-DEMAND / DNS Challenge / LibriSpeech + DEMAND/ESC-50 の manifest builder
- PESQ, STOI/ESTOI, DNSMOS の full metric integration
- ECAPA-TDNN embedding による話者性保持評価
- Wave-U-Net, U-Net/Hybrid U-Net, CMGAN, MP-SENet/RWSA-MambaUNet, SGMSE+/UDiffSE の adapter追加
- real-time factor、GPU memory、FLOPs、parameter count の自動計測

## 使い方の位置づけ

このコードベースは「研究が進行中であること」を見せるための skeleton ではありますが、baseline benchmark は実際に実行できます。深層学習モデル本体は外部実装・公開checkpointの接続前提にしてあり、後からモデルを増やしても同じ評価pipelineで比較できます。
