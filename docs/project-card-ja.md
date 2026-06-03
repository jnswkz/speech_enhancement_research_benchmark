# ポートフォリオ入力用テキスト（日本語）

## プロジェクトURL

`https://github.com/<your-github-id>/speech-enhancement-research-benchmark`

公開後に `<your-github-id>` を自分のGitHub IDに変更してください。

## プロジェクト名

実環境ノイズ下における深層学習音声強調モデルの比較評価

## プロジェクトの目的

実環境ノイズ下で音声強調モデルの性能がどのように変化するかを明らかにするため、複数の深層学習モデルを同一条件で比較評価するベンチマーク基盤を構築しました。単にノイズ除去性能だけを見るのではなく、音質、明瞭度、話者特徴の保持、推論コストを含めて総合的に分析し、用途別に適したモデル選定の指針を作ることを目的としています。

## プロジェクトの説明

本研究では、現実環境に近いノイズ条件で単一チャネル音声強調モデルを比較するための実験パイプラインを実装しました。音声データの正規化、SNR別ノイズ付与、metadata作成、baseline推論、評価指標計算、CSV集計、図表生成までを自動化しています。

比較対象として、従来手法の Spectral Subtraction / Wiener Filter をbaselineにし、Wave-U-Net、U-Net / Hybrid U-Net、CMGAN、MP-SENet / RWSA-MambaUNet、SGMSE+ / UDiffSE などの公開checkpointや外部実装を同じ評価条件に接続できるadapter構成にしました。評価指標は SNR、SI-SDR、Segmental SNR、PESQ、STOI / ESTOI、DNSMOS、speaker embedding similarity、RTF などを想定しています。

## こだわりポイント

- モデルごとに別々の評価を行うのではなく、前処理・SNR条件・評価指標を統一したbenchmark pipelineとして設計しました。
- 内部ドメインと外部ドメイン、ノイズ種類、SNRレベルごとに結果を集計できるようにしました。
- 「高SNRだが音声が歪む」「PESQは高いが話者特徴が失われる」など、指標間のトレードオフを分析できる構成にしました。
- deep learning model だけでなく、Spectral Subtraction と Wiener Filter をbaselineとして実装し、研究の比較軸を明確にしました。
- 実データが未整備でも研究進捗を示せるように、synthetic demo dataset と再現可能な実行コマンドを用意しました。
- enhanced audio、metrics CSV、summary table、bar chart、heatmap、spectrogram を自動生成し、卒論・スライド・ポートフォリオにそのまま使える形にしました。

## 使用した技術

`Python`, `PyTorch`, `torchaudio`, `librosa`, `scipy`, `NumPy`, `pandas`, `Matplotlib`, `PESQ`, `STOI / ESTOI`, `DNSMOS`, `SpeechBrain / ECAPA-TDNN`, `YAML`, `Git`, `Docker`, `TensorBoard / Weights & Biases`

## チーム規模

1人

## チームの役割

研究テーマ設計、関連研究調査、データ前処理、baseline実装、深層学習モデルadapter設計、評価指標実装、実験管理、結果分析、レポート作成を担当しました。

## 開発期間

約4か月（16週間）

## 短めバージョン

### プロジェクトの目的

実環境ノイズ下で複数の音声強調モデルを同一条件で比較し、音質・明瞭度・話者性保持・推論コストの観点から用途別のモデル選定指針を作ることを目的としました。

### プロジェクトの説明

音声データの前処理、SNR別ノイズ付与、baseline推論、metric計算、CSV集計、図表生成までを自動化した音声強調benchmark pipelineです。Spectral Subtraction / Wiener Filterをbaselineとして実装し、Wave-U-Net、CMGAN、MP-SENet、RWSA-MambaUNet、SGMSE+ / UDiffSEなどの外部モデルをadapter形式で接続できるようにしました。

### こだわりポイント

同じデータ・同じSNR条件・同じ評価指標でモデルを比較できるようにし、SNR、SI-SDR、PESQ、STOI、DNSMOS、話者embedding similarity、RTFなどを用途別に分析できる構成にしました。
