# Speech Enhancement Benchmark in Real-World Noisy Environments

**Student:** Nguyen Huu Lam Giang - 23520408  
**Supervisor:** Dr. Ha Minh Tan  
**Project title:** A Comparative Evaluation of Deep Learning Models for Speech Enhancement in Real-World Noisy Environments

## Overview

This repository provides a reproducible benchmark pipeline for single-channel speech enhancement under noisy conditions. The current implementation focuses on the end-to-end experimental framework: preparing demo data, mixing speech with different noise types and SNR levels, running baseline enhancement methods, computing evaluation metrics, generating CSV summaries, and visualizing results.

The project is designed so that deep learning models with public checkpoints or official inference scripts can be connected later through a common adapter interface. This keeps data preparation, metric calculation, and reporting consistent across all compared models.

## Implemented Features

- Synthetic demo dataset with clean, noise, and noisy audio samples.
- Noise types: `white`, `fan`, `cafe`, and `babble`.
- SNR conditions: `-5 dB` and `0 dB`.
- Baseline enhancement methods:
  - `noisy_input`
  - `spectral_subtraction`
  - `wiener_filter`
- Implemented metrics:
  - SNR
  - SNR improvement
  - Segmental SNR
  - SI-SDR
  - SI-SDR improvement
  - Log Spectral Distance
  - Real-time factor and inference time
- Demo results under `results/demo_baseline_benchmark/`, including:
  - file-level metrics
  - model-level summaries
  - summaries by noise type and SNR
  - enhanced audio samples
  - plots and spectrogram visualizations
- External model adapter design for models such as Wave-U-Net, CMGAN, MP-SENet, RWSA-MambaUNet, SGMSE+, and UDiffSE.

## Repository Structure

```text
configs/                 Experiment configuration files
data/                    Demo data and manifest files
docs/                    Research notes, metric notes, and adapter documentation
experiments/             Experiment logs
notebooks/               Placeholder for analysis notebooks
results/                 Benchmark outputs, enhanced audio, CSV files, and plots
scripts/                 Helper scripts
src/se_research/         Main Python package
tests/                   Basic unit tests for metrics
```

## Installation

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
pip install -e .
```

To run unit tests, install `pytest` first:

```bash
pip install pytest
pytest -q
```

## Running the Demo Benchmark

Generate the synthetic demo dataset:

```bash
python -m se_research.cli create-demo --out data/demo --samples 12 --duration 2.0
```

Run the configured baseline benchmark:

```bash
python -m se_research.cli run --config configs/demo_benchmark.yaml
```

Summarize metrics and generate plots:

```bash
python -m se_research.cli summarize \
  --metrics results/demo_baseline_benchmark/metrics.csv \
  --out results/demo_baseline_benchmark
```

The main outputs are:

```text
results/demo_baseline_benchmark/
├── enhanced/                 Enhanced audio files by model
├── metrics.csv               File-level metric results
├── summary_by_model.csv      Model-level summary
├── summary_by_noise_snr.csv  Summary by noise type and SNR condition
└── plots/                    Bar charts, heatmaps, and spectrograms
```

## Current Demo Results

Based on `summary_by_model.csv`, the current demo benchmark produces the following average results:

| Model | Average SNR Improvement | Average SI-SDR Improvement | Average RTF |
|---|---:|---:|---:|
| noisy_input | 0.000 dB | 0.000 dB | 0.000017 |
| spectral_subtraction | 2.946 dB | -3.430 dB | 0.005550 |
| wiener_filter | 2.908 dB | -2.580 dB | 0.003523 |

The two traditional baselines improve SNR by about 2.9 dB on the demo set. However, SI-SDR decreases in several cases, showing that noise reduction can introduce signal distortion. This supports the main motivation of the project: speech enhancement models should be evaluated using multiple complementary metrics rather than a single score.

## Connecting External Deep Learning Models

Deep learning models with public checkpoints or official inference scripts can be connected through the `external_command` mechanism in `configs/research_models_template.yaml`.

Example:

```yaml
models:
  - name: cmgan_public_ckpt
    type: external_command
    command: "python external/CMGAN/infer.py --input {input} --output {output} --ckpt checkpoints/cmgan.pt"
```

The benchmark pipeline passes an input WAV file to the external command and expects an enhanced output WAV file. After that, the same metric and reporting pipeline is applied, which helps keep comparisons fair and reproducible.

## Planned Extensions

- Add manifest builders for VoiceBank-DEMAND, DNS Challenge, and LibriSpeech combined with DEMAND or ESC-50 noise.
- Integrate full perceptual and intelligibility metrics such as PESQ, STOI/ESTOI, and DNSMOS.
- Add speaker identity preservation metrics using ECAPA-TDNN or x-vector embeddings.
- Connect public checkpoints or official inference scripts for Wave-U-Net, CMGAN, MP-SENet, RWSA-MambaUNet, SGMSE+, and UDiffSE.
- Measure deployment-oriented metrics such as parameter count, FLOPs, GPU/CPU memory usage, and real-time factor on consistent hardware.

## Notes on the Current Scope

The current codebase is a working benchmark skeleton with reproducible demo data, traditional baselines, metrics, result files, and plots. The deep learning models are not fully integrated yet; they are represented through the adapter design and should be added with official checkpoints or external inference scripts in future experiments.

Before rerunning the benchmark on another machine, make sure all dependencies in `requirements.txt` are installed.
