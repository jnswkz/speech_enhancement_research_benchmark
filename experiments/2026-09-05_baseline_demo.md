# Experiment card: baseline demo

## Goal

Smoke-test the benchmark pipeline using a synthetic dataset before connecting public datasets and deep learning checkpoints.

## Dataset

- Synthetic speech-like clean signals
- Synthetic noise: white, fan, cafe, babble
- SNR: -5, 0, 5, 10 dB

## Models

- noisy input
- spectral subtraction
- Wiener filter

## Metrics

- SNR
- SNR improvement
- Segmental SNR
- SI-SDR
- SI-SDR improvement
- Log Spectral Distance
- RTF

## Expected observation

Traditional baselines should reduce part of stationary noise, but can distort speech-like components under non-stationary noise. This motivates comparing deep learning models later.
