# Research plan

## Research question

Which speech enhancement model is most suitable for each target application under real-world noise: communication quality, ASR preprocessing, speaker recognition preprocessing, or forensic audio analysis?

## Scope

- Single-channel speech enhancement
- Denoising background noise in time-domain or STFT-domain
- In-domain and out-of-domain evaluation
- Noise types: stationary, non-stationary, babble, traffic, cafe, fan, keyboard, indoor ambient
- SNR levels: -5, 0, 5, 10 dB

## Model groups

| Group | Candidate models | Role |
| --- | --- | --- |
| Traditional baseline | Wiener Filter, Spectral Subtraction | Non-DL reference baseline |
| Time-domain U-Net | Wave-U-Net | Direct waveform model |
| Spectrogram U-Net | U-Net / Hybrid U-Net | CNN encoder-decoder baseline |
| Perceptual/GAN | CMGAN | Quality-oriented enhancement |
| Modern efficient model | MP-SENet / RWSA-MambaUNet | Generalization and cost trade-off |
| Generative model | SGMSE+ / UDiffSE | Subset experiment due to inference cost |

## Evaluation dimensions

| Dimension | Metrics |
| --- | --- |
| Noise reduction / distortion | SNR, Segmental SNR, SI-SDR |
| Perceptual quality | PESQ, DNSMOS, CSIG/CBAK/COVL |
| Intelligibility | STOI / ESTOI |
| Speaker preservation | ECAPA-TDNN or x-vector cosine similarity |
| Deployment cost | Parameters, FLOPs, RTF, memory, inference time |

## Experiment stages

1. Literature survey and experimental protocol design
2. Data preparation and manifest creation
3. Baseline implementation and smoke tests
4. Public checkpoint integration through adapters
5. Official inference runs on test sets
6. Metric calculation and visualization
7. Qualitative listening and spectrogram comparison
8. Report, slide, and recommendation writing
