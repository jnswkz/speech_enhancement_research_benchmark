# Metrics notes

## Implemented in this repository

- `snr`: signal-to-noise ratio between clean reference and enhanced output.
- `snr_improvement`: output SNR minus noisy input SNR.
- `segmental_snr`: frame-level SNR averaged over short windows.
- `si_sdr`: scale-invariant signal-to-distortion ratio.
- `si_sdr_improvement`: output SI-SDR minus noisy input SI-SDR.
- `log_spectral_distance`: spectral distortion in log magnitude space.

## Optional metrics to add for thesis experiments

- `PESQ`: perceptual speech quality.
- `STOI / ESTOI`: intelligibility estimate.
- `DNSMOS`: non-intrusive speech quality estimate.
- `ECAPA-TDNN / x-vector cosine similarity`: speaker identity preservation.
- `RTF`: real-time factor, computed as inference time divided by audio duration.

## Interpretation caution

No single metric should be treated as the final answer. A model can improve SNR while damaging naturalness, or improve PESQ while losing speaker characteristics. Final conclusions should be grouped by target application.
