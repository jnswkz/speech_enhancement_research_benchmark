# Research log

## Week 1-2: Literature and protocol

- Defined the main problem: deep learning speech enhancement models can perform well in in-domain data but degrade under unseen real-world noise.
- Selected comparison dimensions: noise reduction, perceptual quality, intelligibility, speaker preservation, and deployment cost.
- Prepared model candidate matrix: Spectral Subtraction, Wiener Filter, Wave-U-Net, U-Net/Hybrid U-Net, CMGAN, MP-SENet/RWSA-MambaUNet, SGMSE+/UDiffSE.

## Week 3-4: Data pipeline

- Created manifest schema for clean/noisy/noise audio.
- Added synthetic demo dataset generator to test the whole benchmark without downloading large datasets.
- Added metadata columns: dataset, split, noise_type, snr_db, speaker_id.

## Week 5-6: Baselines and first inference

- Implemented identity, spectral subtraction, and Wiener filter models.
- Added external command adapter for public checkpoints.
- Added file-level metric calculation and enhanced audio export.

## Week 7-9: Main experiment plan

- Connect official checkpoints using `configs/research_models_template.yaml`.
- Run in-domain and out-of-domain evaluation.
- Store raw enhanced audio and metric CSV per model.

## Week 10-13: Analysis plan

- Group results by model, noise type, and SNR.
- Generate bar chart and heatmap.
- Compare spectrograms for qualitative analysis.
- Add inference time / RTF analysis for deployment cost.

## Week 14-16: Report and presentation

- Write final thesis report.
- Summarize trade-offs by application scenario.
- Prepare portfolio text in Japanese.
