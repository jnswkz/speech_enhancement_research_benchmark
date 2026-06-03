# Data folder

Recommended layout:

```text
data/
├── raw/
│   ├── voicebank_demand/
│   ├── dns_challenge/
│   ├── librispeech/
│   └── demand_esc50/
├── interim/
│   └── resampled_16k/
├── processed/
│   ├── train_manifest.csv
│   ├── valid_manifest.csv
│   └── eval_manifest.csv
└── demo/
    ├── clean/
    ├── noisy/
    ├── noise/
    └── manifest.csv
```

Manifest schema:

| column | meaning |
| --- | --- |
| `sample_id` | unique sample id |
| `clean_path` | reference clean speech wav |
| `noisy_path` | noisy input wav |
| `noise_path` | isolated noise wav if available |
| `dataset` | source dataset name |
| `split` | train / valid / test |
| `noise_type` | white, babble, traffic, cafe, fan, etc. |
| `snr_db` | target SNR |
| `speaker_id` | speaker id if available |

Large public datasets are not included in this repository. Use `create-demo` for a small runnable example.
