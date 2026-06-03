# Model adapter design

This benchmark uses a simple interface:

```python
class EnhancementModel:
    name: str
    def enhance(self, noisy: np.ndarray, sample_rate: int) -> np.ndarray:
        ...
```

Every model receives a mono waveform and returns an enhanced waveform with the same sample rate. This prevents model-specific code from leaking into metric calculation.

## Built-in adapters

- `identity`: returns noisy input directly; used as a lower-bound reference.
- `spectral_subtraction`: STFT magnitude subtraction with noise estimated from initial frames.
- `wiener_filter`: simple Wiener-style gain in the STFT domain.
- `external_command`: calls an external inference script that reads an input wav and writes an output wav.

## External command contract

External models should support this contract:

```bash
python infer.py --input input.wav --output enhanced.wav --checkpoint model.pt
```

For models that require batch directories, use `{input_dir}` and `{output_dir}` placeholders and customize the adapter or script wrapper.
