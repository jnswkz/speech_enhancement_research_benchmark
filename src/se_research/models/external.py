from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shlex
import subprocess
import tempfile
import time

import numpy as np

from se_research.audio.io import read_wav, write_wav, match_length
from se_research.models.base import EnhancementModel, EnhancementResult


@dataclass
class ExternalCommandModel(EnhancementModel):
    """Adapter for public checkpoints or official model repositories.

    The command may use `{input}` and `{output}` placeholders. The adapter writes the
    noisy waveform to a temporary wav file, executes the command, and reads the enhanced
    wav file back into the benchmark pipeline.
    """

    name: str
    command: str
    expected_sample_rate: int | None = None

    def enhance(self, noisy: np.ndarray, sample_rate: int) -> EnhancementResult:
        if self.expected_sample_rate is not None and sample_rate != self.expected_sample_rate:
            raise ValueError(
                f"Model {self.name} expects {self.expected_sample_rate} Hz but received {sample_rate} Hz"
            )
        with tempfile.TemporaryDirectory(prefix=f"{self.name}_") as tmp:
            tmp_dir = Path(tmp)
            input_path = tmp_dir / "input.wav"
            output_path = tmp_dir / "output.wav"
            write_wav(input_path, noisy, sample_rate)
            command = self.command.format(input=input_path, output=output_path, input_dir=tmp_dir, output_dir=tmp_dir)
            start = time.perf_counter()
            completed = subprocess.run(shlex.split(command), check=False, capture_output=True, text=True)
            elapsed = time.perf_counter() - start
            if completed.returncode != 0:
                raise RuntimeError(
                    f"External model {self.name} failed with code {completed.returncode}\n"
                    f"STDOUT:\n{completed.stdout}\nSTDERR:\n{completed.stderr}"
                )
            if not output_path.exists():
                raise FileNotFoundError(f"External model {self.name} did not create {output_path}")
            enhanced, sr = read_wav(output_path, target_sr=sample_rate)
            enhanced = match_length(enhanced, len(noisy))
            return EnhancementResult(
                audio=enhanced,
                metadata={"inference_time_sec": elapsed, "kind": "external_command"},
            )
