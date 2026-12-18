"""Reconstruct A07 from source and replacement WAVs using the same local MP3 encoder."""

import math
from pathlib import Path
from tempfile import TemporaryDirectory


def check_splice(
    source: Path, output: Path, debug: Path, cues: list[dict], groups: list[dict]
) -> dict:
    """Check the complete splice independently of the CLI's saved timeline and pieces."""
    import torch
    import torchaudio

    original, rate = torchaudio.load(str(source))
    shift = sum(group["delta_samples"] for group in groups)
    canvas = original.new_zeros((original.size(0), original.size(-1) + shift))
    consumed = written = retained = 0

    def ramp(count: int) -> torch.Tensor:
        """Evaluate equal-power weights at sample centres."""
        return (
            torch.arange(count, dtype=original.dtype)
            * (math.pi / 2)
            / max(count - 1, 1)
        )

    for index, group in enumerate(groups, 1):
        first, last = group["sentence_ids"][0], group["sentence_ids"][-1]
        start = round(round(cues[first - 1]["start"], 3) * rate)
        end = round(round(cues[last - 1]["end"], 3) * rate)
        left, right = group["left_overlap_samples"], group["right_overlap_samples"]
        wav, replacement_rate = torchaudio.load(
            str(debug / f"replacement_{index:03d}.wav")
        )
        if replacement_rate != rate or wav.size(-1) != group["generated_samples"]:
            raise ValueError("Unexpected replacement WAV format or length")
        count = start - left - consumed
        if count < 0 or end + right > original.size(-1):
            raise ValueError("A07 expects separate edits with valid source margins")
        canvas[:, written : written + count] = original[:, consumed : start - left]
        retained += count
        written += count
        if left:
            theta = ramp(left)
            wav[:, :left] = (
                original[:, start - left : start] * theta.cos()
                + wav[:, :left] * theta.sin()
            )
        if right:
            theta = ramp(right)
            wav[:, -right:] = (
                wav[:, -right:] * theta.cos()
                + original[:, end : end + right] * theta.sin()
            )
        canvas[:, written : written + wav.size(-1)] = wav
        written += wav.size(-1)
        consumed = end + right
    if canvas.size(-1) - written != original.size(-1) - consumed:
        raise ValueError("Splice frame count does not match the source and edits")
    canvas[:, written:] = original[:, consumed:]
    retained += original.size(-1) - consumed
    with TemporaryDirectory() as directory:
        reference = Path(directory) / "reference.mp3"
        torchaudio.save(str(reference), canvas, rate)
        if reference.read_bytes() != output.read_bytes():
            raise ValueError("Re-encoded reference differs from published MP3")
    return {"samples": retained, "shift_samples": shift, "identical_mp3": True}
