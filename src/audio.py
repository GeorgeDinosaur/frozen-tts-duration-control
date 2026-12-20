"""Waveform baselines and length-preserving assembly for mono PCM16."""
from pathlib import Path
from subprocess import PIPE, run
import wave

import numpy as np


class WaveformError(ValueError):
    pass


def join(parts, pause_samples):
    if not parts:
        raise ValueError("need at least one audio segment")
    pause = np.zeros(pause_samples, dtype=np.int16)
    return np.concatenate([part for i, pcm in enumerate(parts) for part in ((pause, pcm) if i else (pcm,))])


def fit_samples(pcm, target):
    if len(pcm) == target:
        return pcm
    if len(pcm) > target:
        result = pcm[:target].copy()
        fade_count = min(220, len(result))
        result[-fade_count:] = np.rint(result[-fade_count:] * np.linspace(1, 0, fade_count))
        return result
    return np.pad(pcm, (0, target - len(pcm)))


def tempo(pcm, target, sample_rate, tolerance_ms, ffmpeg="ffmpeg"):
    """Return aligned PCM and the actual output sample count before alignment."""
    if not len(pcm) or target < 1:
        raise WaveformError("empty waveform or target")
    if len(pcm) == target:
        return pcm.copy(), len(pcm)
    speed = len(pcm) / target
    factors = []
    while speed > 2:
        factors.append(2)
        speed /= 2
    while speed < 0.5:
        factors.append(0.5)
        speed *= 2
    factors.append(speed)
    filters = ",".join(f"atempo={factor:.12g}" for factor in factors)
    command = [ffmpeg, "-nostdin", "-hide_banner", "-v", "error", "-threads", "1",
               "-filter_threads", "1", "-f", "s16le", "-ar", str(sample_rate), "-ac", "1",
               "-i", "pipe:0", "-af", filters, "-f", "s16le", "pipe:1"]
    process = run(command, input=np.asarray(pcm, dtype="<i2").tobytes(), stdout=PIPE, stderr=PIPE)
    if process.returncode:
        raise WaveformError(process.stderr.decode(errors="replace").strip())
    waveform = np.frombuffer(process.stdout, dtype="<i2")
    raw_samples = len(waveform)
    if not raw_samples or abs(raw_samples - target) * 1000 > tolerance_ms * sample_rate:
        error = WaveformError(f"atempo produced {raw_samples} samples for target {target}")
        error.raw_samples = raw_samples
        error.target_samples = target
        raise error
    return fit_samples(waveform, target), raw_samples


def quiet_runs(pcm, sample_rate, threshold_db=-35, minimum_ms=35):
    width = max(1, sample_rate // 100)
    blocks = len(pcm) // width
    if not blocks:
        return []
    windows = pcm[:blocks * width].astype(np.float32).reshape(blocks, width) / 32768
    quiet = np.mean(windows ** 2, axis=1) < 10 ** (threshold_db / 10)
    boundaries = np.flatnonzero(np.diff(np.r_[False, quiet, False]))
    return [(a * width, b * width) for a, b in zip(boundaries[::2], boundaries[1::2])
            if (b - a) * width * 1000 >= minimum_ms * sample_rate]


def activity(pcm, sample_rate):
    return 1 - sum(b - a for a, b in quiet_runs(pcm, sample_rate)) / len(pcm)


def shorten_pauses(pcm, target, sample_rate):
    remove = max(0, len(pcm) - target)
    pieces = []
    cursor = 0
    for start, end in quiet_runs(pcm, sample_rate):
        if start == 0 or end >= len(pcm) - sample_rate // 100 or remove <= 0:
            continue
        cut = min(remove, max(0, end - start - sample_rate // 50))
        left = (start + end - cut) // 2
        pieces.append(pcm[cursor:left])
        cursor = left + cut
        remove -= cut
    return np.concatenate([*pieces, pcm[cursor:]])


def split_native(pcm, weights, sample_rate):
    """Locate each declared boundary near its natural duration proportion."""
    pause_centers = [(a + b) // 2 for a, b in quiet_runs(pcm, sample_rate, minimum_ms=50)
                     if a > 0 and b < len(pcm) - sample_rate // 100]
    boundaries = [0]
    cumulative = 0
    for weight in weights[:-1]:
        cumulative += weight
        expected = len(pcm) * cumulative / sum(weights)
        margin = min(0.20 * len(pcm), 0.45 * sample_rate)
        candidates = [n for n in pause_centers
                      if boundaries[-1] + sample_rate // 10 < n < len(pcm) - sample_rate // 10
                      and abs(n - expected) <= margin]
        if not candidates:
            raise WaveformError("could not align native utterance to the declared phrase boundary")
        boundaries.append(min(candidates, key=lambda n: abs(n - expected)))
    boundaries.append(len(pcm))
    return [pcm[a:b] for a, b in zip(boundaries, boundaries[1:])]


def write_pcm(path, samples, sample_rate):
    with wave.open(str(Path(path)), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(sample_rate)
        output.writeframes(np.asarray(samples, dtype="<i2").tobytes())
