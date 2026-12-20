"""Frame-exact adapter for the local IndexTTS 2.5 inference path."""
from contextlib import contextmanager
from dataclasses import dataclass, field
from hashlib import sha256
from math import prod
from pathlib import Path
from threading import RLock
from unittest.mock import patch
import importlib
import json
import os
import sys


@dataclass(frozen=True)
class FixedPhrase:
    text: str
    codes: tuple[int, ...]
    natural_frames: int
    semantic: object = field(repr=False, compare=False)
    prompt: object = field(repr=False, compare=False)
    mel: object = field(repr=False, compare=False)
    style: object = field(repr=False, compare=False)

    @property
    def code_hash(self):
        return sha256(json.dumps(self.codes, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class Rendered:
    samples: object
    requested_frames: int
    mel_frames: int
    seed: int


class FrameMismatch(RuntimeError):
    pass


class _StopBeforeAcoustics(Exception):
    pass


def check_assets(repo, checkpoints):
    """Validate local inputs before upstream code can take a download fallback."""
    from omegaconf import OmegaConf

    source = repo / "indextts/infer_v2_5.py"
    required = [source, checkpoints / "config.yaml"]
    cfg = OmegaConf.load(checkpoints / "config.yaml")
    if str(cfg.version) != "2.5":
        raise ValueError(f"expected IndexTTS 2.5, got {cfg.version}")
    required += [checkpoints / name for name in (
        cfg.gpt_checkpoint, cfg.s2mel_checkpoint, cfg.w2v_stat, cfg.emo_matrix,
        cfg.spk_matrix, "codec.pth", "multilingual_zh_ja_yue_char_del.tiktoken",
        "hf_cache/w2v-bert-2.0/config.json", "hf_cache/w2v-bert-2.0/preprocessor_config.json",
        "hf_cache/w2v-bert-2.0/model.safetensors", "hf_cache/campplus_cn_common.bin",
        "hf_cache/bigvgan/config.json", "hf_cache/bigvgan/bigvgan_generator.pt",
    )]
    for path in required:
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"required offline file: {path}")
        with path.open("rb") as file:
            if file.read(8) == b"version ":
                raise ValueError(f"unresolved model pointer: {path}")
    return cfg, required


class IndexTTSFrames:
    # Scoped overrides apply to this model instance only. Calls are serialized.
    def __init__(self, model, fade, sample_rate=22050, hop=256):
        import torch

        self.torch = torch
        self.model = model
        self.fade = fade
        self.sample_rate = sample_rate
        self.hop = hop
        self.device = torch.device(model.device)
        self.lock = RLock()
        self.sequence_limit = min(8192, int(model.cfg.s2mel.DiT.block_size))

    @classmethod
    def load(cls, repo, checkpoints, device="cpu", bf16=False):
        repo, checkpoints = Path(repo).resolve(), Path(checkpoints).resolve()
        cfg, _ = check_assets(repo, checkpoints)
        vocoder = json.loads((checkpoints / "hf_cache/bigvgan/config.json").read_text())
        mel = cfg.s2mel.preprocess_params
        if (vocoder["sampling_rate"] != mel.sr or mel.sr != 22050
                or vocoder["hop_size"] != mel.spect_params.hop_length
                or prod(vocoder["upsample_rates"]) != vocoder["hop_size"]):
            raise ValueError("upstream Mel and BigVGAN frame/sample mappings disagree")

        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        sys.path.insert(0, str(repo))
        try:
            upstream = importlib.import_module("indextts.infer_v2_5")
        finally:
            sys.path.pop(0)
        if Path(upstream.__file__).resolve() != repo / "indextts/infer_v2_5.py":
            raise RuntimeError(f"wrong IndexTTS module loaded: {upstream.__file__}")
        model = upstream.IndexTTS2(
            cfg_path=str(checkpoints / "config.yaml"), model_dir=str(checkpoints),
            device=device, use_bf16=bf16, use_cuda_kernel=False, use_qwen_emo=False,
        )
        if not callable(getattr(model.gpt.inference_model, "generate", None)):
            raise RuntimeError("the existing Transformers environment lacks GPT generate()")
        return cls(model, upstream.fade_out_tail, int(mel.sr), int(vocoder["hop_size"]))

    @contextmanager
    def seeded(self, seed):
        torch = self.torch
        devices = [self.device.index] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            self._seed(seed)
            yield

    def _seed(self, seed):
        self.torch.random.default_generator.manual_seed(seed)
        if self.device.type == "cuda":
            self.torch.cuda.default_generators[self.device.index].manual_seed(seed)

    def _native(self, text, reference, language):
        result = self.model.infer(
            str(reference), text, output_path=None, lang=language, interval_silence=120,
            num_beams=1, max_mel_tokens=700,
        )
        if result is None or result[0] != self.sample_rate:
            raise RuntimeError("native inference returned no audio or a different sample rate")
        return result[1].reshape(-1)

    def capture(self, text, reference, language, seed):
        """Use upstream text/GPT code and stop at the first semantic decode."""
        torch = self.torch
        model = self.model
        codec = model.semantic_codec
        codes_tensor = None
        text_split = model.split_text_by_tokens

        def require_one_segment(*args, **kwargs):
            segments = text_split(*args, **kwargs)
            if len(segments) != 1:
                raise ValueError("phrase must make exactly one native text segment")
            return segments

        def capture_codes(codes):
            nonlocal codes_tensor
            if codes.ndim != 2 or codes.shape[0] != 1 or not codes.shape[1]:
                raise ValueError("expected a nonempty single-sequence semantic code tensor")
            # Clone before leaving the upstream generator.
            codes_tensor = codes.detach().clone()
            raise _StopBeforeAcoustics

        with self.lock, torch.no_grad(), self.seeded(seed):
            with patch.object(model, "split_text_by_tokens", require_one_segment):
                with patch.object(codec, "decode", capture_codes):
                    try:
                        self._native(text, reference, language)
                    except _StopBeforeAcoustics:
                        pass
            if codes_tensor is None:
                raise RuntimeError("native inference did not reach the semantic decode boundary")
            codes = tuple(codes_tensor[0].tolist())
            if any(code < 0 or code >= model.cfg.gpt.start_mel_token for code in codes):
                raise ValueError("semantic code sequence contains a special or out-of-range token")
            semantic = codec.decode(codes_tensor)
            natural = int(semantic.shape[1] * 1.72)
            if natural < 1:
                raise ValueError("semantic codec produced no natural Mel frames")
            return FixedPhrase(text, codes, natural, semantic, model.cache_s2mel_prompt,
                               model.cache_mel, model.cache_s2mel_style)

    def native_audio(self, text, reference, language, t2s_seed, cfm_seed, audit_codes=False):
        """Baseline public inference with a separate acoustic random stream."""
        cfm = self.model.s2mel.models["cfm"]
        inference = cfm.inference
        codec = self.model.semantic_codec
        decode = codec.decode
        sequences = []

        def acoustic_seed(*args, **kwargs):
            self._seed(cfm_seed)
            return inference(*args, **kwargs)

        def audit_decode(codes):
            sequences.append(tuple(codes[0].tolist()))
            return decode(codes)

        with self.lock, self.torch.no_grad(), self.seeded(t2s_seed):
            with patch.object(cfm, "inference", acoustic_seed):
                if audit_codes:
                    with patch.object(codec, "decode", audit_decode):
                        return self._native(text, reference, language), sequences
                return self._native(text, reference, language)

    def render(self, phrase, frames, seed):
        """Call the acoustic decoder with an explicit positive integer Mel length."""
        if type(frames) is not int or frames < 1:
            raise ValueError("target Mel frames must be a positive integer")
        torch = self.torch
        modules = self.model.s2mel.models
        prompt_frames = phrase.mel.size(-1)
        if phrase.prompt.size(1) != prompt_frames or prompt_frames + frames > self.sequence_limit:
            raise FrameMismatch("reference plus requested Mel frames exceed the acoustic contract")
        with self.lock, torch.no_grad(), self.seeded(seed):
            length = torch.tensor([frames], device=self.device, dtype=torch.long)
            condition = modules["length_regulator"](
                phrase.semantic, ylens=length, n_quantizers=3, f0=None
            )[0]
            if condition.size(1) != frames:
                raise FrameMismatch(f"length regulator returned {condition.size(1)}, expected {frames}")
            condition = torch.cat([phrase.prompt, condition], dim=1)
            length = torch.tensor([condition.size(1)], device=self.device, dtype=torch.long)
            mel = modules["cfm"].inference(
                condition, length, phrase.mel, phrase.style, None, 25, inference_cfg_rate=0.7,
            )[:, :, prompt_frames:]
            if mel.size(-1) != frames:
                raise FrameMismatch(f"CFM returned {mel.size(-1)}, expected {frames}")
            wave = self.model.bigvgan(mel.float()).reshape(1, -1)
            if wave.numel() != frames * self.hop:
                raise FrameMismatch(f"BigVGAN returned {wave.numel()} samples for {frames} frames")
            pcm = torch.clamp(32767 * wave, -32767.0, 32767.0).cpu()
            pcm = self.fade(pcm, self.sample_rate).to(torch.int16).numpy().reshape(-1)
        return Rendered(pcm, frames, mel.size(-1), seed)
