"""Render one authorized reference/phrase with the frozen frame-control wrapper."""
import argparse
from pathlib import Path

from src.audio import write_pcm
from src.index_tts import IndexTTSFrames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--phrase", required=True)
    parser.add_argument("--frames", required=True, type=int)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--t2s-seed", default=2401, type=int)
    parser.add_argument("--cfm-seed", default=3501, type=int)
    args = parser.parse_args()
    if args.frames < 1 or not args.reference.is_file() or args.out.exists():
        parser.error("Expect positive frames, an existing authorized reference and a new output path")
    model = IndexTTSFrames.load(args.repo, args.repo/"checkpoints", "cuda:0", True)
    fixed = model.capture(args.phrase, args.reference, "zh", args.t2s_seed)
    result = model.render(fixed, args.frames, args.cfm_seed)
    assert len(result.samples) == model.hop * args.frames
    write_pcm(args.out, result.samples, model.sample_rate)


if __name__ == "__main__":
    main()
