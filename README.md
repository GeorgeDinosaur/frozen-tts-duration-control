# Duration control in frozen zero-shot TTS

This artifact accompanies “On the Limits of Duration Control in Frozen Zero-Shot Text-to-Speech.” The study uses frozen Mandarin IndexTTS 2.5 to investigate local phrase reallocation, global compression, and the trade-offs among matched-duration executors.

## Repository contents

- [Paper PDF](paper/main.pdf), [LaTeX source](paper/main.tex), and [figures](paper/figures/)
- [Results and interpretation](RESULTS.md), [numeric evidence](evidence/), and [experiment configurations](configs/)
- [Fixed-frame wrapper](src/index_tts.py), [scoring and analysis scripts](scripts/), and [research process](RESEARCH_PROCESS.md)

To rebuild the paper, download and extract the [CVPR 2026 author kit](https://github.com/cvpr-org/author-kit/releases/tag/CVPR2026-v1(latex)), then run:

```bash
bash paper/build.sh /path/to/extracted-author-kit
```

The build uses TeX Live with pdflatex, BibTeX, and the packages required by the author kit. The supplied PDF can be opened directly.

## Reproduce the paper results on CPU

For exact byte replay use Python 3.10.19. On other versions compare numeric values with a tolerance: Python 3.13.12 shows last-place differences in 15 secondary quantities. Install the optional plotting dependencies with `python -m pip install -r requirements-analysis.txt`.

```bash
mkdir -p out
python -B -m scripts.paper_evidence --numeric evidence/observations.json --out out/evidence.json
cmp evidence/summary.json out/evidence.json
python -B -m scripts.paper_figures_revision out/evidence.json out/figures
python -B -m scripts.paper_tables_revision out/evidence.json out/executors.tex
```

Numeric observations contain per-condition executor and development exchange records, with project-local text and speaker aliases. Original and normalized edit counts, failure flags, quantized targets, latency, and secondary metrics remain available as appropriate. The identifier aliases preserve ordering for exact seeded-bootstrap replay. The historical pilot and compression sweep inputs here are aggregate evidence, with their previously calculated clustered intervals. This public analysis can recompute the main held-out statistics, the 8/16-frame contrasts, and all four figures. Recomputing archived transcriptions and the original pilot and stress intervals from audio requires the separate research records and authorized references. The study split ledger with original prompt and source IDs and the full batch runner remain private. The candidate includes no audio, transcripts, human-rating data, model weights or infrastructure configuration.

## Re-score transcripts you are authorized to use

On x86-64 Linux with ICU 70 available as `libicui18n.so.70`, supply UTF-8 JSONL rows with string fields `ref` and `hyp`. Each output row contains original CER edit counts, script-only counts, and zh-cer-v1 counts. This requires the transcripts; audio decoding and inference are separate.

```
mkdir -p out
python -B -m scripts.zh_cer /path/to/authorized-transcripts.jsonl > out/cer.jsonl
```

## Model and reference setup for a local smoke test

Use the publisher's [IndexTTS source](https://github.com/index-tts/index-tts/tree/d9e41aac89fd00b3d71497fddb287b7f24613712), [checkpoint](https://huggingface.co/IndexTeam/IndexTTS-2.5), and [model terms](https://github.com/index-tts/index-tts/blob/d9e41aac89fd00b3d71497fddb287b7f24613712/LICENSE). Use the official [setup instructions at the pinned commit](https://github.com/index-tts/index-tts/blob/d9e41aac89fd00b3d71497fddb287b7f24613712/README.md). In a separate IndexTTS checkout use its locked base dependencies (`uv sync --locked --python 3.10.19`), then run the commands below with that checkout's interpreter. Before offline use, obtain the official checkpoint and its W2V-BERT, CAMPPlus and BigVGAN assets. The layout is `checkpoints/config.yaml`, model files in `checkpoints/`, and `checkpoints/hf_cache/w2v-bert-2.0/`, `checkpoints/hf_cache/bigvgan/` and `checkpoints/hf_cache/campplus_cn_common.bin`. The wrapper checks these files before loading. The study used Python 3.10.19, PyTorch/torchaudio 2.8.0+cu128, a single NVIDIA RTX 4090 and batch size one. Authorized Mandarin references were obtained from the [AISHELL-3 Apache-2.0 distribution](https://openslr.org/93/). Obtain Whisper from [OpenAI](https://github.com/openai/whisper) and speaker embeddings from [WeSpeaker](https://github.com/wenet-e2e/wespeaker) if replaying evaluation in an authorized research environment. The GPU smoke test uses the standalone fixed-frame wrapper. Use your own authorized local WAV and the repo and checkpoints you obtained under their respective terms.

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -B -m scripts.render_smoke \
  --repo /path/to/index-tts --reference /path/to/authorized-reference.wav \
  --phrase '清晨的天空渐渐亮了。' --frames 128 --out out/smoke.wav
```

Create `out/` first if you skipped CPU replay. The smoke command builds a single phrase and checks the audio length. Exact numeric reproduction of the archived runs uses the CPU commands above. The smoke entry does not generate any reference audio, run held-out experiments, or reproduce the full comparison matrix.

See [research process](RESEARCH_PROCESS.md) and [third-party terms](THIRD_PARTY.md) for the audited release scope.
