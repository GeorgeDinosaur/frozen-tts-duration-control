# Third-party components

This candidate contains project code, numeric observations, and documentation. Runtime dependencies and datasets are obtained separately. Read the publisher's license and model terms at acquisition.

| Component | Use and source |
| --- | --- |
| IndexTTS 2.5 | Code and model weights under the publisher's [bilibili Model Use License](https://github.com/index-tts/index-tts/blob/d9e41aac89fd00b3d71497fddb287b7f24613712/LICENSE). Use the pinned source and [publisher checkpoint](https://huggingface.co/IndexTeam/IndexTTS-2.5). The project wrapper imports that source from a separate checkout. |
| AISHELL-3 | Reference speech from the [Apache-2.0 distribution](https://openslr.org/93/). This candidate contains numeric results and no audio clips. |
| Whisper large-v2 | The upstream [Whisper repository](https://github.com/openai/whisper#license) states MIT terms for code and weights. Archived weights were verified against the source at tensor level. |
| WeSpeaker | [Apache-2.0 upstream code](https://github.com/wenet-e2e/wespeaker/blob/master/LICENSE). The evaluated [ResNet34-LM checkpoint](https://huggingface.co/pyannote/wespeaker-voxceleb-resnet34-LM) is separately labeled CC BY 4.0. This excludes the private TorchScript export. |
| FFmpeg and Rubber Band | Historical waveform executors use separate command-line tools. [FFmpeg](https://ffmpeg.org/legal.html) licensing depends on build options. [Rubber Band](https://breakfastquay.com/rubberband/license.html) offers GPL-2-or-later and commercial licensing; the study used the GPL-2+ Ubuntu package. |
| Python numerical and model runtime | [NumPy license](https://github.com/numpy/numpy/blob/v1.26.2/LICENSE.txt), [Matplotlib license](https://github.com/matplotlib/matplotlib/blob/v3.8.2/LICENSE/LICENSE), [PyTorch license](https://github.com/pytorch/pytorch/blob/v2.8.0/LICENSE), and [ICU 70 license](https://github.com/unicode-org/icu/blob/release-70-1/icu4c/LICENSE). |
| ARIS and CVPR | The research and manuscript used [ARIS](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep) and the [CVPR 2026 author kit](https://github.com/cvpr-org/author-kit/releases/tag/CVPR2026-v1(latex)). Their code and templates are not included in this candidate. |

The authors must choose the license for the project code and the permitted uses of the curated results before external release.
