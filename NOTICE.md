# Third-party material

The code, docs, lexicon and charting sentences in this repo are MIT-licensed (see `LICENSE`). The charting sentences are invented. No real patient is described.

## Downloaded, never committed

| What | Source | Licence |
| --- | --- | --- |
| LibriSpeech dev-clean and test-clean | Panayotov and others, https://www.openslr.org/12/ | CC BY 4.0 |
| 10-hour limited training set | Libri-light, https://github.com/facebookresearch/libri-light. A selection of LibriSpeech training audio | Audio and text: CC BY 4.0, from LibriSpeech. The Libri-light repo is MIT and gives no separate data licence |
| 3-gram language models | https://www.openslr.org/11/ | Public domain |
| `facebook/wav2vec2-base-960h`, `facebook/wav2vec2-base`, `facebook/hubert-base-ls960` | Hugging Face | Apache-2.0 |
| `microsoft/wavlm-base` | Hugging Face. The model card links to https://github.com/microsoft/UniSpeech/blob/main/LICENSE | CC BY-SA 3.0 |
| Kokoro-82M, ONNX files and English voices | `onnx-community/Kokoro-82M-v1.0-ONNX`, from `hexgrad/Kokoro-82M` | Apache-2.0 |

## Used at run time, already installed

- espeak-ng, through `espeakng-loader`, turns ordinary English words into phonemes. It is GPL-3.0. It is not copied into this repo.
- The text normalizer comes from the `openai-whisper` package, MIT.
- onnxruntime runs the Kokoro voices. It is MIT. Version 1.31.1 has code that can send usage data to Microsoft. `./vl` sets `ORT_DISABLE_TELEMETRY=1` to turn it off. The voice clips behind the reported results were made before that line was added.
