# Pointscribe

Voice charting that gets acupuncture point names right.

P11 of a 20-build voice AI portfolio: **Real ASR**. Written with Claude Code; `CLAUDE.md` holds the rules the agent follows.

**Customer:** Acupuncturists who chart by voice.

**The problem, in their words** (paraphrased from research notes): "Dragon garbles 'Tai Chong, Qi Men and He Gu'; I spend as long correcting as typing."

**What we found:** a strong English recognizer with a strong language model got 0.9% of the point names right. Its ordinary word error rate gave no hint of that. Boosting the spellings that an English ear would use took it to 85.9%, at no measurable cost on ordinary speech. The names were said by **synthetic voices**. No human has been recorded yet.

## Results card

The test was scored once, after every setting was frozen on dev. Names: 334 spoken names in 150 invented sentences, two synthetic voices each, all 361 points in the lexicon. WER: all of LibriSpeech test-clean, human readers.

| Mode | Point names right (95% range), synthetic | Net | WER, test-clean |
| --- | --- | --- | --- |
| **Sounds-like spellings, weight 4** (chosen on dev) | 85.9% (81% to 91%) | 80.5% | 2.68% |
| The same at weight 1 | 82.6% (77% to 88%) | 77.5% | 2.67% |
| Our beam with an English 3-gram, no boost | 1.8% (0% to 4%) | 1.8% | 2.66% |
| Names added to the 3-gram | 5.7% (3% to 9%) | 5.4% | 2.71% |
| Library beam with the English 3-gram | 0.9% (0% to 2%) | 0.9% | 2.70% |
| No language model | 1.2% (0% to 3%) | 0.9% | 3.28% |

The same author wrote the headline's spelling rules and the pronunciations that the voices speak. With the names misread by an English voice, sounds that nobody here chose, the headline row falls to **74.3%** (net 65.9%), against 5.4% for the library's beam. So part of the gain is the rules agreeing with their author, and most of it is not. *Net* is names right, minus wrong points, minus points nobody said.

**Models trained here**, on 5 hours of speech, scored on a **1-hour subset of test-clean** without a language model. Frozen encoders with a small trained head: WavLM 23.5%, HuBERT 24.7%, wav2vec 2.0 26.6% WER. A small network trained from nothing: 82.9%. The spec asked for under 15% and under 30%. Both were missed.

**Cut for time and memory:** the training runs with and without SpecAugment, and half of the training audio (5 hours, not 10).

### Three real mistakes from the headline row

| Said | Wrote | What went wrong |
| --- | --- | --- |
| avoid **yang gu** until the second trimester has passed | avoid **yin gu** until the second trimeter has passed | A wrong point, and it looks finished. This is the dangerous kind, so it is subtracted in *net* |
| **jaw** clicking is less with nei ting and ming men | **jia che** clicking is less with nei ting and ming men | A point nobody said. "Jaw" sounds like the start of Jia Che, and the boost tipped it over |
| treatment today used **di ji**, large intestine eleven and **feng chi** | treatment to day use **d g** large intestine eleven and **functure** | Two lost names. The network wrote other letters, and no accepted spelling was near enough |

`REPORT.md` has every row, including the ones that lost, and the two times we changed the rule for choosing the headline.

## Run it

From this folder:

```
./vl -m p11_asr demo                      # one sentence, five ways, with sound
./vl -m p11_asr transcribe my.wav         # your own recording
./vl -m p11_asr owner --script            # lines to read, for a human result
./vl -m p11_asr faults --inject leak      # break it on purpose
./vl -m pytest p11_asr -q
```

`./vl` runs the shared environment of the study-track workspace on 8 of the 16 cores at low priority. Outside that workspace, use any Python 3.12 environment with numpy, scipy, torch (CPU), transformers, kenlm, pyctcdecode, soundfile, openai-whisper and matplotlib. This build also imports P2, P5 and P8 of the same portfolio. It installed nothing new.

## Data on disk

Nothing below is in this repo. All of it is in `data/`.

| Folder | What | To get it back |
| --- | --- | --- |
| `data/p11_librispeech` | the 1-hour and 9-hour training sets | `./vl -m p11_asr fetch --only train` |
| `data/LibriSpeech`, `data/librispeech_lm` | dev-clean, test-clean and the language models, shared with other builds. Don't delete them for this one | openslr.org/12 and openslr.org/11 |
| `data/p11_models` | four pretrained models, at fixed versions | `./vl -m p11_asr fetch` |
| `data/p11_cache` | saved scores, features, synthetic speech and trained heads, 21 GB (19 GB of it is encoder features) | `./vl -m p11_asr prepare`, many hours on one core |

To free the space, delete `data/p11_cache`. The saved results in `p11_asr/outputs` don't need it.

## Read more

- `REPORT.md`: every table, and what the results don't show.
- `docs/BRIEF.md`: the customer brief: what changes, the demo, the number, what not to claim.
- `docs/SPEC.md`: the full project spec from the roadmap.
- Deck: `../../study-track/tours/p11.html`
- `CLAUDE.md`: the rules the building agent follows.

## Licence

Code and docs: MIT (see `LICENSE`). Third-party data and anything derived from it keep their own licences, listed in `NOTICE.md`.

## Contributing

Commits and pull requests follow `~/Desktop/code/GITHUB-WORKFLOW.md`. Read it before any git or GitHub command.
