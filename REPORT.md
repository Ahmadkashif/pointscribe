# Pointscribe: results

Every table here is built from a saved run by `./vl -m p11_asr report`. The deck explains the ideas. This file holds the numbers.

**Read this first.** Every point name was said by a synthetic voice (Kokoro). No human has been recorded yet. The sentences are invented. No other dictation product was tested.

## The results card

150 invented charting sentences, each read by two synthetic voices, hold 334 spoken point names. All 361 points are in the lexicon. The test was scored once, after every setting was frozen on dev. WER is on all 2,620 clips of LibriSpeech test-clean, which are human readers.

| Mode | Point names right (95% range), synthetic voices | Net | Wrong points | Points nobody said | WER, all of test-clean | Points of WER over the library's LM |
| --- | --- | --- | --- | --- | --- | --- |
| **+ sounds-like spellings (rules and voices share an author)** | **85.9%** (81% to 91%) | 80.5% | 15 | 3 | **2.68%** | -0.02 |
| + the same at weight 1 (same caveat) | 82.6% (77% to 88%) | 77.5% | 15 | 2 | 2.67% | -0.03 |
| beam + English 3-gram, our decoder | 1.8% (0% to 4%) | 1.8% | 0 | 0 | 2.66% | -0.04 |
| + names added to the 3-gram | 5.7% (3% to 9%) | 5.4% | 1 | 0 | 2.71% | +0.01 |
| beam + English 3-gram, library decoder | 0.9% (0% to 2%) | 0.9% | 0 | 0 | 2.70% | +0.00 |
| greedy, no language model | 1.2% (0% to 3%) | 0.9% | 1 | 0 | 3.28% | +0.58 |

The headline is the first row. **The same author wrote its spelling rules and the pronunciations that the voices speak**, so read it with the section on circularity below.

- *Point names right*: the exact name, in the right place. The range comes from redrawing sentences, 95%.
- *Net*: names right, minus wrong points, minus points nobody said.
- *Wrong points*: another real point was written instead. These look finished, so they are the dangerous ones.

What it says:

- A strong English recognizer with a strong language model gets almost no point names right.
- Its ordinary WER hides that completely.
- Teaching the language model the names helps a little. Boosting whole names helps more. Boosting the spellings that an English ear would use helps most.
- On ordinary speech, the headline's WER is level with the library's decoder. It does write about 0.3 points per 1,000 words that nobody said.
- Weight 4 is not shown to be better than weight 1. The two rows are within each other's range.

## How the headline was chosen, and two changes to the rule

The rule was written down before tuning, and changed twice after dev results had been seen. Both changes came before any test clip was scored.

1. **At first:** the mode with the highest recall on dev, among those that add no more than 0.1 points of WER on dev-clean against the library's decoder with the plain language model.
2. **First change, to net recall.** A strong boost found many names and also wrote many wrong points. Recall alone rewarded that.
3. **Second change, to a fairer baseline.** The library's own hotwords run in the library's decoder. Our boosts run in our own beam, which was 0.12 points worse on dev before any boost was added. That gap used up the whole allowance. So each boost is now priced against the same decoder without a boost.

**Under the rule before the second change, "names added to the 3-gram" would have been the headline.** Its test row is in the card above. The dev table below shows what the choice was made from.

| Mode | Best weight | Names right | Net | Wrong points | dev-clean WER |
| --- | --- | --- | --- | --- | --- |
| beam + English 3-gram, library decoder | none | 1.7% | 1.7% | 0 | 2.19% |
| beam + English 3-gram, our decoder | none | 1.7% | 1.7% | 0 | 2.31% |
| + hotwords, one syllable each | 5 | 2.3% | 2.3% | 0 | 2.25% |
| + hotwords, rare syllables only | 5 | 2.3% | 2.3% | 0 | 2.22% |
| + whole-name boost | 16 | 16.5% | 14.8% | 3 | 2.31% |
| + names added to the 3-gram | 0.05 | 4.5% | 4.5% | 0 | 2.19% |
| + names added and boosted | 16 | 25.0% | 15.9% | 16 | 2.33% |
| + sounds-like spellings (rules and voices share an author) | 4 | 81.2% | 75.6% | 10 | 2.39% |

The 0.12 gap on dev did not repeat. On test-clean our beam is 0.04 points *better* than the library's. So it looks like noise from one hour of audio, and not a defect. The likely source of the small differences is that the two decoders prune differently. We didn't chase it.

## Every mode on the test, including the ones that lost

| Mode | Point names right (95% range), synthetic voices | Net | Wrong points | Points nobody said | WER, all of test-clean | Points of WER over the library's LM |
| --- | --- | --- | --- | --- | --- | --- |
| greedy, no language model | 1.2% (0% to 3%) | 0.9% | 1 | 0 | 3.28% | +0.58 |
| beam, no language model | 0.9% (0% to 2%) | 0.6% | 1 | 0 | 3.21% | +0.51 |
| beam + English 3-gram, library decoder | 0.9% (0% to 2%) | 0.9% | 0 | 0 | 2.70% | +0.00 |
| + hotwords, one syllable each | 2.1% (1% to 4%) | 2.1% | 0 | 0 | 2.78% | +0.08 |
| + hotwords, rare syllables only | 1.5% (0% to 3%) | 1.5% | 0 | 0 | 2.72% | +0.02 |
| beam + English 3-gram, our decoder | 1.8% (0% to 4%) | 1.8% | 0 | 0 | 2.66% | -0.04 |
| + whole-name boost | 17.4% (12% to 23%) | 12.6% | 16 | 0 | 2.66% | -0.05 |
| + names added to the 3-gram | 5.7% (3% to 9%) | 5.4% | 1 | 0 | 2.71% | +0.01 |
| + names added and boosted | 28.4% (22% to 35%) | 15.0% | 45 | 0 | 2.66% | -0.04 |
| **+ sounds-like spellings (rules and voices share an author)** | **85.9%** (81% to 91%) | 80.5% | 15 | 3 | **2.68%** | -0.02 |
| + the same at weight 1 (same caveat) | 82.6% (77% to 88%) | 77.5% | 15 | 2 | 2.67% | -0.03 |

| Mode | Codes right | Names in a dev sentence | Names not in one | WER, ordinary words | WER, point words |
| --- | --- | --- | --- | --- | --- |
| greedy, no language model | 7 of 16 | 0.0% | 2.2% | 11.8% | 86.8% |
| beam, no language model | 7 of 16 | 0.0% | 1.7% | 11.8% | 85.9% |
| beam + English 3-gram, library decoder | 9 of 16 | 0.6% | 1.1% | 11.1% | 93.5% |
| + hotwords, one syllable each | 9 of 16 | 2.6% | 1.7% | 11.0% | 86.7% |
| + hotwords, rare syllables only | 9 of 16 | 1.3% | 1.7% | 11.2% | 90.3% |
| beam + English 3-gram, our decoder | 8 of 16 | 1.3% | 2.2% | 10.5% | 91.5% |
| + whole-name boost | 8 of 16 | 20.8% | 14.4% | 10.2% | 73.9% |
| + names added to the 3-gram | 9 of 16 | 3.2% | 7.8% | 11.1% | 87.2% |
| + names added and boosted | 8 of 16 | 29.9% | 27.2% | 11.2% | 61.1% |
| + sounds-like spellings (rules and voices share an author) | 8 of 16 | 89.6% | 82.8% | 10.2% | 13.2% |
| + the same at weight 1 (same caveat) | 8 of 16 | 85.7% | 80.0% | 10.2% | 16.1% |

*Codes* are spoken like "LI four". There are only 16 in the test, so that column is weak evidence. *Names in a dev sentence* also appear in the sentences used for tuning. *Names not in one* do not.

## Is the headline marking its own homework?

The voices read every sentence twice. In one version the names are said with sounds written by hand. In the other, an English voice misreads the pinyin from the page, and nobody here chose the sounds.

| Set | Mode | Written by hand | Net | Misread | Net |
| --- | --- | --- | --- | --- | --- |
| dev | greedy, no language model | 1.1% | 1.1% | 15.3% | 14.8% |
| dev | beam, no language model | 1.1% | 1.1% | 15.3% | 14.8% |
| dev | beam + English 3-gram, library decoder | 1.7% | 1.7% | 13.1% | 13.1% |
| dev | + hotwords, one syllable each | 2.3% | 2.3% | 14.8% | 14.8% |
| dev | + hotwords, rare syllables only | 2.3% | 2.3% | 14.2% | 14.2% |
| dev | beam + English 3-gram, our decoder | 1.7% | 1.7% | 8.5% | 8.5% |
| dev | + whole-name boost | 16.5% | 14.8% | 36.9% | 33.0% |
| dev | + names added to the 3-gram | 4.5% | 4.5% | 21.0% | 20.5% |
| dev | + names added and boosted | 25.0% | 15.9% | 43.2% | 36.9% |
| dev | + sounds-like spellings (rules and voices share an author) | 81.2% | 75.6% | 72.2% | 61.9% |
| dev | + the same at weight 1 (same caveat) | 79.0% | 74.4% | 68.2% | 60.2% |
| test | greedy, no language model | 1.2% | 0.9% | 10.2% | 9.9% |
| test | beam, no language model | 0.9% | 0.6% | 10.2% | 9.9% |
| test | beam + English 3-gram, library decoder | 0.9% | 0.9% | 5.4% | 5.4% |
| test | + hotwords, one syllable each | 2.1% | 2.1% | 9.0% | 8.4% |
| test | + hotwords, rare syllables only | 1.5% | 1.5% | 8.1% | 7.8% |
| test | beam + English 3-gram, our decoder | 1.8% | 1.8% | 4.5% | 4.5% |
| test | + whole-name boost | 17.4% | 12.6% | 33.2% | 29.6% |
| test | + names added to the 3-gram | 5.7% | 5.4% | 20.1% | 19.5% |
| test | + names added and boosted | 28.4% | 15.0% | 45.2% | 35.6% |
| test | + sounds-like spellings (rules and voices share an author) | 85.9% | 80.5% | 74.3% | 65.9% |
| test | + the same at weight 1 (same caveat) | 82.6% | 77.5% | 69.5% | 62.9% |

**Part of the headline is the rules agreeing with their author.** On test, the headline mode falls from 85.9% to 74.3% when the names are misread, and its net falls further, from 80.5% to 65.9%. That drop of 12 to 15 points is the size of the effect we can see.

Most of the gain stays. On the misread names the library's beam gets 5.4%, and the headline mode still adds 69 points.

Every other mode moves the opposite way. Misread names are easier for them, because an English voice reading "Tai Chong" is closer to what an English recognizer expects.

How many spoken names sound exactly like one of the rules' spellings read aloud:

| Set and pronunciation | Names said | Exact match with a rule's spelling | Share |
| --- | --- | --- | --- |
| dev, trained | 88 | 44 | 50.0% |
| dev, misread | 88 | 51 | 58.0% |
| test, trained | 167 | 79 | 47.3% |
| test, misread | 167 | 99 | 59.3% |

The cleaner test is to split the names by that match. This split was added after the test was scored. No setting depends on it.

| Pronunciation | Exact match with a spelling (95% range) | No exact match (95% range) |
| --- | --- | --- |
| trained | 140 of 158, 88.6% (82% to 95%) | 147 of 176, 83.5% (76% to 90%) |
| misread | 150 of 198, 75.8% (69% to 83%) | 98 of 136, 72.1% (62% to 82%) |

Names that match a spelling exactly do slightly better: 5 points with the hand-written sounds, 4 with the misread ones. The ranges overlap. So the gain doesn't depend on exact matches.

Two limits. The misread style is not fully independent of the rules, since 59% of those names match a spelling too. And a sound can be close to a rule without matching it. Only recordings of people settle this.

The rules are general letter rules for pinyin, with no list per name. They were frozen with a hash before any test clip was made.

## Size of the lexicon

| Points in the lexicon | Names right, all | Names right, if in the lexicon | Names right, first 40 | Wrong points |
| --- | --- | --- | --- | --- |
| 40 | 51.8% | 91.0% | 91.0% | 9 |
| 120 | 72.2% | 87.3% | 89.9% | 22 |
| 361 | 85.9% | 85.9% | 88.8% | 15 |

A longer list has more look-alikes, and costs a little: names in the list go from 91.0% to 85.9%. A shorter list can't write the points it lacks, so over everything said it does far worse. Wrong points don't grow steadily with the list. When a spoken point is missing from the list, its nearest neighbour can be written instead.

## Language model weights

![WER for each alpha and beta](p11_asr/outputs/lm_grid.png)

81 pairs were tried on one hour of dev-clean. The choice, alpha 0.75 and beta -0.5, was frozen.

![Names against ordinary WER, on dev](p11_asr/outputs/tradeoff.png)

## Models trained here

Scored on a **1-hour subset of test-clean**, greedy, no language model. Don't set these beside the full test-clean figures above.

| Model | Trained weights | WER (95% range) | CER |
| --- | --- | --- | --- |
| head-wav2vec2 | 2,808,989 | 26.6% (25% to 28%) | 7.5% |
| head-hubert | 2,808,989 | 24.7% (23% to 26%) | 7.1% |
| head-wavlm | 2,808,989 | 23.5% (22% to 25%) | 6.8% |
| scratch | 4,996,605 | 82.9% (81% to 84%) | 35.3% |

Both targets in the spec were missed. The best frozen encoder, WavLM, gets 23.5%, and the target was under 15%. The network trained from nothing gets 82.9%, and the target was under 30%.

The useful comparison is between the two. With the same 5 hours of labels, starting from a pretrained encoder takes WER from 82.9% to between 23.5% and 26.6%. The ranges of HuBERT and WavLM overlap, and each model was trained once, so this table does not say which of those two is better.

Published figures, not reproduced here: wav2vec 2.0 BASE, fully fine-tuned on 10 hours with a GPU, 11.1% on test-clean without a language model. SUPERB, frozen encoders with 100 hours of labels: 6.43% for wav2vec 2.0 and 6.42% for HuBERT.

What was planned and cut, because the shared computer was short of memory and this project ran only one or two jobs at a time:

- Training on 10 hours. We used 5 (5.2 hours, 24 speakers).
- The pair of runs with and without SpecAugment. So nothing here shows what SpecAugment is worth.

How much each head listens to each layer:

| Encoder | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wav2vec2 | 6% | 6% | 7% | 7% | 7% | 8% | 9% | 10% | 10% | 10% | 7% | 7% | 7% |
| hubert | 6% | 6% | 6% | 6% | 6% | 6% | 7% | 9% | 10% | 11% | 10% | 9% | 7% |
| wavlm | 6% | 6% | 7% | 7% | 6% | 6% | 7% | 8% | 9% | 10% | 10% | 9% | 8% |

All three heads lean towards the upper half, but not the very top. wav2vec 2.0 listens most to layers 6 to 9, HuBERT and WavLM to layers 7 to 11. The lean is mild: every layer gets between 6% and 11%, and equal weights would be 8% each. A weight is a hint and not a proof, because neighbouring layers are alike and can stand in for each other.

## Seven mistakes, on purpose

| Fault | Symptom | Measured | Without | With |
| --- | --- | --- | --- | --- |
| split-hotwords | ordinary words turn into syllables of point names | WER | 0.231 | 0.769 |
| boost-too-high | points appear that nobody said | points nobody said | 0.000 | 21.000 |
| unknown-words | a name costs so much that another word wins | log10 probability of 'NEEDLED QI MEN' | -11.295 | -13.147 |
| no-normalizer | commas and capitals count as errors | WER | 0.000 | 1.000 |
| wrong-blank | words fall apart into letters | WER | 0.041 | 2.607 |
| leak | the score improves, and means nothing | WER | 0.364 | 0.337 |
| unscaled-audio | quiet recordings lose words | WER | 0.049 | 0.193 |

`leak` is the one that looks like success. It puts the test sentences in a throwaway boost list that is never saved as a setting.

## Speed

| Stage, 1 thread | Real-time factor | Median ms | 95th percentile ms |
| --- | --- | --- | --- |
| network | 0.447 | 2165 | 14828 |
| greedy | 0.000 | 0 | 1 |
| beam | 0.002 | 7 | 94 |
| lm | 0.002 | 6 | 70 |
| hotwords | 0.014 | 29 | 951 |
| safe | 0.004 | 10 | 213 |
| our-lm | 0.015 | 65 | 637 |
| phrase | 0.033 | 105 | 1099 |
| lexicon-lm | 0.002 | 6 | 66 |
| both | 0.023 | 98 | 941 |
| sounds | 0.036 | 100 | 1022 |

One CPU thread, 97 seconds of dev-clean, three passes. The computer was not fully quiet: other jobs kept the shared cores 46 to 62% busy. Read these as rough.

The network takes about 0.45 seconds per second of audio, and every decoder is small beside it. Our beam is plain Python and is several times slower than the library's. The headline mode is the slowest, at about 0.04 seconds per second of audio. Together that is about half of real time, for clips that are already finished. Nothing here streams.

## What this does not show

- How it does with a real clinician in a real room. `recording_script.md` holds the lines to read. `./vl -m p11_asr owner --owner-dir <folder>` scores them. That row is **not recorded yet**.
- How it does with accents, noise or a phone line.
- Anything about another dictation product.
- Practice styles: point names are read in full, one by one, in short sentences.
