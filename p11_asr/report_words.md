# Pointscribe: results

Every table here is built from a saved run by `./vl -m p11_asr report`. The deck explains the ideas. This file holds the numbers.

**Read this first.** Every point name was said by a synthetic voice (Kokoro). No human has been recorded yet. The sentences are invented. No other dictation product was tested.

## The results card

150 invented charting sentences, each read by two synthetic voices, hold 334 spoken point names. All 361 points are in the lexicon. The test was scored once, after every setting was frozen on dev. WER is on all 2,620 clips of LibriSpeech test-clean, which are human readers.

{card}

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

{dev_choice}

The 0.12 gap on dev did not repeat. On test-clean our beam is 0.04 points *better* than the library's. So it looks like noise from one hour of audio, and not a defect. The likely source of the small differences is that the two decoders prune differently. We didn't chase it.

## Every mode on the test, including the ones that lost

{every_mode}

{details}

*Codes* are spoken like "LI four". There are only 16 in the test, so that column is weak evidence. *Names in a dev sentence* also appear in the sentences used for tuning. *Names not in one* do not.

## Is the headline marking its own homework?

The voices read every sentence twice. In one version the names are said with sounds written by hand. In the other, an English voice misreads the pinyin from the page, and nobody here chose the sounds.

{styles}

**Part of the headline is the rules agreeing with their author.** On test, the headline mode falls from 85.9% to 74.3% when the names are misread, and its net falls further, from 80.5% to 65.9%. That drop of 12 to 15 points is the size of the effect we can see.

Most of the gain stays. On the misread names the library's beam gets 5.4%, and the headline mode still adds 69 points.

Every other mode moves the opposite way. Misread names are easier for them, because an English voice reading "Tai Chong" is closer to what an English recognizer expects.

How many spoken names sound exactly like one of the rules' spellings read aloud:

{circularity}

The cleaner test is to split the names by that match. This split was added after the test was scored. No setting depends on it.

{match_split}

Names that match a spelling exactly do slightly better: 5 points with the hand-written sounds, 4 with the misread ones. The ranges overlap. So the gain doesn't depend on exact matches.

Two limits. The misread style is not fully independent of the rules, since 59% of those names match a spelling too. And a sound can be close to a rule without matching it. Only recordings of people settle this.

The rules are general letter rules for pinyin, with no list per name. They were frozen with a hash before any test clip was made.

## Size of the lexicon

{sizes}

A longer list has more look-alikes, and costs a little: names in the list go from 91.0% to 85.9%. A shorter list can't write the points it lacks, so over everything said it does far worse. Wrong points don't grow steadily with the list. When a spoken point is missing from the list, its nearest neighbour can be written instead.

## Language model weights

![WER for each alpha and beta](p11_asr/outputs/lm_grid.png)

81 pairs were tried on one hour of dev-clean. The choice, alpha 0.75 and beta -0.5, was frozen.

![Names against ordinary WER, on dev](p11_asr/outputs/tradeoff.png)

## Models trained here

Scored on a **1-hour subset of test-clean**, greedy, no language model. Don't set these beside the full test-clean figures above.

{models}

Both targets in the spec were missed. The best frozen encoder, WavLM, gets 23.5%, and the target was under 15%. The network trained from nothing gets 82.9%, and the target was under 30%.

The useful comparison is between the two. With the same 5 hours of labels, starting from a pretrained encoder takes WER from 82.9% to between 23.5% and 26.6%. The ranges of HuBERT and WavLM overlap, and each model was trained once, so this table does not say which of those two is better.

Published figures, not reproduced here: wav2vec 2.0 BASE, fully fine-tuned on 10 hours with a GPU, 11.1% on test-clean without a language model. SUPERB, frozen encoders with 100 hours of labels: 6.43% for wav2vec 2.0 and 6.42% for HuBERT.

What was planned and cut, because the shared computer was short of memory and this project ran only one or two jobs at a time:

- Training on 10 hours. We used 5 (5.2 hours, 24 speakers).
- The pair of runs with and without SpecAugment. So nothing here shows what SpecAugment is worth.

How much each head listens to each layer:

{layers}

All three heads lean towards the upper half, but not the very top. wav2vec 2.0 listens most to layers 6 to 9, HuBERT and WavLM to layers 7 to 11. The lean is mild: every layer gets between 6% and 11%, and equal weights would be 8% each. A weight is a hint and not a proof, because neighbouring layers are alike and can stand in for each other.

## Seven mistakes, on purpose

{faults}

`leak` is the one that looks like success. It puts the test sentences in a throwaway boost list that is never saved as a setting.

## Speed

{latency}

One CPU thread, 97 seconds of dev-clean, three passes. The computer was not fully quiet: other jobs kept the shared cores 46 to 62% busy. Read these as rough.

The network takes about 0.45 seconds per second of audio, and every decoder is small beside it. Our beam is plain Python and is several times slower than the library's. The headline mode is the slowest, at about 0.04 seconds per second of audio. Together that is about half of real time, for clips that are already finished. Nothing here streams.

## What this does not show

- How it does with a real clinician in a real room. `recording_script.md` holds the lines to read. `./vl -m p11_asr owner --owner-dir <folder>` scores them. That row is **not recorded yet**.
- How it does with accents, noise or a phone line.
- Anything about another dictation product.
- Practice styles: point names are read in full, one by one, in short sentences.
