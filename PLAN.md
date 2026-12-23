# PLAN: P11 Real ASR (Pointscribe)

Status: approved on 23 Dec 2026. The answers to the questions are at the end of section k. Numbers marked "checked" come from throwaway checks on 23 Dec 2026. They show what is feasible and are not results. All other numbers are estimates.

## a. Scope

**From the spec**

- Greedy decoding that matches Hugging Face exactly, prefix beam search, language model (LM) fusion with KenLM, and an alpha and beta grid with a heat map.
- A small CTC model trained from scratch on LibriSpeech, with SpecAugment on and off.
- wav2vec 2.0, HuBERT and WavLM compared on the same 10 hours of labels.
- A generic `eval/` harness, and a one-page results card with three annotated errors.

**From the customer brief (wins over the spec)**

- A lexicon of acupuncture points: pinyin names and codes.
- The lexicon goes into the LM step and into hotword boosting.
- The demo decodes one sentence four ways: greedy, beam, beam + LM, beam + LM + hotwords. Each point name is marked right or wrong.
- Headline: point-name recall with an interval, and word error rate (WER) on LibriSpeech test-clean next to it.

**What the checks say**

| Question | Checked |
|---|---|
| Does the big LM know the names? | It has 200,003 words. TAI, CHONG, HE, GU, MEN, ZU, SAN and LI are in. **QI, GUAN, XIN, JIAN and ZHONG are out**, and so is ACUPUNCTURE |
| What does an unknown word cost? | On a made-up score table spelling "TAI CHONG AND QI MEN", beam + LM wrote "TAI CHONG AND **I** MEN" |
| How does pyctcdecode treat "HE GU" as a hotword? | **It splits it into HE and GU and boosts each word alone** (`HotwordScorer.build_scorer`) |
| What does that do? | At the default weight of 10, on soft made-up scores, "HE SAID THE SUN WAS HOT" became "HE HE HE HE HE..." |
| Can we make English TTS? | Partly. P5 downloaded only three Spanish voices. The installed espeak library gives English phonemes that Kokoro accepts, but reads "Qi Men" as "kai men" |
| Speed of a base-size encoder, one thread, busy machine | 1.1 s for 5 s of audio, 3.5 s for 10 s |

Three things follow:

1. **An LM alone may make point names worse.** The build measures this.
2. **Name-by-name hotwords can damage ordinary words**, because many syllables are also English words: HE, SAN, MEN, DU. The test-clean WER is there to catch this.
3. We need our own **phrase boost**, which pays only when the whole name is spelled out. It is compared with the pyctcdecode version.

**Not reused:** the 9 Nov partial build in `learning/voicelab/p11_asr`. It will not be read, imported, moved or deleted.

**Out of scope:** LJSpeech (2.6 GB; overfitting one LibriSpeech batch does the smoke test), BPE, RNN-T, a streaming Conformer, and any comparison with Dragon.

## b. Files and modules

All under `p11_asr/`.

| File | Role |
|---|---|
| `__init__.py`, `__main__.py`, `commands.py` | Constants; the argparse CLI |
| `eval/normalize.py`, `eval/wer.py`, `eval/timer.py`, `eval/dump.py` | **Generic.** Text normalizer, WER and CER with intervals, real-time factor, per-utterance error dump |
| `librispeech.py` | Reads flac and transcripts with soundfile; subsets by seed |
| `posteriors.py` | Runs a pretrained model once and saves its frame scores |
| `decoders.py` | Greedy, beam, LM and hotwords. Extends P8 |
| `fusion.py` | A word LM on P8's `scorer` hook, plus the phrase boost |
| `lexicon.py`, `lexicon.csv` | Points: code, pinyin, spoken forms, phonemes |
| `lexicon_lm.py` | Writes a new ARPA file: the big LM plus the point names |
| `points.py` | Finds point names and codes in text; recall, wrong points, false alarms |
| `sentences_dev.txt`, `sentences_test.txt` | Invented charting sentences, with point labels |
| `speak.py` | Kokoro sentences at 16 kHz |
| `recording_script.md`, `owner.py` | What to read aloud, and the `--owner-dir` loader |
| `tune.py` | The grids for alpha, beta and boost weight |
| `features.py`, `heads.py` | Saved encoder features; the small CTC heads trained on them |
| `train_ctc.py`, `finetune_ssl.py` | The from-scratch model; the full fine-tune script |
| `faults.py`, `plots.py`, `report.py`, `demo.py`, `deck_data.py` | As in P8 |
| `tests/`, `outputs/` | Tests; captured stdout, JSON and plots |

**Imports, all read-only**

- P8: `ctc.py` (loss, collapse, label times) and `decoders.py` (`greedy`, `prefix_beam` with its `scorer` hook).
- P5: the Kokoro engine in `voice.py`. Its `say` returns 8 kHz phone audio, so P11 has its own short `say` at 16 kHz.
- P2: the mel filterbank, for the from-scratch model.

**`eval/` stays generic.** It imports nothing from the rest of `p11_asr`, and a test checks that. It takes lists of reference and output text. Point names live in `points.py`.

## c. CLI

Run as `./vl -m p11_asr <subcommand>`. Random commands take `--seed`.

| Subcommand | Does | Main flags |
|---|---|---|
| `demo` | One sentence, decoded four ways, with sound | `--sentence --voice --boost --no-play --no-pause` |
| `fetch` | Downloads at pinned revisions, sizes shown first | `--only --dry-run` |
| `transcribe` | Any WAV file | `file.wav --mode --alpha --beta --boost` |
| `parity` | Our greedy against `batch_decode` | `--count 200` |
| `tune` | The alpha and beta grid, then the boost weight | `--alpha --beta --boost --beam` |
| `score` | Test-clean, or the charting sentences | `--set clean\|charting\|owner --mode --owner-dir` |
| `lexicon` | Shows the points, clashes and unknown words | `--size 40\|120\|361` |
| `speak` | Renders the charting sentences | `--voices --speed --style` |
| `features`, `heads` | Save encoder features; train a CTC head | `--encoder --hours --layers --threads` |
| `train` | The from-scratch model | `--hours --minutes --specaugment --overfit-one` |
| `finetune` | The full script, meant for a GPU | `--encoder --hours --steps --smoke` |
| `latency` | Real-time factor per stage | `--threads --repeats` |
| `faults`, `report`, `deck-data`, `all` | Rebuild outputs | `--only` |

**Fault injections (`--inject`)**

| Fault | What it shows |
|---|---|
| `split-hotwords` | HE and GU boosted alone: ordinary sentences fill with HE |
| `boost-too-high` | Points appear that nobody said |
| `unknown-words` | QI costs so much that the LM writes something else |
| `no-normalizer` | WER goes up from commas and case alone |
| `wrong-blank` | The word separator is taken for the blank |
| `leak` | Test sentences inside the LM: scores look better |
| `unscaled-audio` | Loudness normalization skipped before the encoder |

## d. Data and downloads

| Set | Use | Licence |
|---|---|---|
| LibriSpeech dev-clean, present: 2,703 utterances, 5.4 h, 40 speakers | Tuning alpha and beta. Read-only | CC BY 4.0 |
| LibriSpeech test-clean, present: 2,620 utterances, 5.4 h, 40 speakers | Test. Read-only | CC BY 4.0 |
| 3-gram LMs, 1e-7 and 3e-7, present | Fusion | Public domain, OpenSLR 11 |
| Charting sentences, written for this build | Point-name recall | MIT, ours |

**Downloads: about 2.1 GB, into `data/p11_models` and `data/p11_librispeech`**

| What | Size | Revision |
|---|---|---|
| `facebook/wav2vec2-base-960h` | 378 MB | `22aad52d435e` |
| `facebook/wav2vec2-base` | 380 MB | `0b5b8e868dd8` |
| `facebook/hubert-base-ls960` | 378 MB | `dba3bb02fda4` |
| `microsoft/wavlm-base` | 378 MB | `efa81aae7ff7` |
| `librispeech_finetuning.tgz`, from Libri-light | 598 MB | SHA-256 recorded on download |
| Eight to ten English Kokoro voices | About 5 MB | `1939ad2a8e41`, the same as P5 |

- Only the listed weight files are fetched, with `cache_dir` set. `~/.cache` is never touched.
- `wavlm-base` is chosen over `wavlm-base-plus` because it was pretrained on the same 960 hours as the other two. Plus used 94,000 hours. The WavLM model card has no licence field, so I will read its linked licence before the fetch. Weights are never committed.

**Training set: the Libri-light 10-hour set.** It is the set used by the wav2vec 2.0 paper, so the published figure is a like-for-like reference. It comes from LibriSpeech's training speakers. The build checks that no speaker is shared with dev-clean or test-clean, and stops if one is. It also holds a 1-hour subset, which we use for quick experiments.

**No packages to install.** `pyctcdecode`, `kenlm`, `jiwer`, `transformers`, `openai-whisper` (for its text normalizer) and `espeakng-loader` are present. `datasets` is not needed.

## e. The lexicon, and how it reaches the LM

**The lexicon.** All 361 standard points, by code and pinyin. I will write it out, then check it against two public lists. Codes are said as words, "liver three", and written as LR3. Some names are shared: without tones, "Tong Gu" is both KI20 and BL66. These count as right by name, and the lexicon marks them as needing the code.

**Four ways in, all compared**

| Mode | How it works |
|---|---|
| Hotwords, as pyctcdecode does it | Every syllable is boosted on its own |
| Hotwords, safe list | The same, minus syllables that are common English words |
| Phrase boost, ours | Uses P8's `scorer` hook. The bonus grows as the name is spelled and is taken back if the name isn't finished |
| Lexicon LM | A new ARPA file, written in Python |

**The lexicon LM without `lmplz`.** The `kenlm` package can query models but not build them, so `lexicon_lm.py` edits the ARPA text:

1. Add the missing syllables as single words, with a small share of the probability.
2. Add word pairs and triples from the names, such as TAI to CHONG. A share `lambda` of each context goes to the lexicon, and the old entries shrink to make room.
3. Load the file with KenLM and check that the probabilities after sample contexts still add up to about 1.

It is built from the names only, never from sentences.

**The leak rule**

- The test sentences are written first, committed, and their hash is stored. A test fails if they change.
- No test sentence, or any run of four words from one outside a point name, may appear in the dev sentences, the lexicon or the lexicon LM. A test checks this.
- Alpha and beta come from dev-clean. The boost weight and `lambda` come from the dev sentences, with different voices.
- The test sets are scored once with frozen settings.

## f. The charting test

| | Dev | Test |
|---|---|---|
| Sentences | 80 | 150 |
| Voices | 3 | 6, none shared with dev |
| Clips | 160 | 300 |
| Point mentions, by name or code | About 180 | About 350 |

- About a third of the test points never appear in a dev sentence. Results are split by that.
- 20 test sentences have no point, but contain words such as "he", "men" and "san". They catch false alarms.
- 10 test mentions are of extra points left out of the lexicon. They show the limit of a word list.
- **Pronunciation.** The common words come from espeak. Point syllables are written by hand as an English-speaking practitioner might say them: "tie chong", "huh goo", "chee mun". A second style uses espeak's own misreadings, as a stress test.

**What is measured**

| Number | Meaning |
|---|---|
| **Point-name recall** | Spoken points written correctly: exact pinyin, spaces ignored, or the right code. "Tie chong" is wrong |
| **Wrong point written** | A spoken point became a different real point. This is the dangerous one |
| False alarms | Points written that nobody said, per 1,000 words, on charting text and on test-clean |
| WER on test-clean | Same settings, all 2,620 utterances |
| WER on the charting sentences | Point words and ordinary words, separately |

Intervals redraw sentences for recall, because one sentence is read by two voices. They redraw speakers for test-clean.

**The headline table** has the four modes from the brief as rows, plus our phrase boost and the lexicon LM as named rows. Recall and test-clean WER sit side by side. If the tuned hotwords don't help, the table says so.

**All of this audio is TTS**, and it is labelled TTS wherever it appears. It is cleaner than a real treatment room. `recording_script.md` and `--owner-dir` are ready for the owner's own voice. Until then, that row says "not recorded yet".

## g. Models and CPU plan, fixed before the build

| Run | What | Compute, estimated |
|---|---|---|
| A. Real scores | `wav2vec2-base-960h` once over test-clean, 500 dev-clean utterances and the charting clips | 2 to 3 h, one thread, resumable |
| B. Decoding | All modes on saved scores. No network runs again | Minutes each |
| C. Encoder features | Three frozen encoders once over the 10 h, plus 1 h of dev and 1 h of test | 3 to 5 h per encoder, one thread, resumable |
| D. CTC heads | The same small BiLSTM head on each encoder: same seed, order and steps | 60 to 90 min each, one thread |
| E. From scratch | 5 to 7 million weights: two conv layers with stride 4, three BiGRU layers | About 17 min per pass over the 10 h, from a checked 2.8 s per batch of 8. 8 to 12 passes |
| F. SpecAugment on and off | The same model, two shorter runs | 60 min each |

**How the encoder comparison works**

1. On the 1-hour set, save all 13 layer outputs and train a head with a learned weight per layer. This is the SUPERB method. The weights also show which layers carry the phonetic information.
2. Freeze those weights, and save only the mixed features for the full 10 hours. All layers would need about 36 GB per encoder. The mix needs about 2.8 GB.
3. Train the head on the saved features.

This is a **frozen encoder with a trained head**, not a fine-tune, and it is always named that way. `finetune_ssl.py` is the full version for a GPU. Here it only runs a few smoke-test steps.

**Expected WER on test-clean, greedy**

| Model | My estimate | Published, not reproduced here |
|---|---|---|
| `wav2vec2-base-960h` | 3 to 4% | 3.4%, from the model card |
| Frozen encoder + head, 10 h | 12 to 25% | 11.1% for wav2vec 2.0 BASE, fully fine-tuned on this 10 h set, no LM (Table 9 of the paper) |
| | | 6.43% wav2vec 2.0, 6.42% HuBERT: frozen, with a larger head and 100 h (SUPERB) |
| From scratch, 10 h | 70 to 95% | None found at this size |

- Test-clean for runs C to F is a fixed 1-hour subset spread over all 40 speakers. Runs A and B use all of it.
- The from-scratch model will miss the spec's 30% target. That target assumed 100 hours of data and a GPU. The number is still useful: it is the "without pretraining" row beside the frozen encoders on the same 10 hours.

## h. Tests

| Criterion | Test | Risk |
|---|---|---|
| [V] Greedy equals `batch_decode` on 200 utterances | `test_decoders.py` | Low |
| [E] Beam + LM cuts WER by 10% or more against greedy | `test_results.py` | **Medium**: greedy is already near 3.4%. xfail if missed |
| [E] From scratch: WER < 30%, CER < 12% | `test_results.py` | **Will miss.** xfail with the reason |
| [E] Best encoder on 10 h: WER < 15%, no LM | `test_results.py` | **High**, because the encoder is frozen. xfail if missed |
| Our beam with no LM equals P8's beam | `test_decoders.py` | Low |
| Our LM fusion agrees with pyctcdecode on short examples | `test_fusion.py` | Medium: pruning differs |
| The phrase boost never pays for HE alone | `test_fusion.py` | Low |
| The lexicon LM adds up to about 1 and keeps old scores close | `test_lexicon_lm.py` | Medium |
| The leak rule | `test_leak.py` | Low |
| `eval/` imports nothing else; WER equals `jiwer`; WER can pass 100% | `test_eval.py` | Low |
| Every point in the lexicon is found in text by name and by code | `test_points.py` | Low |
| No training speaker in dev-clean or test-clean | `test_data.py` | Low |
| Every fault shows its symptom | `test_faults.py` | Low |

Tests that need models or data skip with a message when they are missing.

## i. The demo, about 4 minutes with sound

| Time | The user sees | The user hears |
|---|---|---|
| 0:00 | The chart line a practitioner wants, with three points in it | |
| 0:20 | The sentence, labelled TTS | "Needled Tai Chong, Qi Men and He Gu..." |
| 0:40 | Greedy: what the network heard, points marked right or wrong | |
| 1:10 | Beam, then beam + LM: what the LM fixed and what it broke | |
| 1:50 | Beam + LM + hotwords | |
| 2:20 | The cost: an ordinary sentence with the boost too high | "He said the men were..." |
| 2:50 | The phrase boost on the same two sentences | |
| 3:20 | The final chart line with codes: LR3, LR14, LI4 | |
| 3:40 | The scoreboard: recall beside test-clean WER | |

The sentence in the brief is used only in the demo. It isn't in the dev or test set.

## j. Deck outline

`tours/p11.html`, about 23 slides.

| # | Slide | Widget |
|---|---|---|
| 1 to 3 | Title "The words that matter are the rare ones"; watch it run; where it fits | |
| 4 | WER, and what it hides | Edit a sentence, see WER and recall |
| 5 | Normalizing text | Toggle each rule |
| 6 | From waveform to frame scores | Scrub real scores |
| 7 | Greedy, equal to Hugging Face on 200 utterances | |
| 8 | Beam search on real speech | Beam width |
| 9 | What an LM adds: alpha and beta | Two sliders on the heat map |
| 10 | The word the LM has never seen | Type a word |
| 11 | Writing an ARPA file by hand | |
| 12 | How hotwords work | Boost slider |
| 13 | HE is not HE GU: splitting names | Split or phrase |
| 14 | Four ways, one sentence, with audio | Pick a mode |
| 15 | Recall beside WER: the trade-off | Boost slider |
| 16 | Wrong point written | |
| 17 | Learning from scratch on 10 hours | SpecAugment on and off |
| 18 | Three ways to pretrain | |
| 19 | Which layers know the sounds | Encoder picker |
| 20 | Results card | Model and LM |
| 21 | Break it | |
| 22 | Files, and defend it aloud | Reveal questions |
| 23 | Quick check | Seven questions |

## k. Compute, risks, questions, build order

**Windows: up to 6, behind P10 in the line**

| Window | For |
|---|---|
| 1 | Latency. Needs a quiet machine, with the 3-minute wait first |
| 2 to 4 | Encoder features, if one thread falls behind |
| 5 | The from-scratch model, if it falls behind |
| 6 | Spare |

Everything else runs at one thread outside windows. At most four such processes run when the lock is free, and one when it isn't. Extra processes pause when another worker's window starts. Each job saves its progress, checks the lock before each step, and starts only with 3.5 GB of memory free. The big LM took 1.6 GB at peak in the check.

**Risks**

0. **Cut on 23 Dec, in the order written below.** The computer was short of memory, so this project ran only one or two jobs at a time. The SpecAugment on and off pair was not run, and the training set went from 10 hours to 5 (1,488 clips, 5.2 hours, the same 24 speakers, the 1-hour set inside it). The code for both is still there.
1. **Long runs.** Runs C to F come to roughly 20 to 30 hours on one thread, so 8 to 12 hours of waiting with several processes. If that is too long, I cut in this order: SpecAugment runs, then the 10-hour set to 5 hours, then WavLM.
2. TTS may say the names too clearly, or in one accent only. High recall here doesn't show high recall on real people.
3. My phonemes are an approximation. A practitioner who speaks Mandarin will sound different.
4. Hotwords may gain little over the lexicon LM, or the other way round. Both are reported.
5. The 361-point list has very similar names, such as Shen Men and Shi Men. Boosting may write the wrong one. A size sweep of 40, 120 and 361 shows this.

**Questions, as asked**

1. **Long training runs.** Runs D to F go past the 20-minute guide. OK to run them at one thread, resumable, as on P8? I suggest yes.
2. **Disk.** Saved features need about 8 to 9 GB on top of the 2.1 GB of downloads, and can be deleted after the PR. OK? 491 GB is free.
3. **Lexicon size.** I suggest all 361 points for the headline, because a short list makes the test easier. OK?
4. **Which row is the headline?** I suggest the brief's fourth mode, pyctcdecode hotwords, with our phrase boost named beside it, whichever wins. OK?
5. **Voices.** The English Kokoro voices go in `data/p11_models`, not in the shared `kokoro_onnx` folder. OK?

**Answers**

1. Long runs at one thread are fine, resumable. At most four when the lock is free, one when it isn't.
2. The saved features stay until the owner merges the PR. The README says where they are, and how to delete or rebuild them.
3. All 361 points, with the 40, 120 and 361 sweep. Names and codes only. No text is copied from a published list, and the two lists used for checking are named.
4. **The headline row is chosen on the dev sentences, then frozen.** The test set is scored once. Every row is reported, including the ones that lose.
5. The voices go in `data/p11_models`.
6. Every licence goes in `NOTICE.md` before the files are used.
7. Runs C to F are scored on a 1-hour subset of test-clean, and are always labelled that way.
8. No owner audio goes in the repo or the deck unless the owner says so.

**Build order**

1. `eval/`, `lexicon.csv`, and the test sentences with their hash. All committed before any tuning.
2. Downloads. Then greedy parity on 200 utterances.
3. Run A in the background. Meanwhile, decoders, fusion and the lexicon LM.
4. Tune on dev, freeze, then score test-clean and the charting sentences once.
5. Runs C to F in the background. Meanwhile, faults, demo and plots.
6. Latency in a window.
7. Report, README results card, `NOTICE.md`, deck. Then push, open the PR and send the finish report.

## Added during the build: the `sounds` mode

Not in the approved plan. Added after reading dev clips only, before any test clip was scored.

- Why: the network writes Zhong Fu as "jong foo". A boost on the pinyin spelling can't reward letters that the
  network never considered.
- What: a phrase boost on sounds-like spellings made by rule, then the proper name is written.
- First look on the 160 dev clips, default alpha and beta: 134 to 144 of 176 names right, against 21 for the phrase
  boost at weight 8. Wrong points rise from 2 to between 11 and 17, and false alarms from 0 to between 0 and 8.
- Risk to state beside the number: the same person wrote the spelling rules and the sounds that the TTS voices speak.
  Part of the gain may be the two agreeing with each other. The "misread" clips test this in part. Only human
  recordings can settle it.
- It competes for the headline under the same dev rule as every other mode.

## Changed during the build: how the headline is picked

The rule changed twice after dev results were seen. Both changes were made before any test clip was scored.

**First change: net recall.**

The rule is now net recall: names right, minus points written that nobody said, over names said. Modes and weights
that raise dev-clean WER by more than 0.1 points over the plain LM are still out. The first version of the code used
recall alone.

- When: after seeing dev results, before any test clip was rendered or scored.
- Why: on dev, the `sounds` mode at weight 13 gets 143 names right but writes 31 points that nobody said. At weight 3
  it gets 134 right and writes 11. In a chart, a wrong point that looks right is worse than a garbled one.
- Recall is still reported beside it for every mode.

**Second change: each mode is priced against its own decoder.** The limit of 0.1 points on dev-clean WER was measured
from the library decoder's plain LM row, 2.19%. The modes `phrase`, `both` and `sounds` run on our own beam, which
scores 2.31% with no boost. So 0.12 points of their "cost" was the gap between two decoders. Now each mode is
compared with the same decoder without a boost.

- What it changed: under the rule before this change, `lexicon-lm` was the headline on dev, with 4.5% of names right
  and 2.19% WER. Now it is `sounds` at weight 4, with 81.2% right, 75.6% net and 2.39% WER.
- Who decided: the builder found it only after the rule rejected the mode they expected to win. They asked the
  orchestrator, who chose this version.
- What the customer pays is the total: 0.20 points over the library's LM row on dev. The headline table shows that
  total on test, plus rows for `lexicon-lm`, for our beam with no boost, and for `sounds` at weight 1.
- Weight 4 against weight 1: 1.2 points of net recall on dev, about 2 names of 176. That doesn't show that 4 is better.
- Follow-up, not chased now: why our beam trails pyctcdecode by 0.12. Beam width explains about half: with 100
  readings instead of 32 it scores 2.25%. The two also prune and charge unknown words differently, which is untested.
- Found while testing, on a toy model: when a clip can end in a space, pyctcdecode charges the empty word after it as
  an unknown word, and keeps that charge for every reading with the same text. Our beam doesn't. This doesn't explain
  the gap, because it hurts the library and the library is ahead. How often it happens on real clips wasn't measured.

## Conditions on the `sounds` mode, set by the orchestrator

1. The spelling rules are frozen by hash in `sounds.py`, committed before any test clip was rendered. A test fails if
   one spelling changes. They are rules per pinyin start and end, with none written for a single point name.
2. The circularity is measured. In the hand-written style, 79 of 167 spoken test names (47%) sound exactly like an
   English voice reading one of the rule's spellings. In the misread style it is 99 of 167 (59%), leaving out the
   pinyin spelling. Every `sounds` result is split by style. If the hand-written style wins by a wide margin, the
   report says that the gain is mostly the rules agreeing with themselves.
3. Net recall subtracts wrong points and points nobody said, one each.
4. The caveat and the test-clean WER sit in the `sounds` row of the headline table.

## Training was stopped once and resumed

At 21:43 on 23 Dec 2026 the computer was critically low on memory, and both running jobs were ended.

- `scratch` had its last checkpoint at step 1500 of 2790. The steps after it were lost and are run again.
- `probe-wavlm` had its last checkpoint at step 200 of 600.
- `scratch` went on from step 1500 at 21:45. Before training again, the loaded checkpoint was scored on the dev clips.
  CER 38.5% and WER 86.3% matched the values saved before the stop, to every stored digit.
- A resumed run loads the weights, the optimizer state and the random state, and replays the batch order. It is built
  to give the same result as a run with no stop. That was not tested by running both.
- From here on, one job runs at a time. It starts only with its peak plus 3 GB free. Under 2 GB it saves and stops.
- Everything left was trained by 01:02 on 24 Dec, WavLM included. `probe-wavlm` matched its saved scores at step 200 too.
