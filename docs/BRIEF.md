# Customer brief: P11 Real ASR (Pointscribe)

From `learning/research_notes/project-customer-briefs.md`, written 22 Dec 2026 around the user's pick. Page: https://claude.ai/artifact/QxpTtjo35z6ZncwyL9KsLu

**Scope:** Fits the spec

**Customer:** Acupuncturists who chart by voice

**Their pain:** "Dragon garbles 'Tai Chong, Qi Men and He Gu'; I spend as long correcting as typing."

**Evidence:** Unsourced (model-written). Vault entry `niches/acupuncture-practices/intake-documentation/buy.md` in `~/Desktop/code/problem-discovery-index/problem-index/`.

## What changes in the build

- Build a lexicon of acupuncture point names: pinyin (Tai Chong, He Gu, Qi Men) and codes (LR3, LI4).
- Feed it to the KenLM fusion step and to pyctcdecode's hotword boosting, which is already installed in the venv.
- Test set: charting sentences spoken by you, plus TTS voices.
- A partial `p11_asr` from 9 Nov exists, unreviewed. Whether to reuse it is your call.

## The demo you show

Decode the same sentence four ways (greedy, beam, beam + LM, beam + LM + hotwords) and mark each point name right or wrong.

## The number that answers the pain

Point-name recall, plus overall WER to show boosting doesn't break ordinary words.

## Interview line

> General WER hides the words a specialist cares about, so I report recall on the point names on its own and show what hotword boosting buys and what it costs.

## Before saying it in public

- Dragon failing on these terms is an unsourced vault claim. Don't say you tested against Dragon.
- TTS test audio is easier than real clinicians, so say which is which.
