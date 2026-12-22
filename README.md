# Pointscribe

Voice charting that gets acupuncture point names right.

P11 of the voice AI study track: **Real ASR**. Private repo.

**Customer:** Acupuncturists who chart by voice.

**Their pain:** "Dragon garbles 'Tai Chong, Qi Men and He Gu'; I spend as long correcting as typing."

**Status:** Not started here. An unreviewed partial build from 9 Nov sits in `learning/voicelab/p11_asr`; ask the user before reusing, moving or deleting it.

## Run it

From this folder, once it is built:

```
./vl -m p11_asr demo
./vl -m pytest p11_asr -q
```

`./vl` runs the shared voicelab environment on 8 of the 16 cores at low priority.

## Read more

- `docs/BRIEF.md`: the customer brief: what changes, the demo, the number, what not to claim.
- `docs/SPEC.md`: the full project spec from the roadmap.
- Deck: `../../study-track/tours/p11.html`
- `CLAUDE.md`: the rules the building agent follows.
