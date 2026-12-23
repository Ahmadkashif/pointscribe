# Pointscribe

Voice charting that gets acupuncture point names right.

P11 of a 20-build voice AI portfolio: **Real ASR**. Written with Claude Code; `CLAUDE.md` holds the rules the agent follows.

**Customer:** Acupuncturists who chart by voice.

**The problem, in their words** (paraphrased from research notes): "Dragon garbles 'Tai Chong, Qi Men and He Gu'; I spend as long correcting as typing."

**Status:** Not started here. An unreviewed partial build from 9 Nov sits in `learning/voicelab/p11_asr`; ask the owner before reusing, moving or deleting it.

## Run it

From this folder, once it is built:

```
./vl -m p11_asr demo
./vl -m pytest p11_asr -q
```

`./vl` runs the shared environment of the study-track workspace on 8 of the 16 cores at low priority. Outside that workspace, use any Python 3.12 environment with numpy, scipy, torch (CPU) and the packages in `requirements-extra.txt`.

## Read more

- `docs/BRIEF.md`: the customer brief: what changes, the demo, the number, what not to claim.
- `docs/SPEC.md`: the full project spec from the roadmap.
- Deck: `../../study-track/tours/p11.html`
- `CLAUDE.md`: the rules the building agent follows.

## Licence

Code and docs: MIT (see `LICENSE`). Third-party data and anything derived from it keep their own licences, listed in `NOTICE.md`.

## Contributing

Commits and pull requests follow `~/Desktop/code/GITHUB-WORKFLOW.md`. Read it before any git or GitHub command.
