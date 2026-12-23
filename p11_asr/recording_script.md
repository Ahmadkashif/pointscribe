# Recording script

Reading this turns the synthetic-voice headline into a human one. It takes about 15 minutes.

1. Use any phone or laptop microphone, in a normal room.
2. Read each line of `sentences_test.txt` once, at your usual pace. Skip the brackets and codes:
   `needled [LR3|Tai Chong]` is read "needled Tai Chong". `[LR3|code]` is read "liver three".
   `./vl -m p11_asr owner --script` prints the lines ready to read.
3. Save one WAV file per line, named by line number from 000: `000.wav`, `001.wav`. Any sample rate works.
4. Say the names the way you would at work. Don't copy the synthetic voices.
5. Run `./vl -m p11_asr owner --owner-dir /path/to/your/files`.

The recordings stay on your computer. Nothing is copied into this repo or the deck. Only the scores are saved.
Part of the script is fine: missing lines are left out, and the count is printed.
