# Lingua Libre CC0 word set

350 spoken words, 50 in each of seven languages (Arabic, English, Hebrew,
Mandarin, Polish, Thai, Vietnamese), recorded by Lingua Libre volunteers and
published on Wikimedia Commons under CC0 1.0
(https://creativecommons.org/publicdomain/zero/1.0/).

- `flac/<language>/`: 16-bit mono FLAC at the original sample rate (44.1, 48 or
  96 kHz); lossless, so the samples are those of the WAVs on Commons.
- `words.tsv`: one row per file, with the speaker's Commons name, the file's
  page on Commons, its licence, duration, sample rate and checksums:
  `sha1_commons` is that of the original WAV file on Commons, `sha256_samples`
  that of the decoded samples (16-bit little-endian).
- `textgrids/`: phone boundaries of one word, *hypothesis* (`eng_172791337`),
  aligned automatically; the starts and ends that were off (the stressed vowel,
  `aa`, and the end of the word) were corrected
  by hand. The release of the /p/ is part of the /p/, by convention, and the
  vowel starts where low-frequency energy begins. Used in
  an example in the paper.

The words were drawn with a fixed seed, taking speakers in turn. Speakers per
language differ a lot (English 50, Arabic 19, Polish 18, Hebrew 9, Vietnamese
6, Mandarin 5, Thai 1): the set is for comparing software on real recordings,
not for describing these languages. CC0 asks for no credit; we thank the
speakers, who are named in `words.tsv`.
