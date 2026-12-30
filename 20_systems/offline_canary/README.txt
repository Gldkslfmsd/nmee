Canary-v2:
==========
==========

run_canary.py
- it's self-documented
- Dominik installed it with python3.12 venv -- older didn't work
- then: 
    uv pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128 ; uv pip install -U nemo_toolkit['asr']
    - cu128 is requirement for úfal cluster, use whatever works elsewhere

Usage (example):
================

p3.12/bin/python3 run_canary.py earnings-25/testset-segmented/audio/*mp3 -s en -t de es ro pt hu uk -o outputs/earnings-25

- it writes outputs to -o dir

- input->output filenames:

 INPUT:  442982074_598.92_1199.00.mp3 
 OUTPUT: 442982074_598.92_1199.00.pt.jsonl  --> .pt. is the target language code, in this case Portuguese (the Canary-v2 one, which is European)
         442982074_598.92_1199.00.en.jsonl  --> .en. is the same language as the source (-s en), so canary-v2 is used as en ASR

Output format:
==============

- it is jsonl
- the same format for all systems. Mandatory fields: start, end, text. Simultaneous systems also have emission_time, offline systems (Canary) do not. Any other fields are extra, follow-up scripts must not rely on them.
- one line is one piece of output text, in the order in which it was emitted:
    - Canary (offline): one output segment. (It will be post-edited in the following step -- because the sentence segmentation and gaps between segments are inaccurate, and we need some min segment length).
    - simultaneous systems: the text that arrived in one update. It can be empty, or end in the middle of a word.
- "text" has to be joined with the previous lines WITHOUT a space. It starts with a space when it starts a new word:

    "".join(json.loads(line)["text"] for line in f)

- it looks like this (Canary, pretty-printed here, it's on one line in the file):

{
  "start": 48.0,   # in seconds from beginning of audio
  "end": 60.88,    # in seconds from beginning of audio
  "text": " Felhívjuk figyelmét arra, hogy ezek az előretekintő kijelentések a tizenkilencvenötös magántőke-peres peres reformtörvény biztonsági kikötő rendelkezései alá tartoznak, és az NTIC szeretné kihasználni a biztonsági kikötő védelmét ezekre a kijelentésekre.",
  "start_offset": 600,  # not mandatory
  "end_offset": 761,    # not mandatory
  "words": [  # not mandatory. Each word starts with a space, as in "text"
    {
      "word": " Felhívjuk",
      "start_offset": 600,
      "end_offset": 606,
      "start": 48.0, # in seconds from the beginning of audio
      "end": 48.480000000000004 # in seconds from the beginning of audio
    },
    ...

- a simultaneous system ("emission_time" is when the text was emitted, in seconds from beginning of audio; "start" is the previous emission time, "end" the current one). Not mandatory: "unconfirmed_text" is a text that can still change; "is_final" is the end of a segment in ../nemo, and the last line of the file in the other systems:

{"emission_time": 6.0, "start": 3.0, "end": 6.0, "text": ". Dobrý den, dámy a pánové, a víte", "unconfirmed_text": "", "is_final": false}
{"emission_time": 9.0, "start": 6.0, "end": 9.0, "text": "jte u třetího čtvrtletí", "unconfirmed_text": "", "is_final": false}


Known issue: wrong "words" (found 30 Dec 2026, NOT fixed on purpose)
====================================================================
- The segment text ("text", formerly "segment") is correct. Use it in new work, not "words".
- Duplicated words: "words" can also contain the first words of the next segment, so they are in both segments. When the text is made from "words", as in ../../30_segment-align, they are there twice:

    "... strategický a smysluplný. To nám To nám ..."

- Cause: segment times from Canary/NeMo sometimes overlap, and words_for_segment() in run_canary.py puts the words in the overlap into both segments.
- How often (outputs/earnings-25): 0.5 % of segments in English ASR, 5-9 % in the translations. IWSLT outputs were not checked.
- Missing words: rare. Two segments found in en, cs and fr:
    432573437_1193.96_1794.20.en.jsonl, line 18: no words
    438108546_22.84_617.24.cs.jsonl, line 63: 1 word of 22
- Not fixed, because the alignment, preselection and annotations were made from these outputs. Do not mix fixed and unfixed outputs.
- Consequence: offline Canary looks worse than it is, also in the annotations (Kimi campaign, 2026-10-13). In at least 1 Czech and 6 French confirmed items, the repetition is inside the span marked as harmful.


Other models/systems
====================
- to be done
- preferably, refactor run_canary.py, move common parts to modules (audio loading, cmdline options, loop over input/output...), create new entry point for another system family (e.g. whisper)
- or, create a new code that runs another systems separately, without re-using run_canary.py code, save outputs in whatever format, and then use a script to convert them to our jsonl format. Becuase our follow up scripts will use this format.
