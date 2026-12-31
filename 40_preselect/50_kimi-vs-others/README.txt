Kimi vs. other LLMs as the preselection model, on the segments that people annotated in October.

A. pl, lb: segments that Kimi flagged. Precision, GLM vs. Kimi.
B. cs-random: 100 random en-cs segments. Do the LLMs detect harm better than chance? Any LLM.

## A. pl, lb: GLM vs. Kimi

        annotated                                            annotators    GLM
pl      en-pl, 25 documents (1947 segments)                  2             to be run: ./20_run.sh pl
        the most reliable annotations
lb      lb-en, lb-fr, lb-de: the first 170 minutes of        1             done in October: ../out-lb
        Chamber_14_12_2022b (1405 segments)

1. ./20_run.sh pl                   only pl: GLM on input.pl.jsonl (only the annotated documents)
                                    out/GLM_pl.jsonl, out/models.log = the model behind the alias
                                    optional: ./20_run.sh pl Kimi, to see how much Kimi agrees with itself
2. python3 40_analyze.py pl|lb      first results, with the October verdicts
3. python3 30_make_campaign.py pl|lb
                                    what nobody has judged yet, plus 20 controls:
                                    out/earnings-glm-pl.json, out/luxparl-glm-lb.json
4. pearmut add out/<campaign>.json, annotate, save the export as annotations/<campaign>.jsonl
5. python3 40_analyze.py pl|lb      final results; with --any, harmful = marked by at least one annotator

All outputs stay in out/ here, the previous runs in ../out/ and ../out-lb/ are only read.
Don't run 20_run.sh and 30_make_campaign.py again after step 4: the campaign belongs to that output.

lb: what to be careful about
- One annotator and one document. The intervals are from 5-minute blocks of it, so they don't show how much
  other documents would differ.
- German: the October campaign showed at most two translations of a segment, so only 32 of the 86 German
  translations flagged by Kimi were judged, mostly those where English or French had no flag. The new campaign
  has the rest, too. Until then, rely on lb-en and lb-fr.
- GLM ran in October. The model behind the alias may be another one than in the pl run.

lb: results with the October verdicts (31 Dec 2026). The precision of GLM is probably too high, because nobody
has judged what only GLM flagged.

          precision Kimi    precision GLM     confirmed errors of Kimi that GLM finds
lb-en     70/92 = 76 %      47/57 = 82 %      47/70 = 67 %
lb-fr     56/84 = 67 %      35/49 = 71 %      35/56 = 62 %
lb-de     26/32 = 81 %      17/18 = 94 %      17/26 = 65 %

## B. cs-random: do the LLMs detect harm better than chance?

The segments of 60_annotations/early-experiments/04_annotate-all: chosen at random, all annotated by one person,
9 of 100 translations are harmful. No LLM preselected them, so they show also what the LLMs miss.

   ./21_run_all_cs-random.py        all steps at once, for all models that the API offers (--list: show them)
or
1. ./20_run.sh cs-random            GLM and gpt-oss-120B on input.cs-random.jsonl: the whole
                                    requests of October with these segments (105 requests, 2562 segments)
                                    other models: ./20_run.sh cs-random <model...>
   optional: python3 31_make_campaign_cs-random.py
                                    300 more random segments from the same requests, for more reliable results:
                                    bash 32_run_pearmut.sh   installs Pearmut into pearmut-venv/ and runs the campaign;
                                    the audio must be in ../../50_to-pearmut/data/assets/earnings-25
                                    then: cp out/pearmut/data/annotations/random-cs-2.jsonl annotations/
   annotations/random-cs-1.claude-opus.not-blind.jsonl
                                    the 100 of October judged by Claude in the same way, but it knew which 9 are
                                    harmful, so it is no evidence of how well Claude finds them
   annotations/random-cs-1.claude-opus.blind.jsonl
                                    the same 100, by a fresh Claude Opus 5.6 agent that saw only the guidelines, the
                                    gold transcript and the translation. This one is a fair test.
   annotations/random-cs-2.claude-opus.jsonl
                                    the same 300 segments judged by Claude Opus 5.6 in Claude Code, 31 Dec 2026,
                                    from the guidelines, the gold transcript and the translation, without audio.
                                    It had seen the 9 harmful translations of the first 100 before.
                                    Not used by 41_analyze_cs-random.py. Annotate first, then look at it.
2. python3 41_analyze_cs-random.py  recall, precision, false alarms, Fisher's exact test, Holm correction

Kimi and Gemma4 are from the October runs (31 Dec 2026):

          found harm          precision    false alarms    p
Kimi      4/9 = 44 % (19-73)  4/8 = 50 %   4/90 = 4 %      0.002    better than chance
Gemma4    2/9 = 22 % (6-55)   2/8 = 25 %   6/91 = 7 %      0.15     not proven

- "Better than chance" is a weak claim: Kimi still misses about half of the harm.
- 9 harmful translations are too few to compare the models with each other. Kimi found 4 and missed 5, so even a
  model that finds none, or all, does not differ significantly from Kimi (McNemar p = 0.12 and 0.06).

Conclusions for people: RESULTS.md

cs-random: results on 31 Dec 2026, 274 segments (the 100 of October and 174 of random-cs-2: 13 of its 23 pages),
29 harmful translations. Not all models had finished.

                 found harm       precision
Kimi             11/29 = 38 %     11/22 = 50 %
kimi-k3.1-pro    13/29 = 45 %     13/26 = 50 %
glm-5            11/29 = 38 %     11/23 = 48 %
gpt-oss-120B     11/29 = 38 %     11/25 = 44 %
glm-5.4           9/29 = 31 %      9/23 = 39 %
glm-5.3-flash     8/29 = 28 %      8/18 = 44 %
Gemma4            6/29 = 21 %      6/18 = 33 %
Claude Opus 5.6  10/29 = 34 %     10/22 = 45 %     as an annotator, not with the preselection prompt

All are better than chance (p < 0.05 with Holm for the seven LLMs), none is proven better or worse than Kimi.
glm-5 or kimi-k3.1-pro together: 16/29 = 55 %, precision 16/32 = 50 % (the best pair, chosen on the same data).
All seven LLMs together miss 11 of the 29.

Agreement of Kimi of October (alias "kimi", probably Kimi K3) with kimi-k3.1-pro, segment flagged or not, 2544
segments of 81 documents: canary_cs kappa 0.72 (0.66-0.77), canary_asr 0.81 (0.74-0.88). Two models, so it
isn't the consistency of Kimi with itself.
