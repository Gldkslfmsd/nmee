Kimi vs. other LLMs as the preselection model, on the segments that people annotated in October.
So far the only other LLM is GLM.

        annotated                                            annotators    GLM
pl      en-pl, 25 documents (1947 segments)                  2             to be run: ./20_run.sh
        the most reliable annotations
lb      lb-en, lb-fr, lb-de: the first 170 minutes of        1             done in October: ../out-lb
        Chamber_14_12_2022b (1405 segments)

1. ./20_run.sh                      only pl: GLM on input.pl.jsonl (only the annotated documents)
                                    out/GLM_pl.jsonl, out/models.log = the model behind the alias
                                    optional: ./20_run.sh Kimi, to see how much Kimi agrees with itself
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
