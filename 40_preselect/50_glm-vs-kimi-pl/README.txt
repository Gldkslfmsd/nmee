GLM vs. Kimi as the preselection model, en-pl (the most reliable annotations)

The Polish annotators judged what Kimi flagged in 25 documents (1947 segments). Here GLM processes the same
documents, so that we can compare it with Kimi on the same verdicts.

1. ./20_run.sh                    GLM on input.pl.jsonl (only the annotated documents)
                                  out/GLM_pl.jsonl, out/models.log = the model behind the alias
                                  optional: ./20_run.sh Kimi, to see how much Kimi agrees with itself
2. python3 40_analyze.py          first results, with the October verdicts
3. python3 30_make_campaign.py    out/earnings-glm-pl.json: what only GLM flagged, plus 20 controls
4. pearmut add out/earnings-glm-pl.json, annotate, save the export as annotations/earnings-glm-pl.jsonl
5. python3 40_analyze.py          final results; with --any, harmful = marked by at least one annotator

All outputs stay in out/ here, the previous runs in ../out/ are only read.
Don't run 20_run.sh and 30_make_campaign.py again after step 4: the campaign belongs to that output.
