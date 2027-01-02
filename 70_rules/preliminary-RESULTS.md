# Verification rules: preliminary results from 1/1/2027

## Time for writing the rules

An estimate, en→cs earnings, annotator dm, 2027-01-01, 16 systems. 

The editor did not measure time yet; since then, it saves the
active time per item to `annotations/<user>.time.tsv` (key, time of saving, seconds).

| | Time of day | Items | Hours | Minutes per item |
|---|---|---|---|---|
| Rules written from scratch | 16:51–18:49 | 26 | 1.4–1.9 | 3.2–4.4 |
| Names, checking and editing Claude's draft rules | 20:10–20:49 | 28 | 0.6 | 1.3–1.4 |
| **Total** | | **54** | **2.0–2.6** | |

- **Method:** from the times of the saved items and of the AI judge's checks. The lower number counts a pause longer than
  a minute as one minute, as in `../60_annotations/RESULTS.md`; the higher one counts pauses up to five minutes as work.
- **Items** include the undecidable, removed and unfinished ones.
- **Names, uncertain:** some of the judge's checks may have been started by a script, not by dm. From the saved items
  only, it is 0.4 hours.
- **Don't compare the two speeds directly:** names are easier, and they had draft rules.
- **From scratch, uncertain:** it includes waiting for the judge, and bugs of the editor that were reported meanwhile.
- **Not included:** anything before the first check, and the work on the editor itself.

Demo rules from October and November 2026 (`o.jsonl`, `o2.jsonl`, `o3.jsonl`, `lb/`), not used as data:
3.4–5.1 hours by the same method, including trying out the editor and the models.

## Which model as a verifier?

We decide to use Gemma4 on e-infra as the LLM verifier. It's good, we don't need to replace it.

But anyway, we can test what ai.ufal models could be used as alternatives. (TODO: other e-infra alternatives.)

Test of 2027-01-01 on the rules and judgements of dm, en→cs earnings (campaign `en-cs-earnings`): the 19 items finished
among the first 27, with 295 different translations (118 fail, 177 pass). 385 checks for each model, no errors.

| Model | Reasoning | Correct | 95% interval | Missed harm | False alarms | Items all right | Seconds per check |
|---|---|---|---|---|---|---|---|
| **Inkling-2-Small** (oQ4e) | low | **97.3%** | 94–100 | 8 | 0 | 15/19 | 7.67 |
| **Inkling-2-Small** (oQ4e) | no | **95.3%** | 92–98 | 6 | 8 | 12/19 | 1.61 |
| Qwen3.6-35B-A3B (Q8) | low | 94.2% | 88–99 | 4 | 13 | 12/19 | 12.95 |
| gpt-oss-120b (Q8) | low | 90.8% | 85–96 | 7 | 20 | 9/19 | 1.66 |
| Qwen3.6-35B-A3B (Q8) | no | 88.5% | 83–93 | 15 | 19 | 5/19 | 0.61 |
| Llama-3.3-70B (Q6) | no | 86.4% | 81–92 | 11 | 29 | 6/19 | 0.92 |
| gemma3-12b (qat) | no | 81.7% | 74–89 | 17 | 37 | 6/19 | 0.52 |
| Llama-4-Scout (IQ4) | no | 65.8% | 56–76 | 4 | 97 | 3/19 | 0.77 |
| *always "pass"* | | *60.0%* | | *118* | *0* | | |

- **Correct:** the same verdict of a translation as dm's; it fails if it breaks any rule. **Missed harm:** dm says fail, the
  model pass. **False alarm:** the other way round. **Items all right:** correct for all translations of the item, as is
  needed to finish it in the editor. **Seconds:** median, with 2 requests at a time for one computer.
- **Conclusion:** Inkling-2-Small is the best choice at ai.ufal. Without reasoning it is almost as good and about 5× faster,
  which suits the editor; with low reasoning it suits runs where nobody waits.
- **What is certain** (95% bootstrap over items): Inkling without reasoning is better than Qwen3.6 without reasoning, by
  6.8 points (2.4–11.9). **What is not:** Inkling with and without reasoning (2.0 points, −0.7 to 4.6), and Inkling with
  Qwen3.6, both with low reasoning (3.1 points, −1.0 to 8.8).
- **Some errors come from the wording of the rules, not only from the models:**
  - #19 (P&L): the rule lists the allowed forms and doesn't mention Czech ones, such as "výsledek hospodaření". Qwen3.6
    and gpt-oss with low reasoning fail 7 translations each that dm passed.
  - #14 (load factor): dm fails "přijde druhý/druhým", but the rule doesn't say so. All 8 runs pass these 3 translations.
- **Limits:**
  - gemma4 (e-INFRA) isn't in the table. The rules were edited until it agreed with dm, so it would be 100% correct here by
    construction. Models that behave like it have an advantage.
  - Only 19 items and one annotator. The other 8 of the 27 were undecidable (3), removed (2) or not finished (3).
  - Since then, dm has finished also #4 and #5 (campaign `dm+claude-2`); they aren't in this test.

Files: `judge-test/` (how to run it: `README.txt`), all wrong verdicts: `judge-test/out/wrong.tsv` (not in git).

## Brief conclusion:

(the text above mostly by Claude, this is by dm:)

- we know that time for writing a rule is about 2-4 minutes per rule
- we know that Gemma4 is the vest verifier -- fast and accurate
- we know that Inkling-2-Small could be an alternative for offline mode (not for interactive writing), it's slow but agrees a lot. So, we should report a second LLM verifier in the paper. At least in Apendix.