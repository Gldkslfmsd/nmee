# Verification rules: results

## How long writing the rules took

An estimate, en→cs earnings, annotator dm, 2027-01-01. The editor did not measure time yet; since then, it saves the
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
