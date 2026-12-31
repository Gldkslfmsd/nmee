# Annotation results

As of 30 Dec 2026. Offline Canary (en→cs/fr/pl) and the LuxParl MT (lb→en/de/fr).

- Only the translations are evaluated. The verdicts on the ASR transcripts are left out, unless stated otherwise.
- The question is always: is the translation of the segment harmful or not? "Undecidable" counts as not harmful.
- Error bars are 95 % confidence intervals.
- Detailed reports: `./30_iaa.sh` and `./30_eval.sh`.
- How much confirmed harm there is for evaluating the systems, and by which condition: `../65_confirmed-harm/RESULTS.md`.

**Summary**

1. **Are the annotators reliable?** Polish moderately (kappa 0.45), Czech not enough (kappa 0.16–0.24, not proven better than chance). French is unknown.
2. **Is Kimi reliable for preselection?** Yes for finding candidates: people confirm 60–86 % of its flags. But it probably misses many errors.
3. **ASR vs. MT errors:** most harm comes from the translation (MT). ASR errors are confirmed less often, and are harder to decide.
4. **Annotation time:** 17.5 hours, about 40 seconds per segment in the main campaigns.

## 1. Are the annotators reliable?

| | Annotators | Translations | Agreement | Cohen's kappa | Better than chance? |
|---|---|---|---|---|---|
| en→pl | 2 people | 196 * | 91 % (86–94) | 0.45 (0.21–0.69) | yes, p < 0.001 |
| en→cs | dm / vh | 165 | 67 % (60–74) | 0.16 (−0.03–0.34) | not proven, p = 0.03 |
| | dm / mk | 79 | 71 % (60–80) | 0.17 (−0.11–0.46) | not proven, p = 0.10 |
| | mk / vh | 79 | 73 % (63–82) | 0.24 (−0.03–0.52) | not proven, p = 0.03 |
| lb→en | 1 person, twice (intra) | 52 | 81 % (68–89) | 0.54 (0.28–0.80) | yes, p < 0.001 |
| en→fr | 1 person | – | – | – | unknown |

\* Without the first page in Pearmut (15 segments, 11 translations rated by both), which the two annotators discussed together. It is left out only here, not in the precision of Kimi.

Conclusions:

- **Polish: moderate agreement.**
- **Czech: weak agreement**, probably a little better than chance, but not proven for any pair. The annotators mostly disagree between "harmful" and "undecidable", so the guidelines should say when to choose "undecidable".
- **Luxembourgish: moderate agreement of one person with themselves**, on one document. It doesn't show whether other people would agree.
- **French: unknown**, it needs a second annotator.

The p-values are from Fisher's exact test, one-sided. Three Czech pairs were tested, so the limit for the smallest p is 0.05 / 3 = 0.017 (Bonferroni/Holm). With the ASR transcripts added, all three pairs have p = 0.002–0.011, but the transcript and the translation of the same segment are not independent, and the kappa intervals (bootstrap over documents) still touch 0.

## 2. Is Kimi (LLM) reliable for preselection?

**Precision:** how many of the translations flagged by Kimi did people confirm as harmful?

| | Confirmed by all annotators / flagged | Precision | Confirmed by at least one |
|---|---|---|---|
| en→pl | 182 / 212 | 86 % (81–90) | 95 % |
| en→fr | 71 / 90 | 79 % (69–86) | 1 annotator |
| en→cs | 127 / 211 | 60 % (53–67) | 91 % |
| lb→de | 26 / 32 | 81 % (65–91) | 1 annotator |
| lb→en | 70 / 92 | 76 % (66–84) | 1 annotator |
| lb→fr | 56 / 84 | 67 % (56–76) | 1 annotator |

**Recall:** how many of the harmful translations does Kimi find? Only a small estimate, from random en→cs segments (`early-experiments/04_annotate-all`, 1 annotator, 99 segments processed by Kimi):

| | Flagged by Kimi | Not flagged |
|---|---|---|
| Harmful | 4 | 5 |
| Not harmful | 4 | 86 |

Kimi found 4 of 9, 44 % (19–73).

Conclusions:

- **The preselection works.** In random en→cs segments, only 9 % (5–16) of the translations were harmful; among those flagged by Kimi, 60 % (Fisher's test: p < 0.001).
- **Kimi probably misses many errors**, but the sample is too small to say how many. Kimi's flags alone don't give the overall rate of harmful errors.
- **Don't rank the languages.** The numbers of annotators differ. The low Czech precision comes mostly from their disagreement: 65 of the 84 unconfirmed translations were marked harmful by at least one of them. LuxParl is only one document, and its intervals overlap.
- Some confirmed errors in offline Canary come from duplicated words, a bug in our processing, see "Known issue" in `../20_systems/offline_canary/README.txt`.

## 3. ASR vs. MT errors

Is the translation wrong because of the translation itself (MT), or because the speech was misheard (ASR)? The source is Kimi's own label, people haven't checked it. Canary translates directly from the audio, so "ASR" means misheard speech, not a wrong transcript. LuxParl is not included.

**Precision:** confirmed by all annotators / flagged by Kimi

| | MT | ASR | Both |
|---|---|---|---|
| en→cs | 78 / 113 (69 %) | 22 / 54 (41 %) | 24 / 41 (59 %) |
| en→fr | 44 / 46 (96 %) | 13 / 30 (43 %) | 14 / 14 (100 %) |
| en→pl | 119 / 129 (92 %) | 28 / 41 (68 %) | 34 / 41 (83 %) |

Three more in Czech and one in Polish have an unknown source, all confirmed.

**"Undecidable":** share of all individual verdicts on these translations (with more annotators, each verdict counts)

| | MT | ASR | Both |
|---|---|---|---|
| en→cs | 28 / 252 (11 %) | 32 / 118 (27 %) | 17 / 86 (20 %) |
| en→fr | 2 / 46 (4 %) | 13 / 30 (43 %) | 0 / 14 (0 %) |
| en→pl | 5 / 258 (2 %) | 5 / 82 (6 %) | 4 / 82 (5 %) |
| all | 35 / 556 (6 %) | 50 / 230 (22 %) | 21 / 182 (12 %) |

Conclusions:

- **Most harm comes from the translation.** Of the confirmed errors, 61–65 % are MT only, 15–18 % ASR only and 19–20 % both.
- **Kimi's flags are more reliable for MT errors** (69–96 % confirmed) than for ASR errors (41–68 %).
- **ASR errors are harder to decide**: "undecidable" is 3–4 times more frequent (22 % vs. 6 %). The guidelines need a rule for misheard names, numbers and terms.

**TODO:** don't rely on Kimi's label of the source, use the actual WER of the ASR against the gold transcript.

- Compute WER per segment, `asr` vs. `gold_transcript` (both are in the jsonl files), after normalizing case, punctuation and numbers.
- Compare it with Kimi's label, and redo the two tables above by WER (e.g. WER = 0 vs. > 0).
- Caution: the ASR transcript is from a separate Canary run, the translation is made directly from the audio. So WER shows how hard the segment is to recognize, not directly that the translation misheard it.

## 4. How long the annotation took

**17.5 hours of work in total**, of which 15.1 hours in the main campaigns.

| | Annotator | Segments | Hours | Seconds per segment |
|---|---|---|---|---|
| en→cs | vh | 222 | 3.0 | 49 |
| | dm | 200 | 2.0 | 37 |
| | mk | 87 | 1.1 | 44 |
| en→pl | smelly-poker-086 | 248 | 2.6 | 37 |
| | mighty-evolution-129 | 248 | 1.2 | 17 |
| en→fr | fresh-king-070 | 94 | 2.0 | 77 |
| lb→en, de, fr | nr | 128 | 2.3 | 63 |
| lb→en, second time | nr | 54 | 1.0 | 67 |
| **Main campaigns** | **7 people** | **1,281** | **15.1** | **43** |
| en→cs, 100 random segments | condemned-gherkin-648 | 100 | 0.4 | 14 |
| en→cs, 174 more random segments | condemned-gherkin-648 | 174 | 0.8 | 16 |
| en→cs, choosing the LLM (`early-experiments`) | one person, three user IDs | 149 | 1.2 | 30 |
| **All** | | **1,704** | **17.5** | **37** |

- A segment annotated by two people counts twice.
- **Active time**, from the actions logged by Pearmut: a pause longer than a minute counts as one minute, as in Pearmut
  itself. If pauses up to five minutes count as work, the total is 20.7 hours.
- **Don't compare the speeds directly.** In LuxParl, a segment can have three translations. In the main campaigns, every
  segment has a flag of the LLM; in the random samples, most are harmless.
- Not included: reading the guidelines, discussions, and the demo campaign (40 minutes, `early-experiments/03_demo-iaa`).
- Computed by `30_time.py`.

## How the intervals were computed

- Agreement, precision and recall: Wilson interval. Kappa: κ ± 1.96 × standard error (`eval_iaa.py`).
- The intervals and Fisher's test treat segments as independent, so the p-values are somewhat too small. A bootstrap over whole documents gives about the same intervals or slightly wider ones for cs, fr and pl (e.g. en→pl kappa 0.20–0.64, en→cs precision 52–68 %). It is not possible for LuxParl, with one document.
