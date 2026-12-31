# Confirmed harm: how much we have

As of 31 December 2026. This is the test set for evaluating repeated harm. There will be no more human annotation.

| | **Confirmed harm** | Confirmed by | Stricter check | Marked spans | 95 % interval for one system | Detectable difference of two systems |
|---|---|---|---|---|---|---|
| en→cs | **114** | at least 2 of the 2–3 annotators | 93, all annotators agree | 151 | ± 7 points | 12 points |
| en→pl | **177** | both annotators | the same 177 | 223 | ± 6 points | 9 points |
| en→fr | **67** | the only annotator | – | 91 | ± 9 points | 15 points |
| **Earnings together** | **358** | | | 465 | ± 4 points | 7 points |
| lb→en | **70** | the only annotator | 32, marked both times | 75 | | |
| lb→fr | **56** | the only annotator | – | 62 | | |
| lb→de | **26** | the only annotator | – | 31 | | |
| **LuxParl together** | **152** | | | 168 | | |

- **One harm = one harmful translation of one segment**, by offline Canary (earnings) or LuxMT (LuxParl).
  "Undecidable" isn't harmful. All of them were flagged by Kimi before the annotation.
- A translation can have several marked spans. They come from all annotators who marked it, so not every span was
  confirmed by two people. Overlapping spans are joined.
- **The verification rules are written per span.**
- One Polish annotator (smelly-poker-086) marked each word separately. The spans of this annotator are joined if there
  are only spaces and punctuation between them (`--join-neighbours`). Without it, pl would have 439 spans.
- **Earnings and LuxParl are separate evaluations**: other systems, and LuxParl is only one document.
- The last two columns assume that a system repeats about 17 % of the harm (as in October), that two systems differ on
  20 % of it, one planned comparison, and 80 % power. Harm from the same document isn't quite independent, so the real
  intervals are somewhat wider.

## Why "at least two" in Czech

The number of Czech annotators differs from segment to segment:

| Judged by | Marked harmful by | Segments | In the set |
|---|---|---|---|
| 3 | 3 | 41 | yes |
| 2 | 2 | 52 | yes |
| 3 | 2 | 21 | yes |
| 1, in the campaign | 1 | 32 | no |
| 1, in the random samples | 1 | 27 | no |

- It is the same condition as in Polish. "All who saw it" would accept harm confirmed by one person, and reject harm
  confirmed by two of three.
- Two of three is easier to reach than two of two. For a check, take only the 93 with full agreement:
  `judged_by` = `harmful_by` in `confirmed.cs.jsonl`.
- The 59 confirmed by one person aren't in the files. They could be an extra set.

## Limits

- **Czech annotators agreed weakly** (kappa 0.16–0.24), Polish moderately (0.45). For French it isn't known.
- **pl is the largest and most reliable set, but has no human rules** (`../70_rules`). cs has some.
- Kimi misses more than half of the harm, so kinds of harm that LLMs don't see are rare here.
- lb→de is small: only big differences between systems will show.

## Other results

- `../60_annotations/RESULTS.md`: how reliable the annotators and Kimi's flags are. Its numbers are different, because it
  counts **flags** (a translation can have two), and asks for the agreement of **all** annotators who saw it.
- `../40_preselect/50_kimi-vs-others/RESULTS.md`: which LLM to use for preselection.
