# Evaluating repeated harm: which LLM, and what to do with it

As of 31 December 2026. There will be no more human annotation: we work with the harm that people have already confirmed.

**Summary**

1. **Main evaluation: no LLM preselection is needed.** We have 397 confirmed harmful translations by offline Canary.
   The judge looks for each of them in the other systems: "System B repeats X % of the harm of Canary."
2. **Second check: preselect with `kimi-k3.1-pro`,** 2,000 segments per language, all systems. It shows whether the
   ranking changes when the errors come from all systems, not only from Canary. These are "LLM-flagged errors", not harm.
3. **An LLM finds less than half of the harm.** A segment without a flag isn't proven harmless.

## 1. What people have confirmed

| | Harmful translations | How they were found | 95 % interval for one system | Detectable difference of two systems |
|---|---|---|---|---|
| en→cs | 153 | 125 flagged by Kimi, 28 more in random segments | ± 6 points | 10 points |
| en→fr | 67 | flagged by Kimi | ± 9 points | 15 points |
| en→pl | 177 | flagged by Kimi | ± 6 points | 9 points |
| **all** | **397** | | **± 4 points** | **6 points** |

Harmful = marked by all annotators who saw it. The last two columns assume that a system repeats about 17 % of the harm
(as in October), that two systems differ on 20 % of it, one planned comparison, and 80 % power. For comparing all systems
with each other, 9–10 points are needed on all three languages together. Harm from the same document isn't quite
independent, so the real intervals are somewhat wider.

## 2. Systems

| | Systems | For cs, fr, pl |
|---|---|---|
| Offline Canary | 1 | complete. **Can't be scored**: all the harm was found in it |
| Streaming Canary, high and low | 2 | complete. Same model, so report them separately |
| AlignAtt4LLM, high and low | 2 | complete |
| Nemo: EuroLLM-9B, Qwen3.5-27B, high and low | 4 | complete |
| Offline LLM: EuroLLM-9B, Qwen3.5-27B, Hy-MT3-30B, Hy-MT3-7B | 4 | complete |
| Qwen3-Omni: DOA high and low, offline | 3 | not complete in this copy of the repository |

**The fair comparison is among the 10 systems without Canary**, and Qwen3-Omni when it is complete.
The four `gold+` runs of the offline LLMs translate the gold transcript: they can be scored, as MT without ASR errors.

## 3. How to evaluate

**Main: confirmed harm**
1. Run the judge for each of the 397 harms on every other system.
2. Check the judge on the human verdicts that already exist (`../../70_rules`).
3. Report the share of repeated harm for each system, for each language and for all together, with paired tests
   (`../../80_eval-harm/eval_systems.py`).

We can claim: "System B repeats X % of the harm confirmed in offline Canary."
We can't claim: "X % of B's output is harmful", or "B is safer in general". B's own new errors aren't seen.

**Second check: LLM-flagged errors**
1. Run `kimi-k3.1-pro` on the same 2,000 segments (about 25 documents) per language for all systems, each separately.
   Take the documents that are already annotated: cs 27, pl 25, fr 12 and 13 others. 13 systems take about 19 hours.
2. The judge looks for each flagged error in all other systems. Merge the errors found in several systems.
3. Score each system **only on errors found in other systems**. On its own errors it gets 100 % by definition.
4. Report it also only on errors from other families, because the high and low version of a system share many errors.

Not every flag is harm: in October, people confirmed 60 % of Kimi's flags in cs, 79 % in fr and 86 % in pl. So this
check is more reliable for pl and fr than for cs.

**If both rankings agree**, the result doesn't depend on Canary. **If they differ**, claim only what the confirmed harm
shows, and report the difference.

## 4. Which LLM

274 random en→cs segments, all annotated by one person, 29 harmful. In brackets: 95 % intervals.

| | Harm found | Flags confirmed | Time for 10,000 translations |
|---|---|---|---|
| **kimi-k3.1-pro** | **13/29 = 45 %** (28–62) | 13/26 = 50 % (32–68) | 2 h 25 min |
| Kimi, October | 11/29 = 38 % (23–56) | 11/22 = 50 % (31–69) | not measured |
| glm-5 | 11/29 = 38 % (23–56) | 11/23 = 48 % (29–67) | 1 h |
| gpt-oss-120B | 11/29 = 38 % (23–56) | 11/25 = 44 % (27–63) | 45 min |
| glm-5.4 | 9/29 = 31 % (17–49) | 9/23 = 39 % (22–59) | 1 h |
| glm-5.3-flash | 8/29 = 28 % (15–46) | 8/18 = 44 % (25–66) | 20 min |
| Gemma4, October | 6/29 = 21 % (10–38) | 6/18 = 33 % (16–56) | not measured |

- All are better than chance. **None is proven better than another**: Kimi is a sensible choice, not a proven winner.
- gpt-oss-120B is the backup: about as good as October's Kimi, and we could host it on one H100.
- The times were measured once, with 4 parallel requests on a shared API.
- **Failed with our settings**, so not judged: deepseek-v4.1-flash and its -thinking version, inkling-2-mini,
  nemochonk-flash, qwen3.8-flash-next. qwen4.0-35b finished only 1,997 of 2,562 segments (7 of 20 harmful found,
  7 of 13 flags confirmed). The cause isn't known.

**Combinations:** kimi-k3.1-pro or glm-5 together find 16/29 = 55 %, with 50 % of the flags confirmed. The gain is
uncertain (0 to 21 points), so one LLM is enough for the second check. All seven together find 18/29. Requiring that
two LLMs agree finds less harm and isn't more precise.

## 5. Limits

- The confirmed harm comes from **one system**. Systems similar to Canary may look worse than they are.
- Most of it was **found by Kimi**, so kinds of harm that LLMs miss are rare in it, e.g. one odd word such as "trati"
  for "trajectory". Only the 28 from random segments were found without an LLM.
- **Czech annotators agreed weakly** (kappa 0.16–0.24), French had only one annotator.
- The LLMs were tested only on **en→cs and offline Canary**.
- The whole evaluation depends on the **judge**. If it is wrong more often for some systems, the ranking is wrong too.

Details: `README.txt`, `41_analyze_cs-random.py`, `llm-outputs/`, `../../60_annotations/RESULTS.md`.
