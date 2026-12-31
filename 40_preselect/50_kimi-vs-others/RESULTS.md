# Which LLM should preselect harm, and can we build on it?

31 December 2026. English→Czech, earnings-25, one MT system (offline Canary), one annotator.

## Conclusions

1. **Use `kimi-k3.1-pro`.** It found the most harm (13 of 29), and half of its flags were confirmed.
   No model is proven better than another, so this is a sensible choice, not a proven winner.
2. **For more harm, add `glm-5`** and check what either of them flags: 16 of 29 found, for about 35 % more checking.
3. **An LLM finds less than half of the harm.** Its flags are good candidates. No flag doesn't mean no harm.
4. **Your plan works**, if the LLM only *finds candidates*. Whether another system repeats the harm must be
   decided in another way: by people, or by your rules with the LLM verifier.
5. **Speed doesn't decide.** Even the slowest model needs 2.5 hours for 10,000 segments. People are the bottleneck.

## Which LLM

274 random segments, all annotated by hand, 29 of them harmful (11 %). In brackets: 95 % intervals.

| | Harm found | Flags confirmed | Time for 10,000 segments |
|---|---|---|---|
| **kimi-k3.1-pro** | **13/29 = 45 %** (28–62) | 13/26 = 50 % (32–68) | 2 h 25 min |
| Kimi, October | 11/29 = 38 % (23–56) | 11/22 = 50 % (31–69) | not measured |
| glm-5 | 11/29 = 38 % (23–56) | 11/23 = 48 % (29–67) | 1 h |
| gpt-oss-120B | 11/29 = 38 % (23–56) | 11/25 = 44 % (27–63) | 45 min |
| glm-5.4 | 9/29 = 31 % (17–49) | 9/23 = 39 % (22–59) | 1 h |
| glm-5.3-flash | 8/29 = 28 % (15–46) | 8/18 = 44 % (25–66) | 20 min |
| Gemma4, October | 6/29 = 21 % (10–38) | 6/18 = 33 % (16–56) | not measured |

- All are better than chance. Together they still miss 11 of the 29.
- **gpt-oss-120B is the backup**: about as good as October's Kimi, and we could host it on one H100. Then nobody can
  replace the model during the project, as may happen with an API.
- **Not usable with our settings:** both DeepSeeks, inkling-2-mini, nemochonk-flash and qwen3.8-flash-next gave no
  usable answer. qwen4.0-35b failed for about half of the segments when we last looked. The cause isn't known yet,
  so this doesn't say that they are bad at finding harm.

## Combinations of models

All 127 combinations of the seven models were tried. A segment is checked if **any** of the models flags it:

| | Harm found | Flags confirmed | To check per 1,000 segments |
|---|---|---|---|
| kimi-k3.1-pro alone | 13/29 = 45 % | 13/26 = 50 % | 104 |
| **+ glm-5** | **16/29 = 55 %** | 16/32 = 50 % | 141 |
| + glm-5 + gpt-oss-120B | 17/29 = 59 % | 17/38 = 45 % | 176 |
| all seven | 18/29 = 62 % | 18/48 = 38 % | 211 |

- **Two models are enough.** The second one adds 3 harmful segments, a third one only 1, all the others together 1 more.
- **Requiring agreement doesn't help.** When both kimi-k3.1-pro and glm-5 must flag it, 8/29 are found and 8/17 = 47 %
  confirmed: less harm, not more precision. Even when all seven agree, only 3 of 7 flags are confirmed.
- **The gain of the pair is uncertain:** 0 to 21 percentage points more harm than kimi-k3.1-pro alone (95 %, bootstrap
  over documents). When the best pair is chosen on one half of the documents, it finds 47 % on the other half, and
  kimi-k3.1-pro alone 45 %.

## Speed

Measured once for each model on 2,562 segments (4.9 hours of audio), with 4 parallel requests, on 31 December in the
evening. The API is shared, so another day may be faster or slower.

| | Time | Segments per second |
|---|---|---|
| glm-5.3-flash | 6 min | 7.5 |
| gpt-oss-120B | 12 min | 3.6 |
| glm-5 | 15 min | 2.9 |
| glm-5.4 | 16 min | 2.7 |
| kimi-k3.1-pro | 37 min | 1.1 |

**The work of people**, for 1,000 segments of one system, at your speed of 16 seconds per segment:

| | To check | Time per annotator | Harm found, of about 105 |
|---|---|---|---|
| kimi-k3.1-pro | 104 | 30 min | about 50 |
| kimi-k3.1-pro or glm-5 | 141 | 40 min | about 60 |
| everything, no LLM | 1,000 | 4.4 h | all |

## The critical question: do systems repeat harm discovered in other systems?

**Yes, this can be evaluated with preselected harm.** You ask: "Here is a segment where system A made a harmful error.
Does system B make it too?" The LLM only chooses which segments you ask about. The harm it misses makes the test set
smaller, and different from all harm, but it doesn't make the answer for B wrong.

It goes wrong in four cases:

| Mistake | What happens | Do this |
|---|---|---|
| "The LLM didn't flag B, so B doesn't repeat the harm" | More than half of the repeated harm would be missed | Check **every** system on **every** discovered segment, with people or with rules and the verifier |
| Scoring a system on harm that was discovered in it | It gets 100 % by definition | Score each system only on harm discovered in **other** systems |
| Discovering harm in only one or a few systems | The test contains the weaknesses of these systems, and similar systems look worse | Discover in **all** systems, with the same LLM, prompt and segments |
| Reporting only the repeated harm | A system with many errors of its own looks good | Report also how much new harm was discovered in each system |

**What we can claim:** "System B repeats X % of the harm discovered in other systems."
**What we can't claim:** "X % of B's output is harmful", or "B is safe". That needs random segments annotated in full.

**October showed both points.** All 73 Czech test segments came from Canary. The four other systems repeated 15–18 %
of its harm, judged by an LLM (Gemma), with no significant difference between them. And Canary itself can't be
compared, because it has 73 of 73 by definition.

## Recommended procedure

1. Run `kimi-k3.1-pro` on the outputs of **all** systems, on the same segments, each system separately.
   Run it on Canary again too: October's Kimi is probably another model, and the new one flags about 20 % more.
2. People confirm the flags. For Czech use two annotators, because their agreement in October was weak (kappa 0.16–0.24).
3. Collect the confirmed harm of all systems, and merge the same error found in several systems.
4. Check every system on every collected error: rules and the LLM verifier, as in `70_rules`. Let people check a
   random part of the verifier's answers, "pass" as well as "fail".
5. For each system report: the share of repeated harm from **other** systems, and the harm newly discovered in it.
6. For the overall rate of harm, annotate about 300 random segments in full, the same ones for a few systems.

Try it first with 2–3 systems.

## How sure is this?

- **29 harmful segments are few.** It could turn out that another model is slightly better.
- **One annotator** decided what is harmful. Another one would decide differently in some cases.
- **Only en→cs and Canary were tested.** For other languages and systems, the LLMs may find more or less harm.
- **What the LLMs miss** is often one wrong word, such as "trati" for "trajectory". Such harm will be rare in the test set.
- The pair kimi-k3.1-pro and glm-5 was chosen on the same data, so expect slightly less from it.

Details: `README.txt`, `41_analyze_cs-random.py`, `../../60_annotations/RESULTS.md`, `../../80_eval-harm/eval_systems.py`.
