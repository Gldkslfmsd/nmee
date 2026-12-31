# Second check: errors of all systems, found by an LLM

The confirmed harm (../../65_confirmed-harm) comes only from offline Canary. Here, kimi-k3.1-pro looks for harmful
errors in other systems, too. The verifier (../../70_rules) then looks for each of them in all systems, and we see
whether the ranking changes. These are LLM-flagged errors, NOT confirmed harm.

10_make_input.py    chooses the documents (docs.txt) and makes input/
20_run_all.py       runs the LLM on all systems, --help describes it. Can be interrupted and continued
30_check.py         joins the outputs, and shows the number of flags
common.py           the groups of systems

llm-outputs/<lang>/<system>.jsonl[.done]   outputs of the LLM, the system is called "translation" in them
llm-outputs/flags.<lang>.jsonl             all systems together, with their real names

## Settings

- All systems of ../../30_segment-align/earnings-systems, in the order of three groups (common.py):
    1. representative: offline Canary, the best offline LLM with ASR, and the simultaneous systems with high latency
       (Canary, Nemo + Qwen, AlignAtt4LLM). Later also DOA Qwen3-Omni.
    2. research questions: a) Nemo + Qwen low / high / Qwen offline with ASR / with the gold transcript
                           b) the best offline LLM with ASR / with the gold transcript
    3. the others: c) simultaneous systems low / high, d) the larger models offline, e) everything else
- The best offline LLM: Hy-MT3-30B for all languages, chosen by the results of WMT. The reasons are in common.py (BEST).
- About 4,400 segments, the same documents for all systems and languages (docs.txt), those annotated by people first.
- Time: about 19 hours for each 6 systems, with 4 parallel requests. Group 1 with DOA 19 hours, the 4 systems that
  group 2 adds 13 hours (it shares two with group 1), the 8 that group 3 adds 25 hours.
- The LLM sees only the gold transcript and one translation, under the neutral name "translation": it doesn't know
  the system, and never sees two systems at once.
- The same prompt as in October. But then, the LLM saw also the ASR of offline Canary, and looked for errors in it, too.
  Left out here, because half of the systems use another ASR. So "error_source" is only a guess of the LLM.
