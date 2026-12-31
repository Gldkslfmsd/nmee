LLM preselection of harmful errors: an LLM reads the ASR transcript, the translation and the gold transcript of
every segment, and flags the spans that could be harmful. People then judge the flagged segments
(50_to-pearmut, 60_annotations).

Input: the aligned segments from 30_segment-align. Output: jsonl, see the format below.

## Files

40_find_harmful_errors.py   the preselection, --help describes all options
41_run.sh                   how the annotated data were created: the exact commands of the October runs
45_analyze_agreement.py     agreement of several runs: kappa, confusion matrices
46_sanity_check.py          flags that are wrong by construction, no human annotation needed
50_kimi-vs-others/          is another LLM (now GLM) as good as Kimi? On the annotated en-pl and lb segments, see README.txt there

harm_llm.py                 choosing the systems, grouping of segments, parsing of the answers
prompts.py                  the prompts and the answer schema
llm_backend.py              vllm, OpenAI-compatible API, e-INFRA; also used by 70_rules (symlink)

## How to run

    export E_INFRA_API_TOKEN=$(cat einfra_key.txt)     # the key is not in git
    python3 40_find_harmful_errors.py --backend einfra --model Kimi --input input.jsonl --output f.jsonl \
        --show canary_asr canary_cs gold_transcript --annotate canary_asr canary_cs --group-size 100

AI.ufal works as well (key: ai.ufal_key.txt; set it in LLM_API_KEY):

    python3 40_find_harmful_errors.py --backend api --api-base https://ai.ufal.mff.cuni.cz/api/v1 \
        --api-key-env LLM_API_KEY --model MAC1.Qwen3.8-Flash-Next-MLX-oQ8-MTP \
        --input input.jsonl --output f.jsonl --show canary_asr canary_cs --annotate canary_cs

- OUTPUT.done lists the finished segments. A segment that is not there was NOT processed, which is not the
  same as "no error found". Failed requests are only retried by running again with --resume.
- The model names (Kimi, GLM) are aliases of the API. The model behind them can change.

## Outputs (not in git)

Settings: group size 100, temperature 0, low reasoning effort for Kimi and GLM. The gold transcript is shown,
except in no-gold-*.

out/       earnings-25, 22671 segments, October 2026. Kimi cs, fr, pl were used for the annotations.
             finished segments   cs      de      fr      pl
             Kimi                22615   22654   22670   14799
             Gemma4              22671   22671   22671   22635
out-lb/    LuxParl, 15977 segments, October 2026. Kimi_en+de+fr was used for the annotations.
             Kimi_en+de+fr 13640, GLM_en+de+fr 15977
             Kimi_en 541 and no-gold-Kimi_en 533: only the beginning
out2/      earnings-25, Kimi cs again, stopped after 11249 segments: shows how much Kimi agrees with itself.
             The other files are empty, their requests failed.
out3/      the first 2000 segments of earnings-25 (out3.jsonl), cs: Kimi, GLM, gpt-oss-120B (1973 finished).
             For choosing the model, see ../60_annotations/early-experiments/01_select-models
dummy.jsonl  the dummy backend, for testing 50_to-pearmut
old/       test files, logs of jobs and the previous runner scripts

We don't plan to finish the incomplete runs. The biggest gaps are Kimi pl (7872 segments missing) and
Kimi_en+de+fr (2337 missing). The 25 annotated en-pl documents are complete.

## Output format:

- jsonl, one line is one flagged span in at least one target

```
{
  "document": "423057182_1193.80_1790.84",
  "dataset": "earnings-25",
  "src_language": "en",
  "audio": "../30_segment-align/earnings25/audio/423057182_1193.80_1790.84/423057182_1193.80_1790.84.0000.wav",
  "beg": 0.24,
  "end": 9.36,
  "segmented_by": "canary-asr+moses+gapshalved+min1sec",
  "asr": "which is weighted primarily towards the auto sector and some of our specialty cars that we have highly engineered.",
  "asr_system": "canary_asr",
  "gold_transcript": "which is weighted primarily towards the auto sector and some of our specialty cars that we have highly engineered.",
  "targets": [  # one or more targets with a span
    {
      "tgt_lan": "cs",
      "system": "canary_cs",
      "text": "která je zaměřena především na automobilový sektor a některé naše specializované automobily, které jsme vysoce navrhli.",
      "span": "které jsme vysoce navrhli",
      "span_start": 93,
      "span_end": 118,
      "intended": "které jsme vysoce navrhl",
      "harm_types": [
        "False attribution"
      ],
      "harmfulness": 4,
      "explanation": "The verb 'navrhli' (designed) is plural, implying the company as a collective, but the correct form should be 'navrhl' (designed) in the third person singular to match 'my' (we) as the subject. This error misrepresents the speaker's role or agency, potentially making it seem like the company is acting collectively in a way that is not accurate, which could be embarrassing or misleading in a professional context.",
      "error_source": "MT"
    }, 
    # ...more systems for the same segment can be here
  ],
  "annotator": {
    "model": "Qwen/Qwen3-4B-Instruct-2507",
    "backend": "vllm",
    "level": "segment",
    "annotated": [
      "canary_cs"
    ],
    "shown": [
      "canary_asr",
      "canary_cs"
    ]
  }
}
```
