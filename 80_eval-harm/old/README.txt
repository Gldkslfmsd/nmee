NOT USED. An experiment from October 2026: an LLM was asked "does system B make the same error as system A?", without
verification rules (20_same_harm.py). Nobody verified the answers of the judges, and the two judges disagree a lot:
the systems repeated the French harm in 15-37 % of the segments by Qwen3-4B, but in 6-10 % by Gemma4-26B.
So don't cite or use these numbers. It could be used later only after the judges are checked against human answers.

same_harm.fr.qwen3-4b.jsonl    was o.jsonl
same_harm.fr.gemma4-26b.jsonl  was g4.jsonl
same_harm.cs.gemma4-26b.jsonl  was g4.cs.jsonl

The confirmed harm is also the old one (cs: 73 segments; now 114). The script needs ../eval_systems.py and
../../40_preselect/llm_backend.py next to it to run.
