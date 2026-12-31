How much do the systems repeat the harm of offline Canary?

1. Summary of ../70_rules: the human pass/fail of the rules, for the systems that were included in the rule editor.
2. The rules applied to new systems, by the LLM verifier (../70_rules/llm_verifier.py). The human answers of 1. show how
   reliable the verifier is.
To be done.

eval_systems.py  statistics per system: how often it repeats the harm, confidence intervals, tests. It reads the format
                 of the old experiment; to be changed to the output of ../70_rules.
old/             the experiment without rules, not used
