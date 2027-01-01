Which LLM of ai.ufal is the best AI judge for the rules? Measured on rules and judgements written in ../rules_server.py.

    ./10_make_testset.py       testset.jsonl from the finished items (again when more are finished)
    ./20_judge_test.py         ask the models and compare them with the person; --quick = only without reasoning

Results: out/report.txt (the table) and out/wrong.tsv (every wrong verdict, the hardest translations first).

The model that helped to write the rules (gemma4 for the first 19 items) is always 100% correct here, because an item can
be finished only if the AI judge agrees with the person. So this compares the other models, not them with it.
