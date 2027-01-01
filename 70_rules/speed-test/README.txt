Speed test of the LLMs for the rule editor (../rule_editor.py): seconds per check.

IT SHOWS ONLY THE SPEED, NOT WHICH JUDGE IS RIGHT: the rules and human verdicts of ../o3.jsonl, and so of pairs.jsonl,
were a demo and aren't reliable. The same holds for the accuracy in ../compare-models (October).

    ./20_speed_test.py --list     which models do the servers offer now
    ./20_speed_test.py            test the models listed in MODELS in the script
    ./20_speed_test.py ufal:NAME einfra:NAME@low     test only these; @no, @low, @medium, @high = only this reasoning

Every model runs without reasoning and with low reasoning. All together about 10 minutes; several models run at the
same time, but each gets one request at a time. Only the Python standard library is
needed. The keys are read from ../ai.ufal_key.txt and ../einfra_key.txt.

10_make_pairs.py    made pairs.jsonl from ../o3.jsonl. Don't run it again, unless you want to start a new series
pairs.jsonl         the checks (earnings-25, en-cs), always the same and in the same order
out/<time>/         report.txt, answers.jsonl (not in git)

- The speed includes the network and other users of the server. Run it twice at different times before deciding.
- To compare the quality of the judges, make new pairs from real annotations, then use --agree.
