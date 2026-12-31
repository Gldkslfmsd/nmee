# Confirmed harm

The test set for evaluating repeated harm: segments where people confirmed harm, with the outputs of all systems.
How much there is, and why it is selected this way: RESULTS.md

    ./make_harm.sh        makes all the files again, from the annotations and the aligned outputs

earnings-{cs,fr,pl}/, luxparl/

confirmed.<lang>.jsonl    what the harm is: the harmful translation with the marked spans, how many annotators
                          judged it (judged_by) and marked it as harmful (harmful_by)
                          - from ../60_annotations, by 20_only_confirmed.py
harm.<lang>.jsonl         what the other systems have there: the same segments with the texts of all systems
                          - from ../30_segment-align, by 10_filter_harm.py

earnings-cs/old/          the 73 segments of October. The rules in ../70_rules/o*.jsonl were written from them.
