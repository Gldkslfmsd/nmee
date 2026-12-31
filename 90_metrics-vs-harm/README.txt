Which automatic method comes closest to our harm benchmark?

STATUS: a plan, nothing is done yet.

The benchmark: the human pass/fail of the verification rules (../70_rules), for every confirmed harmful span of offline
Canary and every system in the rule editor. Only Czech has human answers.

Methods compared with it
  1. ref-free MT metrics      e.g. CometKiwi, MetricX-QE
  2. LLM judges               score a translation directly, without rules
  3. synthetic rules          written by an LLM (../70_rules/synthesize_rules.py), applied by the same LLM verifier
  4. non-validated harm       the flags of Kimi in all systems (../40_preselect/60_all-systems)
  For comparison: the human rules applied by the LLM verifier (../80_eval-harm).

Input of every method: the gold transcript and one translation, the same segments and systems for all methods.

Analysis
  - By segment (the main result): does the method give a worse score to the translations that failed than to those that
    passed, for the same source? For methods with yes/no answers: precision and recall of "fail".
  - By system: does it rank the systems in the same way? Only an illustration, there are few systems.
  - Confidence intervals by resampling whole documents.

Beware
  - Offline Canary is left out: it failed everywhere by definition.
  - The benchmark has only places where Canary was harmful. It doesn't say how the methods find other harm.
  - The harm was preselected by Kimi, so methods 4 and 2 (if the judge is Kimi) may have an advantage.
  - A metric scores the whole segment, a rule checks one span: a translation can pass the rule and have other errors.
  - Synthetic rules must be written without seeing the human rules and the human pass/fail of the same segments.
  - Missing translations: the same decision for all methods.

Steps
  1. one table: segment, span, system, human pass/fail                 needs 70
  2. scores of the metrics and of the LLM judges                       can start now
  3. synthetic rules for Czech, and their pass/fail                    can start now
  4. Kimi flags of the same segments                                   needs 40_preselect/60_all-systems
  5. the comparison

To decide: which metrics and which LLM judges; whether a Kimi flag counts anywhere in the segment, or only at the span.
