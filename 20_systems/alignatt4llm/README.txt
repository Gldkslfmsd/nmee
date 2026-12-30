AlignAtt4LLM
============

- git clone git@github.com:QuentinFuxa/Alignatt4LLM.git
- then follow the readme steps to install and run systems

run_alignatt4llm.py
- entry point, it's self-documented (-h). Same usage, locks and output names as ../sst_canary/run_sst.py, but one target language per run
- run it with Alignatt4LLM/.venv-inference/bin/python
- writes jsonl in the common format, see ../offline_canary/README.txt
- needs ../sst_canary/convert_format.py

run_earnings.sh
- runs all Earnings-25 files, by default into {cs,fr,pl}-{high,low}. High latency has 1.5 s chunks, low 0.85 s, as in the presets of Alignatt4LLM
- it needs at least 30GB of GPURAM

qsubmit -m 20g -M 30g "bash ./run_earnings.sh pl-high" --jobname aa-pl-high --gpus=1


Translation heads: calibrated for en-cs (also de, it, zh). There are none for en-fr and en-pl, so the shared ones are used.
Heads in KV-shared layers of Gemma 4 E4B (24-41) are dropped by run_alignatt4llm.py, Alignatt4LLM would crash with them. In en-cs, it is the 4th head, (29, 2), so (7, 2) is used instead.

Known bugs of Alignatt4LLM, worked around in run_alignatt4llm.py (fix_known_bugs), its code is unchanged:
- ASR text starting with punctuation (IndexError in find_end_time): nothing is committed in that update
- no audio (less than 0.1 s) left at the end of the file: the last ASR is skipped
- too long sentence for the LLM (more than 1024 tokens): it is printed into the log, dropped, and the simulation goes on. Text is lost! Find them by: grep "too long for the LLM" *.o*
- other errors: printed, the file stays locked (reason in *.lock/owner), and the job goes on with the next file. It stops after 3 failed files in a row
