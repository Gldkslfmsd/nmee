Simultaneous (streaming) Canary-v2: SimulStreaming with the AlignAtt policy.

run_sst.py
- entry point, it's self-documented (-h). Same usage, locks and output names as ../offline_canary/run_canary.py
- writes jsonl in the common format, see ../offline_canary/README.txt
- needs SimulStreaming, branch canary-alignatt, in this dir (or --simulstreaming-dir):
    git clone -b canary-alignatt https://github.com/ufal/SimulStreaming
    uv pip install -r SimulStreaming/requirements_canary.txt

run_earnings.sh
- runs all Earnings-25 files, into cs-high/, cs-low/, fr-high/, fr-low/, pl-high/, pl-low/
- high latency: chunk 1.5 s, frame threshold 16; low latency: chunk 1.5 s, frame threshold 4; both: audio buffer 30 s, greedy, no VAD, --strip-incomplete-words
- several jobs can run in parallel, also for the same run; finished and locked outputs are skipped:

for r in {cs,fr,pl}-{high,low}; do qsubmit -m 20g -M 20g "bash ./run_earnings.sh $r" --jobname sst-$r --gpus=1; done

Known bug in SimulStreaming with Canary: when the model repeats itself ("to je, to je, ..."), the forced prefix can fill the whole decoder (1024 tokens), and NeMo fails with an IndexError in format_hypotheses. run_sst.py then prints the full error, resets the buffers and goes on with the same file ("decoder is full" in the log). The repetitions stay in the output.

Files on which SimulStreaming crashed with any other IndexError have <output>.part and <output>.lock left there, and the full error is in the log. They are not processed again until the .lock is removed.

convert_format.py
- converts the json outputs of the previous code to jsonl; run_sst.py uses its convert()

cs/, fr/ (old, replaced by the runs above)
- outputs of the previous code (output_cs/, output_fr/), converted by convert_format.py

OUTDATED.run_sst.sh/
- the previous code (run_sst.sh, get_st.py)
- its default chunk size is 5 s, but output_cs and output_fr were made with 1.5 s. The other options that were used are not known.
