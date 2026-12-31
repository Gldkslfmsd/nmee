offline_llm
===========

Offline cascade: the offline Canary ASR translated by an offline LLM, sentence by sentence. An upper bound for the simultaneous cascades in ../nemo with the same LLMs. It can also translate the gold transcript instead of the ASR, then the errors are only from MT.

install.sh
- installs vLLM 0.30 into .venv, and downloads EuroLLM-9B and Qwen3.5-27B (74 GB, less if they are already in the HuggingFace cache)
- ./install.sh hy-mt3-30b: downloads another model
- why not ../nemo/p3.12: its vLLM needs a CUDA 13 driver, all 21 EuroLLM jobs of ../nemo on tdll-8gpu1 failed because of it. The other machines were OK

run_offline_llm.py
- entry point, it's self-documented (-h)
- run it with .venv/bin/python
- input: ../../30_segment-align/earnings-systems/earnings.cs.jsonl, --source canary_asr (default) or gold_transcript
- for canary_asr also the raw ASR in ../../outputs/earnings-25/canary_offline/asr. It is used only to remove the repeated words, see the known issue in ../offline_canary/README.txt
- the context is the previous sentence and its translation, as in ../nemo
- writes jsonl in the common format, see ../offline_canary/README.txt
- --dry-run prints an example prompt, without GPU

run_earnings.sh
- runs all Earnings-25 files with one model into {cs,fr,pl}/<model>
- with --gold: translates the gold transcript into {cs,fr,pl}/gold+<model>

qsubmit -m 20g -M 60g "bash ./run_earnings.sh eurollm-9b" --jobname llm-eurollm --gpus=1
qsubmit -m 20g -M 60g "bash ./run_earnings.sh qwen3.5-27b" --jobname llm-qwen --gpus=1
qsubmit -m 20g -M 60g "bash ./run_earnings.sh --gold qwen3.5-27b" --jobname llm-qwen-gold --gpus=1

Gold transcript: 97 of the 22,671 sentences are empty, because nothing was aligned to them. Their translation is empty. The notes of the transcribers, e.g. "(Operator Instructions)", "(inaudible)" or "[ph]", are kept in the source, there are about 270 of them.

Models (weights in bf16, without the memory for the cache)
- eurollm-9b: utter-project/EuroLLM-9B-Instruct, 18 GB. Gated on Hugging Face
- qwen3.5-27b: Qwen/Qwen3.5-27B, 56 GB
- hy-mt3-30b: tencent/Hy-MT3-30B-A3B, 60 GB
- hy-mt3-7b: tencent/Hy-MT3-7B, 15 GB

qwen3.5-27b and hy-mt3-30b need a GPU with 80 GB or more, they fail with "CUDA out of memory" on 48 GB. eurollm-9b is OK on 48 GB, hy-mt3-7b should be too.

If Qwen3.5 fails with "max_num_seqs exceeds available Mamba cache blocks", use a smaller --batch-docs.

Stage 30: there is one line for every sentence of the aligned file, so no alignment is needed. Use 30_add_and_align_sentences.py with --align lines.
