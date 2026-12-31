offline_qwen3omni
=================

Offline speech translation with Qwen3-Omni-30B-A3B-Instruct, directly from the audio, segment by segment. An offline counterpart of the simultaneous ../DOA with the same model.

install.sh
- it uses the vLLM in ../offline_llm/.venv, install that first. It adds only the packages for reading audio
- the model (70 GB) is the same as in ../DOA

run_offline_qwen3omni.py
- entry point, it's self-documented (-h)
- input: earnings-25/testset-segmented/audio, and the segment times from ../../30_segment-align/earnings-systems/earnings.cs.jsonl
- writes jsonl in the common format, see ../offline_canary/README.txt
- the prompt is from the model card, not the one in ../DOA. Greedy decoding
- the context is the previous segment and its translation, as in ../offline_llm. --no-context turns it off

run_earnings.sh
- runs all Earnings-25 files into cs, fr, pl

qsubmit -m 60g -M 80g "./run_earnings.sh cs" --jobname omni-cs --gpus=1

Segmentation
- the sentences of stage 30: offline Canary ASR, Moses sentence splitter, gaps between the sentences halved, sentences under 1 s merged (../../30_segment-align/10_asr_sentences.py). 22,671 segments, median 6 s, maximum 89 s
- why: we found no recommended segmentation for Qwen3-Omni (31 Dec 2026)
    - the model card, README and cookbooks of Qwen3-Omni have no segmentation. The paper says that it can process up to 40 minutes at once, but it has no results on long audio
    - the IWSLT 2026 baseline (github.com/hlt-mt/mcif) gives it the whole recording in one request
    - HW-TSC at IWSLT 2026 (aclanthology.org/2026.iwslt-1.9) uses it only for ASR, in segments up to 30 s cut at sentence ends. No public code. Their WER was 3.1 with segments merged up to 30 s, and 5.6 with the original short ones, so longer segments could be better for translation too. We don't do it, because then the outputs wouldn't be aligned to our sentences
- the text of the Canary ASR isn't used, only the times. But an error of Canary in the sentence ends is also here

Stage 30: there is one line for every sentence of the aligned file, so no alignment is needed. Use 30_add_and_align_sentences.py with --align lines.
