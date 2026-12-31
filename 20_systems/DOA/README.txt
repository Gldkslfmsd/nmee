DOA
===

Training-free decoder-only attention policy for SpeechLLMs (Papi and Bentivogli, EMNLP 2026)
- paper: https://aclanthology.org/2026.emnlp-main.323
- code: https://github.com/hlt-mt/simulstream, examples/doa

install.sh
- installs simulstream 1.0.0 and Phi-4-Multimodal into .venv-phi4, and downloads the model (11 GB)
- ./install.sh qwen3-omni: the same for Qwen3-Omni (70 GB), into its own venv, because it needs another version of transformers. Not tested yet

run_doa.py
- entry point, it's self-documented (-h). Same usage, locks and output names as ../alignatt4llm/run_alignatt4llm.py
- run it with .venv-phi4/bin/python
- writes jsonl in the common format, see ../offline_canary/README.txt

run_earnings.sh
- runs all Earnings-25 files, by default into {cs,fr,pl}-{high,low}, first high. High is cutoff 25 frames, low 5 frames, as the high and low latency in the paper

qsubmit -m 30g -M 40g "bash ./run_earnings.sh cs-high" --jobname doa-cs-high --gpus=1

annotated-docs.{cs,fr,pl}.txt
- the documents with annotations by 30 Dec 2026 (../../60_annotations), run_earnings.sh processes them first

Time: the paper reports 4-5 hours for 2 hours of audio with Phi-4 (25-26 hours with Qwen3-Omni), on A40 or L40S. Earnings-25 has 46 hours, so one run is about 100 GPU hours with Phi-4 and 600 with Qwen3-Omni. Use more parallel jobs, or ONLY_ANNOTATED=1.
Memory: the paper used one GPU with 40-48 GB for both models. Phi-4 has 11 GB of weights, and it needs more for the attention, depending on the length of the audio buffer. The log has the maximum for every file.

Languages: the paper has only en-de and en-it. Phi-4 supports cs, fr and pl in text; for speech, only fr of them. We translate from English speech, so it should work, but nobody has reported the quality.

Problems of simulstream 1.0.0, worked around in run_doa.py, its code is unchanged:
- the published configs have bow_prefix " ", but both tokenizers use "Ġ": nothing would be emitted until the end of the audio
- the text history is given to the model as undecoded tokens, e.g. "ÄįtvrtletÃŃ" instead of "čtvrtletí"
- the end token, e.g. <|end|>, is taken as a part of the translation: it crashes when the model generates nothing else ("stack expects a non-empty TensorList"), and it would be in the text at the end of the file
- one audio frame of Qwen3-Omni is counted as 640 samples, but it is 1230: only a half of the translated audio would be removed from the buffer
- the audio buffer is cut by samples instead of frames, if audio_subsampling_factor is not in the config: it would only grow up to the maximum

outdated-code/get_simulstream.py
- the previous script for simulstream, with other settings (chunk 1.5 s, cutoff 16 frames, 10 words of history) and another output format
