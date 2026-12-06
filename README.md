# Hutsul Dialect Voice Command Recognition

Speech recognition for a tourist voice assistant that understands the Hutsul dialect
(Verkhovyna, mountain routes): ASR model comparison, vocabulary prompting, fine-tuning
of Whisper and intent classification.

| | |
|---|---|
| Dialect, town | Hutsul dialect, Verkhovyna |
| Intent topic | Mountain routes |
| Keywords | ґазда, плай, полонина, колиба, ватра, леґінь, Говерла, Піп Іван |

## Overview

A voice command interface for a tourist app that understands the Hutsul dialect.
Five speakers recorded 30 voice commands; three ready-made ASR models were compared,
whisper-base was adapted with a vocabulary prompt and with fine-tuning, an intent
classifier was trained, and everything was combined into a Gradio app with a microphone.

**Main result:** fine-tuning reduced the test WER of whisper-base from **60.8 %** to **4.5 %**
(95 % CI 2.0–7.3 %), keyword recall rose from 21.2 % to 94.9 % and intent accuracy reached
96.7 %, without catastrophic forgetting. Test speakers never took part in training, but
they read the same phrases, so the result shows generalisation to **new voices**, not to new phrases.

## Models

| Model (Hugging Face) | Parameters | Architecture | Role in the project |
|---|---|---|---|
| openai/whisper-base | 74M | encoder-decoder with attention | baseline, vocabulary prompt, **fine-tuned model** |
| openai/whisper-large-v3-turbo | 809M | large-v3 encoder, 4 decoder layers | baseline |
| Yehor/w2v-bert-uk | ≈600M | CTC (w2v-BERT 2.0), Ukrainian | baseline |
| openai/whisper-small | 244M | encoder-decoder with attention | experiment E13 (size reference) |
| KSE-RESEARCH-Group/whisper-small-ukr-dialects | 244M | whisper-small fine-tuned on dialects | experiment E13 |

whisper-base is fine-tuned with a frozen encoder (only the decoder is trained),
learning rate 3e-5, 8 epochs, batch size 8.

<details>
<summary><strong>Approaches to speech recognition</strong></summary>

| Approach | How it works | Examples | Strengths | Weaknesses |
|---|---|---|---|---|
| HMM-GMM, HMM-DNN | hidden Markov models of phoneme states + pronunciation lexicon + n-gram language model | Kaldi, CMU Sphinx | work on small data | need phonetic annotation and expert tuning; outdated |
| CTC | the encoder predicts a character for every 20 ms frame; a blank symbol and merging of repeats turn frames into text | wav2vec 2.0, w2v-BERT 2.0, MMS, **w2v-bert-uk** | fast; frames are independent, so the model does not invent whole phrases | without a language model it makes spelling errors; no punctuation |
| Transducer (RNN-T) | audio encoder + text prediction network + joint network | Conformer-Transducer (NVIDIA NeMo), on-device ASR | streaming mode with low latency | more complex to train |
| Encoder-decoder with attention | the encoder turns audio into vectors, the decoder generates text tokens one by one, looking at the encoder through cross-attention | **Whisper**, SeamlessM4T | built-in language model, punctuation, multilingual, can take a text prompt | can hallucinate or repeat on silence and noise; slower |

In this project the CTC model (w2v-bert-uk) and the encoder-decoder models (Whisper) are compared:
CTC is faster and more robust to different voices, while Whisper can be adapted with a prompt
and fine-tuned on a small dataset.

</details>

## Metrics

| Metric | Meaning | How to read it |
|---|---|---|
| **WER** | (S + D + I) / N: share of wrong words | main text quality metric; can exceed 1 because of insertions |
| **S, D, I** | substitutions (another word written), deletions (word missed), insertions (extra word) | many S: similar-sounding words; many D: swallowed words; many I: hallucinations or prompt side effect |
| **CER** | the same on the character level | much lower than WER: errors in 1–2 letters (endings, ґ/г); close to WER: words lost completely |
| **KWR** | share of dialect keywords recognised exactly | the key applied metric: keywords decide the app action |
| **RTF** | processing time / audio duration | below 1: faster than real time; ≤ 0.3 recommended for live use |
| **Intent accuracy** | share of commands with the correct intent | compared with the accuracy on the reference text (upper bound) |
| **95 % CI** | bootstrap over utterances, 1000 resamples | overlapping intervals mean the difference may be random |

Before computing metrics both texts are **normalised**: lower case, one apostrophe,
no punctuation or extra spaces. Without it, Whisper's «Говерлу.» and the reference
«говерлу» would count as different words and WER would be inflated. WER is computed
over all words of the test set together, not as a mean of utterance WERs.

## Repository structure

    src/              Python modules (one per step)
    data/             command scenario, lexicon, control phrases, metadata, dataset split
    data/audio/       audio recordings (not published, voice is personal data)
    eval/             evaluation results (CSV)
    reports/figures/  plots and diagrams
    docs/             UML diagrams (PlantUML)

## How to run

Run from the repository root (computations were done in Databricks on CPU):

    pip install -r requirements.txt
    python src/import_audio.py <raw_audio_dir>
    python src/audio_stats.py
    python src/asr_eval.py
    python src/error_analysis.py
    python src/finetune.py
    python src/eval_final.py
    python src/experiment.py
    python src/intent.py
    python src/app.py
