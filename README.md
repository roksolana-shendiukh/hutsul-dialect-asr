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


## 1. Command scenario

`data/commands.csv` contains 10 intents × 3 formulations = 30 phrases with all 8 keywords,
each used at least twice and in different grammatical forms (Говерла, Говерлу, Говерлі) to test
morphology. Four phrases contain no keywords. `data/lexicon.csv` lists the keywords with literary
equivalents (ґазда → господар, плай → гірська стежка), `data/control.csv` has 10 literary
control phrases for the forgetting check, `data/responses.json` holds the app answers.

## 2. Speakers and recordings

| Speaker | Gender | Age group | Device | Role | Recordings |
|---|---|---|---|---|---|
| s01 | f | 18-25 | smartphone (Telegram) | train | 30 |
| s02 | m | 18-25 | smartphone (Telegram) | test | 70 (60 + 10 control) |
| s03 | m | 40-60 | smartphone (WhatsApp) | train | 28 |
| s04 | m | 18-25 | smartphone (WhatsApp) | train | 19 |
| s05 | f | 40-60 | smartphone (Telegram) | test | 40 (30 + 10 control) |
| **Total** | | | | | **187** |

Recordings were sent as voice messages (Opus, 48 kHz) and converted by `src/import_audio.py`
to **16 kHz mono 16-bit WAV**. 16 kHz keeps frequencies up to 8 kHz (Nyquist), which covers all
speech formants, and it is the format ASR models expect.

- Each speaker read the phrase list once; s02 read it twice (the second, faster take is used as take 2).
- s03 recorded the first two phrases in a single voice message; this message is excluded
  and the remaining files are aligned starting from phrase 3 (phrases 3–30).
- s04 skipped some phrases, so only the recordings before the first long pause are used
  (phrases 1–19) to avoid misaligned labels.
- Control phrases are used only for the test speakers.

## 3. Audio analysis and speaker-independent split

| Split | Speakers | Recordings | Speech, min | Purpose |
|---|---|---|---|---|
| train | s01, s03, s04 | 65 | 2.63 | model training |
| val | s01, s03, s04 | 12 | 0.44 | choosing the best epoch |
| test (commands) | s02, s05 | 90 | 3.13 | final metrics on new voices |
| test (control) | s02, s05 | 20 | 0.86 | forgetting check |

Test speakers never take part in training: otherwise the model would "recognise" their voice
and microphone and the metrics would be inflated.

![Speech duration and SNR](reports/figures/01_audio_stats.png)

*Speech duration and SNR by speaker (line: median, box: middle 50 %, dots: outliers).*
s02 speaks fastest (median 1.9 s per phrase), s03 slowest (2.9 s). All SNR medians are above
30 dB (quiet room), but they are inflated by the messengers' noise suppression; one s01 recording
has 16.5 dB. Clipping (peak ≥ 0.99) occurs in 21 of 28 recordings of s03 and in 10 of 40 of the
test speaker s05.

![Spectrogram](reports/figures/02_spectrogram.png)

*Waveform and log-mel spectrogram of s01 «Як дійти до вершини Говерли».* Dark areas at
0–0.45 s and 1.75–2.35 s are pauses, horizontal bands are vowels with formants, a vertical
high-frequency band near 1.05 s is the fricative [ш], the keyword «Говерли» takes ≈1.35–1.75 s.

![Spectrogram comparison](reports/figures/02b_spectrogram_compare.png)

*The same phrase by a woman (s01) and a man (s04).* The male voice has denser harmonics
(lower pitch); the s04 recording is noisier and ends right after speech, so the end of «Говерли»
may be cut.

## 4. Baseline evaluation of three models

| Model | WER | CER | KWR | RTF | S | D | I |
|---|---|---|---|---|---|---|---|
| whisper-base | 0.608 | 0.207 | 0.212 | 0.639 | 244 | 37 | 18 |
| whisper-large-v3-turbo | **0.152** | 0.040 | 0.626 | 10.139 | 61 | 8 | 6 |
| w2v-bert-uk | 0.187 | **0.038** | 0.626 | 0.949 | 66 | 15 | 11 |

![WER and CER by model](reports/figures/03_wer_models.png)

*WER and CER (bars: all test recordings, circle: s02, triangle: s05).* large-v3-turbo is the most
accurate, whisper-base misrecognises 61 % of words. Substitutions make up 72–82 % of errors and
CER is far below WER, so models mostly misspell 1–2 letters rather than lose words. s02 is harder
than s05 (whisper-base 0.695 vs 0.433) because half of his recordings are the fast second take;
w2v-bert-uk recognises both speakers almost equally.

![WER vs RTF](reports/figures/04_wer_rtf.png)

*Quality vs speed (RTF on a log scale, dashed line RTF = 1).* All three models are on the Pareto
front. large-v3-turbo has RTF 10 on CPU, i.e. it is ten times slower than real time;
**w2v-bert-uk is the best trade-off** (WER only 3.5 pp worse, RTF 0.95). All evaluation ran on CPU.
