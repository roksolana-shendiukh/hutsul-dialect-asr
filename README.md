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


## 5. Error analysis and vocabulary prompt

Top 10 substitutions of whisper-base:

| Reference → hypothesis | Count | Cause |
|---|---|---|
| ґазда → газдана | 3 | rare dialect word, ґ written as г, merged with the next word «на» |
| покажи → покожений | 2 | unstressed [а] heard as [о], merged with «мені» |
| іти → і | 2 | short unstressed word swallowed in fast speech |
| чи → чим | 2 | first sound of the next word «можна» attached |
| піп → і | 2 | rare word inside the name «Піп Іван» |
| покажи → покажемо | 2 | morphology: another form of the same verb |
| мені → не | 2 | short word, part of the merge «покажи мені» |
| колибі → колимі | 2 | similar labial sounds [б]/[м], known place name chosen |
| вийти → вийте | 2 | morphology: unstressed [и]/[е] in the ending |
| з → зверховини | 2 | preposition merged with «Верховини» |

Most errors are **word-boundary errors** (short words merged with neighbours) and
**morphology** (another form of the same word); dialect words are replaced with similar
known words.

**How the prompt works.** `make_prompt()` joins the lexicon words into one string,
`get_prompt_ids()` turns it into tokens, and `load_asr()` passes them to `generate(prompt_ids=...)`.
Whisper reads them after the `<|startofprev|>` token as the previous part of the conversation and
becomes more likely to choose these words. The model is **not trained**, only the decoder input
changes. The prompt contains only lexicon words, never test phrases.

![Prompt architecture](reports/figures/prompt_architecture.png)

| System | WER | CER | KWR | RTF | S | D | I |
|---|---|---|---|---|---|---|---|
| whisper-base | 0.608 | 0.207 | 0.212 | 0.639 | 244 | 37 | 18 |
| whisper-base + prompt | 0.598 | 0.215 | **0.495** | 0.681 | 210 | 44 | **40** |

<img src="reports/figures/05_keywords.png" alt="Keyword recall" width="500">

*Share of recognised keyword occurrences without (grey) and with the prompt (blue).*
The prompt more than doubled KWR (21 % → 50 %): «Піп Іван» 0 → 100 %, «плай» 33 → 92 %,
«ватри» 33 → 100 %. But insertions doubled (18 → 40), so WER fell by only 1 pp and CER rose.
«полонині» got worse (33 → 17 %), and words with **ґ** were never recognised even with the prompt
(the model writes г). Each keyword occurs only 3–12 times, so per-word conclusions are tentative.

## 6. Fine-tuning

whisper-base was fine-tuned on the training speakers with a frozen encoder:
52.0M of 72.6M parameters are trained, one epoch takes ≈100 s on CPU.

| Epoch | train loss | val loss | val WER |
|---|---|---|---|
| 0 | – | 1.911 | 0.697 |
| 1 | 1.060 | 0.603 | 0.455 |
| 2 | 0.217 | 0.284 | 0.318 |
| 3 | 0.062 | 0.213 | 0.212 |
| 4 | 0.020 | 0.165 | 0.152 |
| 5 | 0.012 | 0.145 | 0.167 |
| 6 | 0.009 | 0.123 | 0.167 |
| 7 | 0.003 | 0.128 | 0.167 |
| 8 | 0.002 | 0.124 | **0.136** |

![Learning curves](reports/figures/06_learning_curves.png)

*Learning curves (left axis: loss, right axis: val WER, grey line: best epoch).* Epochs 0–3 are
underfitting: all curves drop fast. From epoch 4 val WER reaches a plateau (0.15–0.17); the best
value 0.136 is at epoch 8, which is saved. Train loss goes almost to zero (0.002), so the model
memorised the training recordings, but val loss does not rise, so there is no explicit overfitting.
The decision is made by val WER, not val loss (their minima differ: epoch 8 vs 6). val WER is
optimistic because validation uses the same speakers and phrases as training.

## 7. Evaluation after fine-tuning and experiment E13

| System | WER | 95 % CI | CER | KWR | S | D | I |
|---|---|---|---|---|---|---|---|
| whisper-base | 0.608 | 0.548–0.669 | 0.207 | 0.212 | 244 | 37 | 18 |
| whisper-base + prompt | 0.598 | 0.497–0.736 | 0.215 | 0.495 | 210 | 44 | 40 |
| fine-tuned | **0.045** | 0.020–0.073 | 0.025 | **0.949** | 20 | 1 | 1 |

| System | WER s02 | WER s05 | KWR s02 | KWR s05 |
|---|---|---|---|---|
| whisper-base | 0.695 | 0.433 | 0.106 | 0.424 |
| whisper-base + prompt | 0.713 | 0.366 | 0.424 | 0.636 |
| fine-tuned | 0.058 | 0.018 | 0.924 | 1.000 |

![Before and after](reports/figures/07_before_after.png)

*WER with 95 % bootstrap CI and KWR.* The CI of the fine-tuned model does not overlap the others,
so the improvement is reliable; the base and prompt CIs overlap almost completely, so the prompt
effect may be random (for s02 it even made WER worse: 0.695 → 0.713). The test WER (4.5 %) is lower
than val WER (13.6 %) because test speakers read the same phrases the model was trained on.

**Forgetting check** on 10 literary control phrases: WER 0.509 → 0.482, CER 0.147 → 0.155.
No catastrophic forgetting, most likely thanks to the frozen encoder and the low learning rate.

**Prompt vs fine-tuning:** fine-tuning reduced WER by 56 pp, the prompt by 1 pp; the prompt is
instant, fine-tuning took ≈15 min on CPU plus data collection, but only fine-tuning gives quality
usable for voice commands.

### Experiment E13: dialect model

| Model | Params, M | WER | 95 % CI | CER | KWR | RTF |
|---|---|---|---|---|---|---|
| whisper-base | 74 | 0.608 | 0.548–0.669 | 0.207 | 0.212 | 0.64 |
| whisper-base, fine-tuned (mine) | 74 | **0.045** | 0.020–0.073 | 0.025 | **0.949** | 0.66 |
| whisper-small | 244 | 0.331 | 0.281–0.385 | 0.109 | 0.414 | ≈2.1 |
| whisper-small-ukr-dialects | 244 | 0.224 | 0.173–0.267 | 0.055 | 0.566 | ≈2.1 |

![E13](reports/figures/07b_e13_dialect_model.png)

*Grey: base models, blue: my fine-tuned model, orange: the dialect model.* Plain whisper-small is
added to separate the effect of model size from dialect training. Size alone reduces WER from
60.8 % to 33.1 %; dialect training at the same size reduces it by another 10.7 pp (to 22.4 %),
and the CIs do not overlap. My fine-tuned whisper-base is far better on scenario phrases (4.5 %)
because it was trained on them, while the dialect model is likely more robust to new phrases.
Small models run slower than real time on CPU (RTF ≈2.1).


## 8. Intent classifier and demo app

The classifier (`src/intent.py`) uses TF-IDF over character 2–4-grams and logistic regression,
so different word forms («колибу», «колиба») share features. If the top probability is below
`MIN_P = 0.30`, the intent is `unknown` and the app asks to repeat.

| Input text | WER | Intent accuracy |
|---|---|---|
| reference text | 0 | **1.000** |
| whisper-base | 0.608 | 0.822 |
| whisper-base + prompt | 0.598 | 0.844 |
| fine-tuned | 0.045 | **0.967** |

![Intents](reports/figures/08_intents.png)

*Left: intent accuracy by input; right: confusion matrix of whisper-base (row: true intent,
column: predicted).* On the reference text the classifier is perfect, so all errors come from ASR.
Intents are never confused with each other: all 16 errors of whisper-base go to `unknown`, i.e. the
classifier refuses rather than choosing a wrong action. `route_hoverla` suffers most (6 of 9 to
`unknown`) because the base model mishears «Говерла».

<img src="reports/figures/app_screenshot.png" alt="App" width="400">

Live test of the app (fine-tuned model):

| # | Said | Recognised | Intent (p) | Correct |
|---|---|---|---|---|
| 1 | Скільки годин іти на Говерлу | Скільки годин іти на Говерлу | route_hoverla (0.72) | ✓ |
| 2 | Виклич гірських рятувальників | Виклич гірських рятувальників | emergency (0.72) | ✓ |
| 3 | Чи можна переночувати в колибі | Чи можна переночувати в колибі | find_hut (0.72) | ✓ |
| 4 | Хочу найняти леґіня провідником | Хочу найняти леґіня провідником | find_guide (0.77) | ✓ |
| 5 | Чи можна дійти на Піп Іван за один день | Чи можна дійти на Піп Іван за один день | route_pip_ivan (0.75) | ✓ |
| 6 | Чи далеко звідси до колиби *(new)* | Чи додалай ґазвіці до колиби | unknown (0.17) | ✗ |
| 7 | Яким плаєм краще йти на Піп Іван *(new)* | Як плайом крошчей на Піп Іван | route_pip_ivan (0.58) | ✓ |
| 8 | Хочу ввечері розпалити ватру *(new)* | Хочу в вечері розпалити ватру | campfire (0.63) | ✓ |
| 9 | Шукаю ґазду який здає кімнату *(new)* | Чи каю ґазду якийсь до якімнату | unknown (0.27) | ✗ |
| 10 | Покажи дорогу на Говерлу *(new)* | Покажи дорову на Говерлу | route_hoverla (0.56) | ✓ |

All 5 scenario commands are recognised word for word; only 3 of 5 new formulations get the right
intent. The classifier often rescues a command by a surviving keyword («Піп Іван», «ватру»).
ASR takes 1.4–1.8 s per command (RTF ≈0.3), intent classification ≈1 ms.

## Forecast

Recorded before the baseline evaluation.

1. **Expected WER:** whisper-base 50–70 %, whisper-large-v3-turbo 15–30 %,
   w2v-bert-uk 20–35 %. whisper-base is small and weak on Ukrainian; large-v3-turbo
   has a much larger encoder; w2v-bert-uk is trained on Ukrainian but has no language
   model and may misspell rare dialect words.
2. **Hardest keywords:** «ґазда» and «леґінь» (rare words, the letter ґ is likely to be
   written as г), «Піп Іван» (two words, «піп» may be recognised as a common word or merged).
3. **Test speaker with higher WER:** s05 – clipping in 10 of 40 recordings, a wide SNR
   range, and only one female speaker (s01) in the training set.
4. **Effect of fine-tuning:** a moderate improvement of whisper-base, about 10–20 pp WER,
   mostly on keyword spelling; the encoder is frozen and the training set is very small
   (65 recordings, 2.6 min of speech).

## 9. Error analysis and conclusions

### Three errors of the fine-tuned system

| | s02_i03_2_t1 | s02_i10_3_t1 | s02_i07_1_t2 |
|---|---|---|---|
| Reference | Чи позначений цей плай фарбою | Потрібна допомога на плаю біля Говерли | Знайди леґіня для походу в гори |
| whisper-base | Чипо значеней цей плай файдомир. | Потім надупомога нампла як бідео вверли. | Найдилагіння для походу вора. |
| Fine-tuned | Чи пустить найкрасивіша плай фармю | Подзвідно до полонина плайок біля Говерли | Чи найближча для походу в гори |
| Intent | find_trail → unknown | emergency → unknown | find_guide → unknown |
| What is heard | fast, quiet (1.98 s, peak 0.22) | quiet (peak 0.22), unclear start | very fast take 2 (1.51 s for 6 words) |
| Cause | decoder inserts fragments of other training phrases | rare form «плаю», unclear start filled with familiar fragments | keyword «леґіня» lost in fast speech, «Чи найближча» inserted |
| Fix | speed/volume augmentation, loudness normalisation | more varied phrases with all keyword forms, unfrozen encoder | speed augmentation, more examples of «леґінь» |

In all three cases the base model heard the sound closer to the truth than the fine-tuned model,
which fills uncertain parts with memorised fragments of the 30 training sentences.

### Forecast vs results

| Forecast | Result | |
|---|---|---|
| whisper-base WER 50–70 % | 60.8 % | ✓ |
| large-v3-turbo WER 15–30 % | 15.2 % | ✓ |
| w2v-bert-uk WER 20–35 % | 18.7 % | better than expected |
| ґ-words and «Піп Іван» are the hardest | never recognised by whisper-base without the prompt | ✓ |
| s05 has the higher WER | s02 is harder (fast second take) | ✗ |
| fine-tuning gives −10–20 pp | −56 pp (test phrases were seen in training) | ✗ |

### Conclusions

1. Among the baseline models, whisper-large-v3-turbo has the lowest WER (15.2 %) but RTF 10.1 on CPU;
   w2v-bert-uk (WER 18.7 %, RTF 0.95) is the best quality/speed trade-off.
2. The vocabulary prompt raised keyword recall of whisper-base from 21.2 % to 49.5 %, but WER fell by
   only 1 pp and insertions doubled (18 → 40).
3. Fine-tuning whisper-base with a frozen encoder on 65 recordings (2.6 min) reduced test WER from
   60.8 % to 4.5 % (95 % CI 2.0–7.3 %), raised KWR to 94.9 % and intent accuracy to 96.7 %, with no
   catastrophic forgetting (control WER 50.9 % → 48.2 %).
4. Test phrases coincide with training phrases, so this reflects generalisation to new voices, not to
   new phrases: live, all 5 scenario commands were correct but only 3 of 5 new formulations.
5. Dialect training reduced WER of whisper-small from 33.1 % to 22.4 %, but my fine-tuned
   whisper-base (4.5 %) was better on scenario phrases.

