# Scrawl: local OCR for messy handwriting and structured documents

<p>
<img src="https://img.shields.io/badge/Python-3.9--3.11-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.9-3.11" />
<img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch" />
<img src="https://img.shields.io/badge/TrOCR-FFD21E?style=flat-square&logo=huggingface&logoColor=black" alt="TrOCR" />
<img src="https://img.shields.io/badge/ONNX_Runtime-005CED?style=flat-square&logo=onnx&logoColor=white" alt="ONNX Runtime" />
<img src="https://img.shields.io/badge/Runs-offline-2ea44f?style=flat-square" alt="Runs offline" />
<img src="https://img.shields.io/badge/License-MIT-blue?style=flat-square" alt="MIT licence" />
</p>

Reads handwritten notes, typed letters and forms. It returns plain text and structured data: lines with
confidence, `Label: value` fields, tables, and typed values such as dates, doses, blood pressure, phone
numbers and emails. **Everything runs on this computer.** No GPU is needed, nothing is uploaded, and the
web UI loads nothing from the internet.

**Contents:** [Quick start](#quick-start) · [Command line](#command-line) · [Python](#python) · [How it works](#how-it-works) · [Measured accuracy](#measured-accuracy) · [Terrible handwriting](#getting-the-most-out-of-terrible-handwriting) · [Limits](#limits) · [Credits and licences](#credits-and-licences)


| Part | Engine |
|---|---|
| Handwriting, **Accurate** (default) | Microsoft [TrOCR](https://huggingface.co/microsoft/trocr-base-handwritten) base-handwritten (PyTorch, CPU), cross-checked with SimpleHTR |
| Handwriting, **Fast** | [SimpleHTR](https://github.com/githubharald/SimpleHTR) line model (TensorFlow, IAM-trained), plus the accuracy boosters below |
| Reconstructing unclear words (Accurate mode) | [Bio_ClinicalBERT](https://huggingface.co/emilyalsentzer/Bio_ClinicalBERT), a clinical language model, together with TrOCR |
| Second opinion on handwriting (optional) | A vision-language model on a **local** server (Ollama, LM Studio, mlx-vlm, vLLM), e.g. Qwen2.5-VL 7B |
| Alternative reader instead of TrOCR (optional) | [MinerU](https://github.com/opendatalab/MinerU) as a **local** service: layout, tables, OCR and its 1.2B vision model |
| Printed text and text detection | RapidOCR (PaddleOCR PP-OCRv4 via ONNX Runtime, models bundled in the pip wheel) |
| PDFs | pypdfium2 (each page rendered at 200 dpi) |

## Quick start

```bash
./setup.sh
```

```bash
.venv/bin/python server.py
```

Then open http://127.0.0.1:8765. Drop in a scan, photo or PDF, or click one of the samples.

* **Accurate / Fast:** Accurate (TrOCR) is the default and roughly halves the errors on real-world
  handwriting. It takes about 1 minute per handwritten page on a 4-core CPU. Fast (SimpleHTR) takes about
  10–20 s.

* **Boxes on the page:** purple is handwriting, teal is printed text. Hover or click one to find its line.
* **Lines tab:** dotted words were hard to read. Click one to pick an alternative, or use ✎ to correct
  the line. Fields and tables update as you edit.
* **Text tab:** shows the page laid out like the document. Titles and section headers become headings,
  form fields become `Label: value` (side by side as on the paper), and tables stay in place. Free-text
  lines are joined into paragraphs, and a handwritten answer that runs onto a second line stays with its
  field. Handwritten parts are coloured and low-confidence parts are underlined. Click any part to find
  it on the page. "Plain text" shows the same as text.
* **Downloads:**
  * Formatted document (HTML, printable)
  * Formatted text (TXT)
  * Markdown
  * CSV (one row per line)
  * The full JSON, which includes the formatted blocks as `document`
* **Vocabulary tab:** a clinical vocabulary is built in. Add your own names, facilities and jargon here
  (see the tips below).

### Hardware: GPU and CPU threads

`./setup.sh` detects the machine and installs the matching builds:

| Machine | TrOCR (handwriting) | Text detection and printed text | SimpleHTR |
|---|---|---|---|
| NVIDIA GPU (Linux, or Windows via WSL2) | GPU (CUDA) | GPU (onnxruntime-gpu) | CPU |
| AMD GPU with ROCm (Linux) | GPU (ROCm) | CPU | CPU |
| Apple Silicon Mac | GPU (Metal) | CPU | CPU |
| Intel GPU (Arc and similar), on request: `GPU=intel ./setup.sh` | GPU (XPU) | CPU | CPU |
| No GPU | CPU | CPU | CPU |

* **Detection:** at start-up the best device is picked automatically. The web UI's status line shows
  where handwriting runs; hover over it for every engine.
* **CPU threads:** every engine uses all CPU threads (PyTorch, ONNX Runtime, TensorFlow, OpenCV and
  numpy).
* **Why SimpleHTR stays on the CPU:** TensorFlow's GPU build needs different CUDA libraries from
  PyTorch's. SimpleHTR is the smallest model, so this costs little.
* **Overrides:**
  * `GPU=nvidia|amd|intel|apple|cpu ./setup.sh` forces a build, and `TORCH_INDEX=<url>` picks another
    PyTorch build (e.g. a different CUDA version).
  * `SCRAWL_THREADS=8` uses fewer CPU threads. On machines with hyper-threading, the real core count can
    be as fast.
  * `SCRAWL_DEVICE=cpu` (or `cuda:1`, `mps`, ...) forces the PyTorch device.

On the 2-core / 4-thread laptop this was built on, using all 4 threads made text detection 2.3× faster
(4.0 s to 1.7 s per page). TrOCR stayed about the same there, because its 2 real cores were already busy.

### Optional: a local vision-language model (best on an Apple Silicon Mac or a GPU machine)

A vision-language model reads each handwritten line as an independent second reader. On a Mac (e.g. M1 Pro,
32 GB):

```bash
brew install ollama
```
```bash
ollama serve
```
```bash
ollama pull qwen2.5vl:7b
```

Scrawl finds it automatically at `http://127.0.0.1:11434`; the web UI's status line shows "Vision model:
qwen2.5vl:7b at ...". To use another server or model, set `SCRAWL_VLM_URL`, `SCRAWL_VLM_MODEL` and
`SCRAWL_VLM_API` (`ollama` or `openai` for OpenAI-compatible servers such as LM Studio, mlx-vlm or vLLM).

* **Privacy:** only servers on this machine or the private network are accepted. A public address is
  refused unless `SCRAWL_VLM_ALLOW_REMOTE=1`, which would send documents off the network.
* **It never sees TrOCR's reading,** but gets the field label as a hint ("answer to 'Provisional
  Diagnosis'").
* **Line by line:** its reading becomes the main reading unless TrOCR finds it clearly incompatible with
  the image. On a real referral letter, correct readings that TrOCR had got wrong scored between −21 and
  +9 against TrOCR's own reading, while invented text scored −32 or worse. Hence the cut-off of 25
  (`vlm_veto`).
* **Every change it makes is flagged check, with the other reading shown.** The same measurements showed
  why: plausible wrong readings fit the image just as well as true corrections. The wrong eye ("RE" for
  "LE") scored −6, a similar doctor's name −7, a swapped digit −17. So a person decides. Lines both readers
  agree on are marked **2 readers agree**.
* **Whole-page prediction:** the model also gets the whole page together with what the OCR read, and
  returns every field, including ones the OCR missed.
  * **It never changes the text.** Values that match the OCR confirm it.
  * **Everything else becomes a suggestion**, tied to the line it would replace and saying whether it
    fits the handwriting. In the web UI one click on **Accept** applies it as a reviewed edit.
  * In the TXT, Markdown and HTML downloads, suggestions are listed separately as "not applied, please
    check".
* **Testing so far:** tested with simulated models on the referral letter. A correct line reader cut the
  handwriting errors from 18 to 2 characters (of 160), every change flagged. An inventing one changed
  nothing. How much a real model helps has to be measured on the Mac.
* **Switching it off:** use `--no-vlm` for both steps, or stop the server.

### Optional: MinerU engine (local; for the Mac or a GPU machine)

[MinerU](https://github.com/opendatalab/MinerU) is a document parser. It finds the page layout, reading order
and tables, reads printed text, and at its **Standard** tier reads every text block with its own 1.2B
vision-language model. Scrawl can use it **instead of TrOCR**: the toolbar then shows **TrOCR | MinerU**, and
you switch per document. It runs on your machine, so pages never leave it.

On the Mac (one terminal for MinerU, one for Scrawl):

```bash
./setup_mineru.sh               # once: MinerU 4.1.7 in .venv-mineru, plus about 2 GB of models
./mineru_server.sh              # leave running: MinerU on http://127.0.0.1:8766
.venv/bin/python server.py      # second terminal, then open http://127.0.0.1:8765 and choose MinerU
```

On the command line, use `--engine mineru`. To compare the two readers on the bundled samples:

```bash
.venv/bin/python tests/eval_samples.py --engine local
.venv/bin/python tests/eval_samples.py --engine mineru
```

* **Privacy:**
  * Scrawl only talks to MinerU on this machine or the private network, and refuses upload or result
    links that point anywhere else.
  * The scripts switch MinerU's usage statistics off and forbid downloads while reading.
  * MinerU keeps uploaded pages and results for **10 minutes** instead of its default 24 hours.
  * Uploads and MinerU's working copies stay in `vendor/mineru-home`, which git ignores. The working
    folder is emptied every time MinerU starts.
* **Hardware:**
  * An Apple Silicon Mac with 16 GB or more runs the Standard tier on its GPU (Metal).
  * On this project's 2-core, 7 GB test laptop, one page didn't finish in 20 minutes, so the run was
    stopped. Small machines can use `./setup_mineru.sh basic` and `./mineru_server.sh basic`, which give
    layout and printed OCR only, without the vision model.
* **What changes with MinerU:**
  * MinerU locates blocks, not lines. Scrawl cuts each block into rows at the gaps in the ink and shares
    the words out by the words written on each row. On `sample_2.png`, 69 of 78 words land on their
    own row.
  * Titles and tables come from MinerU.
  * A line counts as handwritten only when its ink is coloured, so black-ink handwriting shows as
    "printed".
  * MinerU reports no confidence.
  * TrOCR's settings (mode, Dictionary, Accurate/Fast) and the context, vision-model and whole-page
    passes don't apply.
* **Accuracy: not measured yet.** MinerU is built for printed documents and its documentation doesn't
  mention handwriting. Run the comparison above on the Mac and judge with your own forms.

### Optional: Azure cloud engine (sends documents to Microsoft)

Instead of reading on this computer, Scrawl can send each page to **Azure AI Document Intelligence**
(`prebuilt-layout`). Azure returns:
* the text, marked handwritten or printed;
* label/value pairs, tables and ticked checkboxes.

Scrawl turns these into the same fields, tables, formatted text and downloads as the local engine.

**Patient documents leave your machine and network.** Only use it where your data-protection
arrangements allow: a data processing agreement with Microsoft, an approved Azure region, and Kenya Data
Protection Act rules for sensitive (health) data.

1. In the Azure portal, create an **Azure AI Document Intelligence** resource in a region you are
   allowed to use. The free tier is limited, for example 4 MB per file; pages are sent as JPEG, about
   1 MB.
2. Put its endpoint and key in `azure.json` in the project folder. This file is in `.gitignore`, so it
   won't be committed:

   ```json
   {"endpoint": "https://<your-resource>.cognitiveservices.azure.com/", "key": "<key>", "model": "prebuilt-layout"}
   ```

   Or set `SCRAWL_AZURE_ENDPOINT`, `SCRAWL_AZURE_KEY` and optionally `SCRAWL_AZURE_MODEL` (`prebuilt-read`
   is cheaper, text only).
3. Start the server.
   * The toolbar shows **TrOCR / Azure cloud** with Azure selected, plus a banner saying pages are sent
     to Microsoft.
   * Switch to **TrOCR** (or **MinerU**) to keep a document on the machine.
   * On the command line, `--engine azure|local|auto` does the same; auto means Azure when it's
     configured.

Notes:
* The key is only ever sent to Azure AI services addresses (`*.cognitiveservices.azure.com` and similar).
* In Azure mode the local extras don't apply: dictionary correction, clinical context, vision model.

### Optional: Google Document AI cloud engine (sends documents to Google)

Scrawl can also send each page to **Google Cloud Document AI**. What comes back depends on the processor
you create:

| Processor | Returns | List price per 1,000 pages |
|---|---|---|
| **Enterprise Document OCR** | Text and layout. With its font-style add-on, every word is marked handwritten or printed. | about US$1.50, plus about US$6 for the add-on |
| **Form Parser** | Text and layout, plus label/value pairs, tables and checkboxes | about US$30 |

These are list prices seen in November 2026; check
[Google's pricing page](https://cloud.google.com/document-ai/pricing). Google Cloud needs a billing account
with a card, and new accounts get a US$300 trial credit.

**Patient documents leave your machine and network.** The same rules apply as for Azure: a data processing
agreement with Google, an approved location (`eu` or `us`), and Kenya Data Protection Act rules for health
data. Try it on sample or anonymised forms first.

1. In the Google Cloud console, pick a project with billing and enable the **Cloud Document AI API**.
2. Go to **Document AI > Processors > Create processor**. Choose **Enterprise Document OCR** or **Form
   Parser**, with location `eu` or `us`. Copy the processor's **Prediction endpoint**.
3. Go to **IAM & Admin > Service accounts** and create one with the role **Document AI API User**. Under
   **Keys > Add key > JSON**, download its key. Save it as `google-key.json` in the project folder, which
   `.gitignore` covers, and treat it like a password.
4. Create `google.json` in the project folder (also in `.gitignore`):

   ```json
   {"endpoint": "https://eu-documentai.googleapis.com/v1/projects/<project>/locations/eu/processors/<processor-id>:process",
    "credentials": "google-key.json"}
   ```

   Or set `SCRAWL_GOOGLE_ENDPOINT` and `SCRAWL_GOOGLE_CREDENTIALS`. Without a key file, the credentials
   from `gcloud auth application-default login` are used.
5. Restart the server and choose **Google cloud** in the toolbar, or use `--engine google`.
   * Google is never picked automatically.
   * The banner says pages are sent to Google.

Notes:
* **Where things are sent:**
  * The key only goes to Google's sign-in service (`oauth2.googleapis.com`).
  * Pages only go to `https://…documentai.googleapis.com`.
  * A key file that names any other sign-in address is refused.
* **Handwriting flag:**
  * Scrawl asks the OCR processor for the font-style add-on. `SCRAWL_GOOGLE_STYLE_INFO=0` turns it off.
  * When the add-on is off, or with Form Parser (which doesn't take it), a line counts as handwritten only
    when its ink is coloured.
* **Form Parser:** its label/value pairs, tables and checkboxes replace Scrawl's own layout rules.
* **Tested so far:** only against a stand-in server that mimics Google's sign-in and Document AI
  replies, for both processor types, plus the refusals. The first run against real Google is still to
  come.

### Optional: Mindee cloud engine (free 14-day trial, no card; sends documents to Mindee)

Mindee's trial gives **200 pages over 14 days**, with no credit card. That's enough to compare it with
the local engine and Azure on sample or anonymised forms. Mindee says documents aren't used for training,
and that results are kept for up to 24 hours. A BAA (health-data agreement) is only offered to enterprise
customers, so **don't use the trial for real patient data**.

1. Sign up at app.mindee.com and create a model. Either kind works, and Scrawl detects which one it is:
   * an **OCR model** (Models → Create → Document Utilities → OCR) returns every word with its position;
   * an **Extraction model** (your own field list, e.g. patient name, diagnosis, treatment plan) returns those
     fields with confidence and location, plus the full raw text.

   An extraction model **interprets** the page to fill its fields. In testing it filed "Referred by:
   Philip" under "Doctor name" and reformatted a date. So check field values against the raw text, which
   is shown as the plain text.

   Copy the model's **ID**, then under **Settings → API Keys** create a key (`md_...`).
2. Put the key and model ID in `mindee.json` in the project folder (it's in `.gitignore`):

   ```json
   {"key": "md_...", "model_id": "<model id>"}
   ```

   Or set `SCRAWL_MINDEE_KEY` and `SCRAWL_MINDEE_MODEL_ID`.
3. Restart the server and choose **Mindee cloud** in the toolbar, or use `--engine mindee`.
   * Mindee is never picked automatically.
   * The banner says pages are sent to Mindee.

**How Scrawl handles Mindee's output (OCR model):** it returns words with positions, but no lines,
confidence or handwriting flag. So Scrawl:
* joins the words into lines;
* marks a line handwritten when its ink is mostly coloured pen;
* builds fields, tables and formatted text the same way as for the local engine.

### Command line

```bash
.venv/bin/python ocr.py note.jpg                          # text to stdout
.venv/bin/python ocr.py form.pdf --format json -o form.json
.venv/bin/python ocr.py form.pdf --format html -o form.html  # formatted, printable
.venv/bin/python ocr.py scans/*.png --format md -o out/    # one file per input
.venv/bin/python ocr.py note.jpg --mode handwriting --overlay boxes.png
```

The main options:

* `--mode auto|handwriting|printed`
* `--lexicon-strength 0..6` (default 3)
* `--printed-threshold` (default 0.9)
* `--engine auto|local|mineru|azure|google|mindee`:
  * `local` is TrOCR.
  * `mineru` is the local MinerU service.
  * `azure`, `google` and `mindee` send pages to that service.
  * `auto` uses Azure only when it's configured, and never MinerU, Google or Mindee.
* `--fast`: SimpleHTR instead of TrOCR
* `--no-context`: skip reconstructing unclear words from the surrounding text
* `--no-vlm`: don't ask a local vision-language model even if one is running
* `--no-tta`: with `--fast`, faster still
* `--no-rescue`

Run `--help` for the full list.

### Python

```python
from scrawl import Scrawl, Options
engine = Scrawl()                       # load once (about 15 s), reuse for many pages
result = engine.read_file('form.png', Options(mode='auto'))
page = result['pages'][0]
page['text'], page['fields'], page['tables'], page['entities'], page['lines']
```

## How it works

1. **Clean the page:** divide out shadows and paper colour, then erase ruled lines, form underlines and
   table borders. Pen strokes that cross those lines are kept.
   * **Pen layer:** when a page has coloured ink (forms printed in black, filled in with a blue pen), it
     is split into a print layer and a pen layer, and each is read separately. The answers no longer get
     mixed up with labels, dotted lines and boxes. Stamps are coloured too; they are skipped because
     their text is tilted.
2. **Find text:** use RapidOCR's detector with lowered thresholds, so faint scrawl is still found. The page
   is straightened using the angle of the detected lines.
3. **Printed or handwritten?** In auto mode each box is first read by the printed-text model:
   * Confident readings are kept.
   * The rest go to SimpleHTR, along with uncertain "printed" boxes that continue a handwritten line.
   * A printed `Label:` fused with a handwritten answer in one box is split at the gap.
4. **Handwriting:**
   * Boxes on the same line are merged, and ink the detector missed is rescued.
   * Each line is cropped, with neighbouring lines' ink removed and letters cut by the box edge kept whole.
   * The crop is rescaled to the resolution SimpleHTR was trained on, and very wide word gaps are
     narrowed.
   * **Accurate mode:** TrOCR reads every handwritten line. When it is unsure (it tends to invent words
     for stamps and scribbles), the reading falls back to SimpleHTR or the printed model. When TrOCR and
     SimpleHTR agree, the line is marked as such. Readings from the other models stay available as
     alternatives in the Lines tab.
   * **Vocabulary steering (both readers):**
     * Each word the reader is unsure of, or that isn't a known word, is compared with nearby words: the
       English dictionary, the built-in clinical vocabulary (`vocab/medical_terms.txt`, about 800
       diagnoses, drugs, abbreviations and form terms) and your `vocab/custom_words.txt`.
     * Badly mangled long words are also matched against clinical words that merely look alike, so
       "opportunationology" reaches "ophthalmology".
     * The reader then scores each candidate against the image: TrOCR by how likely it finds that exact
       line, SimpleHTR through its character probabilities. A known word wins only when the handwriting
       supports it. Clinical and custom words get a small extra preference.
     * Short capitalised abbreviations (LE, BP, TSC) are left alone. In Accurate mode, names from the
       general dictionary are never offered, so a patient's name isn't turned into a place name.
   * Two boosters run on top of SimpleHTR, which is otherwise unchanged:
     * **Extra passes (test-time augmentation):** the line is read at three stroke thicknesses and the
       per-character probabilities are averaged.
     * **Dictionary correction:** each word is compared with nearby dictionary words (~100k English words
       plus your vocabulary). Each candidate is scored by how well the network's output supports it. A
       dictionary word wins only when the pixels allow it, so names and numbers that are read clearly are
       left alone.
5. **Reconstructing unclear words from context** (Accurate mode):
   * **Which words:** after the page is read, handwritten words that aren't real words, or that TrOCR was
     unsure of, get a second look.
   * **Candidates:** similar dictionary and clinical words, plus words the clinical language model
     (Bio_ClinicalBERT) expects there. Its context is the field label and the lines around the word.
   * **Scoring:** each candidate is scored on three things: how well it matches the handwriting (TrOCR),
     whether it's a known word, and how well it fits the sentence (Bio_ClinicalBERT).
   * **Safety:**
     * Names (any field labelled name, doctor, signature…), numbers, dates and short abbreviations are
       never guessed.
     * A medicine name that only context favours is shown as a suggestion and not filled in.
   * **In the Lines tab:** reconstructed words are shown in *wavy italic* with the original reading, and
     suggestions are dashed.
6. **Structure:**
   * Rows and reading order.
   * Fields: `Label: value` inline, in the next cell or on the line below, and a printed caption
     followed by handwriting even without a colon.
   * Tables: aligned columns, but not label/answer layouts or question rows.
   * Typed values.
7. **Formatting** (`scrawl/document.py`): headings (larger or all-capital printed lines), field rows,
   paragraphs and tables in reading order. These are rendered as text, Markdown, HTML and in the web UI.

### Measured accuracy

Character error rate (share of characters wrong).

**A real scanned medical claim form and referral letter.** These have blue-pen handwriting, including a
doctor's cursive, over a black printed form. The test is 20 handwritten fields, 232 characters, with ground
truth typed by hand. They are not bundled because they contain patient data.

| Setup | Errors | Time per form page |
|---|---|---|
| SimpleHTR, first version | 51% | ~10–20 s |
| Fast: pen layer and better engine choice | 38% | 12–24 s |
| Accurate: plus TrOCR | 22% | 64–82 s |
| Accurate: plus clinical vocabulary steering TrOCR | 17.2% | 79–96 s |
| **Accurate: plus context reconstruction (Bio_ClinicalBERT)** | **15.9%** | about the same; page 3 measured 92 s with it, 115 s without (run-to-run noise) |

The context step's one change on this PDF was "pentment" → "patient". It made no change on the sample
pages (2.3% either way).

**Bundled handwritten sample pages** (`tests/eval_samples.py`). These are clean, IAM-style writing:

| Setup | sample_1 | sample_2 | overall |
|---|---|---|---|
| SimpleHTR without boosters | 8.6% | 3.6% | 4.8% |
| Fast: SimpleHTR with extra passes and dictionary correction | 6.5% | 2.9% | 3.8% |
| **Accurate: TrOCR + SimpleHTR** | 2.9% | 2.2% | **2.3%** |

`samples/form_mixed.png` is a tilted, unevenly lit printed form with handwritten answers. It comes out
fully correct: 9 fields, 1 table and 8 typed values.

## Getting the most out of terrible handwriting

* **Capture:** scan at 300 dpi, or photograph flat in even light, filling the frame. Dark ink beats
  pencil.
* **Add your vocabulary:** put the words you expect in `vocab/custom_words.txt` (or the Vocabulary tab).
  Clinical terms and common drugs are built in, so focus on what's specific to you: doctors' and common
  patient names, facility names, local brand names, in-house abbreviations.
* **Pen colour:** forms filled in with a blue or black pen on a black-printed form read best in blue,
  because the pen layer can then separate them.
* **Force the mode:** use **Handwriting** mode for pages that are all handwriting, so a confident but
  wrong printed reading can't win.
* **Tune the dictionary:** raise **Dictionary** (4–6) for prose full of ordinary words. Lower it (1–2)
  for lists of names and codes.
* **Check the Lines tab:** the confidence bars show which lines need a human look.

## Limits

* **English handwriting models.** Both TrOCR and SimpleHTR were trained on English handwriting (IAM).
  Doctors' cursive is still hard: about 1 in 5 characters is wrong on the test form, so check the Lines
  tab.
* **Characters in boxes.** Digits written one per box (dates, IDs) are often only partly read.
* **Limited characters in Fast mode.** SimpleHTR can only produce
  `A–Z a–z 0–9` and `space ! " # & ' ( ) * + , - . / : ; ?`. Printed text has the full character set.
* **Commas and quotes get dropped.** Small punctuation in handwriting is often missed.
* **Multi-column layouts read across.** Reading order runs row by row, so magazine-style columns are
  interleaved.
* **Speed:**
  * Accurate: about 1 minute per handwritten page (about 3 s per handwritten line). Printed pages stay
    fast.
  * Fast: about 10–20 s per page.
  * Memory: about 3 GB with both models loaded.

## Next step: train on your own handwriting

SimpleHTR can be fine-tuned. Collect line images with their transcriptions in IAM format and see
`vendor/SimpleHTR/README.md`, "Train model on IAM dataset". Copy the resulting checkpoint into
`models/line/`. A few hundred lines from the writers you care about usually help more than any setting.

## Credits and licences

Scrawl's own code is released under the [MIT licence](LICENSE). The models and components it uses have their own licences:

* [SimpleHTR](https://github.com/githubharald/SimpleHTR) by Harald Scheidl (MIT). Its code and
  pretrained line model are downloaded by `setup.sh`, pinned to the tested commit.
* `samples/sample_1.png` and `samples/sample_2.png` come from Harald Scheidl's
  [HTRPipeline](https://github.com/githubharald/HTRPipeline) (MIT). `samples/form_mixed.png` is generated
  by `tests/make_test_form.py` from them.
* [TrOCR](https://huggingface.co/microsoft/trocr-base-handwritten) by Microsoft (MIT), downloaded by
  `setup.sh`.
* [Bio_ClinicalBERT](https://huggingface.co/emilyalsentzer/Bio_ClinicalBERT) by Alsentzer et al. (MIT),
  trained on MIMIC-III clinical notes, downloaded by `setup.sh`.
* [RapidOCR](https://github.com/RapidAI/RapidOCR) (Apache-2.0) with PaddleOCR PP-OCRv4 models
  (Apache-2.0).
* [MinerU](https://github.com/opendatalab/MinerU) (optional, installed separately by `setup_mineru.sh`)
  uses the MinerU Open Source License: Apache-2.0 with extra terms.
  * A separate commercial licence is needed above 100 million monthly users or USD 20 million monthly
    revenue.
  * An online service built on it must say it uses MinerU.
* The handwriting models were trained on the IAM Handwriting Database, which has its own terms for
  commercial use.

## Layout

```
ocr.py               command line
server.py, web/      local web UI (127.0.0.1 only)
scrawl/              pipeline: hardware (GPU / threads), imaging (incl. pen layer), layout, htr (SimpleHTR),
                     trocr, context (clinical language model), vlm (local vision model), mineru (local
                     MinerU service), azure, google_docai and mindee (cloud engines), ctc, lexicon,
                     printed, structure,
                     document (formatting), export
vocab/               your custom words
vendor/SimpleHTR/    upstream SimpleHTR code (unchanged)
models/line/         SimpleHTR pretrained line model
models/hf/           TrOCR and Bio_ClinicalBERT (downloaded once by setup.sh, then used offline)
samples/, tests/     sample pages, test-form generator and accuracy check
setup_mineru.sh,     optional MinerU engine: install it into .venv-mineru (models in vendor/mineru-home),
mineru_server.sh     and start it
```
