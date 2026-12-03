# Where Does This Hungarian Word Come From?

**Team Winners:** Joy, Radiah, Ellie. Deep Learning, Milestone 2.

Given a single Hungarian word (its lemma), predict which language it came from: **native** (inherited Uralic), **German**, **Slavic** or **Turkic**.
Words come from Hungarian film subtitles (OpenSubtitles); labels come from etymology databases (Wiktionary via kaikki.org, and CLDF).

The Milestone 1 README is in [`README_m1.md`](README_m1.md).

## Milestone 2 hand-in

| What | File |
|---|---|
| **Notebook (runs top to bottom)** | [`teamWinners_milestone2.ipynb`](teamWinners_milestone2.ipynb) |
| Data the notebook uses | `tokens_dataset_updated.csv`, `labeled_words.csv` (in this repo) |
| Report | [`teamWinners_milestone2.pdf`](teamWinners_milestone2.pdf) |

## How to run the notebook

### Option A: Google Colab
1. Open https://colab.research.google.com, then File → Open notebook → GitHub, and pick `inthecrowsnest/DeepLearningProject` → `teamWinners_milestone2.ipynb`.
2. Runtime → Change runtime type → **T4 GPU**.
3. Runtime → **Run all**. It takes about 15 minutes on a T4.

The first code cell clones this repo and installs `transformers`, `peft` and `scikit-learn==1.9.1`. The scikit-learn version is pinned because older versions split the folds differently, which changes the numbers. The submitted outputs come from this Colab run.

The two huBERT fine-tuning experiments (X2, X4) save their predictions to `checkpoints/`. To rerun without retraining them, set `RETRAIN = False` in the setup cell after a first full run.

### Option B: locally
```bash
git clone https://github.com/inthecrowsnest/DeepLearningProject.git
cd DeepLearningProject
pip install -r requirements.txt jupyter
jupyter notebook teamWinners_milestone2.ipynb      # then Kernel → Restart & Run All
```
huBERT is downloaded from Hugging Face on first use. Fine-tuning on a laptop GPU or another library version gives slightly different numbers than the submitted Colab run; the conclusions do not change.

## Setup and results

1,545 words (German 45%, Turkic 24%, native 23%, Slavic 8%). 5-fold cross-validation, grouped by word family so related words never sit on both sides of a split. The primary metric is macro-F1.

| Model | Macro-F1 (mean ± std over 5 folds) |
|---|---|
| Majority class | 0.155 ± 0.000 |
| Length only | 0.401 ± 0.021 |
| B: char 2–4-gram TF-IDF + logistic regression | 0.628 ± 0.012 |
| R0: char-GRU (3 seeds) | 0.608 ± 0.010 |
| X1: frozen huBERT + logistic regression | 0.629 ± 0.016 |
| X2: fine-tuned huBERT, 4 layers (3 seeds) | 0.636 ± 0.023 |
| X4: LoRA on huBERT, 4 layers (3 seeds) | 0.648 ± 0.030 |
| **X3: ensemble of B + X1** | **0.667 ± 0.032** |

The smallest meaningful difference is 0.048 macro-F1. The ensemble beats the M1 char-GRU by more than that (+0.059, better in 5/5 folds); every other difference between models is within it. LoRA is slightly better than full fine-tuning (+0.013, 4/5 folds) while training 0.19% of the weights.

## Repository layout

| File | Purpose |
|---|---|
| `teamWinners_milestone2.ipynb` | **Milestone 2 notebook** |
| `m2_*.ipynb`, `m2_*.pdf` | earlier M2 experiments and their write-ups (huBERT probe, fine-tuning, error analysis, two-class variants) |
| `preprocessing_updated.py` | subtitles → labeled words with counts |
| `tokens_dataset_updated.csv` | the data the notebook uses |
| `build_table.py` | builds the label table from Wiktionary + CLDF |
| `labeled_words.csv`, `words.csv` | label tables (one row per word) |
| `cldf_turkic.csv`, `source_counts.csv` | Turkic loanwords from CLDF; counts of Wiktionary source languages |
| `xml_to_csv.py`, `label_subtitles.py`, `clean_labeled_subtitles.py`, `subtitles_to_jsonl.py`, `labeled_subtitle_words.csv` | earlier version of the pipeline, kept for reference |
