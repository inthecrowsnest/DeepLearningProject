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
3. Runtime → **Run all**.

The first code cell clones this repo and installs `transformers`, `peft` and `scikit-learn==1.9.1`. The scikit-learn version is pinned because older versions split the folds differently, which changes the numbers.

### Option B: locally
```bash
git clone https://github.com/inthecrowsnest/DeepLearningProject.git
cd DeepLearningProject
pip install -r requirements.txt jupyter
jupyter notebook teamWinners_milestone2.ipynb      # then Kernel → Restart & Run All
```
The full run takes about 13 minutes on a laptop GPU. huBERT is downloaded from Hugging Face on first use.

## Setup and results

1,545 words (German 45%, Turkic 24%, native 23%, Slavic 8%). 5-fold cross-validation, grouped by word family so related words never sit on both sides of a split. The primary metric is macro-F1.

| Model | Macro-F1 (mean ± std over 5 folds) |
|---|---|
| Majority class | 0.155 ± 0.000 |
| Length only | 0.400 ± 0.021 |
| B: char 2–4-gram TF-IDF + logistic regression | 0.621 ± 0.024 |
| R0: char-GRU (3 seeds) | 0.601 ± 0.019 |
| X1: frozen huBERT + logistic regression | 0.632 ± 0.019 |
| X2: fine-tuned huBERT, 4 layers (3 seeds) | 0.640 ± 0.030 |
| X4: LoRA on huBERT, 4 layers (3 seeds) | 0.652 ± 0.029 |
| **X3: ensemble of B + X1** | **0.666 ± 0.038** |

No difference between models is larger than the smallest meaningful difference (0.077). LoRA is better than full fine-tuning in all 5 folds, by +0.012.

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
