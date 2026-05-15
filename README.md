# Text Complexity Ranking — RankNet & PageRank

Ranking of texts by reading complexity using two complementary learning-to-rank approaches:
**RankNet** (neural pairwise ranking) and **PageRank** (graph-based ranking from pairwise comparisons).

Each approach comes in two variants depending on how the pairwise signal is encoded:

| Script | Algorithm | Target probability |
|--------|-----------|-------------------|
| `RankNet_kontinuierlich.py` | RankNet | Continuous: σ(delta) |
| `RankNet_diskret.py` | RankNet | Discrete: 0 / 0.5 / 1 |
| `PageRank_kontinuierlich.py` | PageRank | Soft: sigmoid-weighted transitions |
| `PageRank_diskret.py` | PageRank | Hard: binary transitions |

---

## How it works

### RankNet
A small feed-forward network learns a scalar complexity score `s(x)` for each text from its linguistic features. Given a pair (A, B), the model predicts P(A more complex than B) = σ(s(A) − s(B)) and is trained with binary cross-entropy against the pairwise target. At inference, texts are ranked by their predicted score.

**Features used (44 total):**
- Readability: Flesch Reading Ease, Flesch-Kincaid Grade, Gunning Fog, SMOG, Coleman-Liau
- Lexical richness: TTR, MTLD, HDD, hapax ratio, unique lemma ratio
- Word-level: average word length, syllable count, long-word ratio, Zipf frequency
- Sentence-level: average sentence length, subclause ratio, passive ratio, dependency depth
- NLP: NER density, part-of-speech ratios, punctuation patterns

**Architecture:** `d_in → 64 (ReLU) → 1`  
**Optimizer:** SGD, lr = 1e-5  
**Training:** sample-by-sample, up to 100 epochs with early stopping (patience = 5)

### PageRank
Constructs a directed graph where each text is a node. For every pair (A, B) with a known delta, an edge weight is assigned (soft: sigmoid(delta), hard: 1 or 0). PageRank is then run on the normalized transition matrix (damping factor d = 0.85). The resulting PageRank score serves as the complexity rank.

---

## Dataset format

Both algorithms expect CSV files with the following columns:

| Column | Description |
|--------|-------------|
| `excerpt1` | First text of the pair |
| `excerpt2` | Second text of the pair |
| `delta_target` | Signed complexity difference (positive = excerpt1 is more complex) |

**RankNet** uses a `train` CSV for fitting and a `test` CSV for evaluation.  
**PageRank** operates directly on a single CSV (no training required).

The dataset used in this project is the
[CommonLit Ease of Readability (CLEAR) Corpus](https://github.com/scrosseye/CLEAR-Corpus)
pairwise comparison split.

---

## Setup

### Requirements

```bash
pip install -r requirements.txt
```

The `en_core_web_sm` spaCy model is downloaded automatically on first run.
To install it manually:

```bash
python -m spacy download en_core_web_sm
```

### Configure data paths

All four scripts contain path constants at the top of the file that must be
adjusted before running:

**RankNet scripts:**
```python
TRAIN_CSV_PATH = r"path/to/complexity_comparison_train.csv"
RANK_CSV_PATH  = r"path/to/complexity_comparison_test.csv"
```

**PageRank scripts:**
```python
CSV_PATH = r"path/to/complexity_comparison_test.csv"
START_ID = 1985   # offset for text IDs in the output
```

---

## Usage

```bash
# RankNet — continuous targets
python RankNet_kontinuierlich.py

# RankNet — discrete targets
python RankNet_diskret.py

# PageRank — soft transitions
python PageRank_kontinuierlich.py

# PageRank — hard transitions
python PageRank_diskret.py
```

Each script prints per-epoch metrics during training (RankNet) or convergence
info (PageRank), followed by a ranked list of texts and a final pairwise accuracy.

RankNet additionally saves:
- `ranknet_best.pt` — best model checkpoint (by validation loss)
- Three matplotlib plots (loss, |Δp|, pairwise accuracy over epochs)

---

## Results

Evaluated on the held-out test set (pairwise accuracy = fraction of pairs ranked in the correct order):

| Script | Test Pairwise Accuracy |
|--------|----------------------|
| RankNet kontinuierlich | ~73–75% |
| RankNet diskret | ~74–75% |
| PageRank kontinuierlich | — |
| PageRank diskret | — |

The discrete RankNet variant tends to generalise slightly better on unseen texts.

---

## Project structure

```
.
├── RankNet_kontinuierlich.py   # RankNet, continuous targets
├── RankNet_diskret.py          # RankNet, discrete targets
├── PageRank_kontinuierlich.py  # PageRank, soft transitions
├── PageRank_diskret.py         # PageRank, hard transitions
├── requirements.txt
└── README.md
```

---

## Dependencies

- Python ≥ 3.9
- PyTorch ≥ 2.0
- spaCy ≥ 3.0 + `en_core_web_sm`
- pandas, numpy, scikit-learn
- textstat, lexicalrichness, wordfreq
- matplotlib

See `requirements.txt` for pinned versions.
