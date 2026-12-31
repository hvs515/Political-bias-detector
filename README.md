# Political Bias Detector

Political bias in the news shapes how people think about their country's future. This project classifies English news text as **far-left, left, center, right or far-right** using classical machine learning: TF-IDF, 34 hand-crafted features and a soft-voting ensemble. It can also ask Google Gemini for a second opinion.

> **The models are trained on synthetic text, not real news.** The code and the pipeline work, but the scores below say nothing about accuracy on real articles. See [What the scores mean](#what-the-scores-mean).

## How it works

```
text → TF-IDF (1,032 terms) ──┐
     → 34 hand-crafted values ┴→ Logistic Regression ─┐
                               → Linear SVM ──────────┼→ weighted average → label + confidence
                               → XGBoost ─────────────┘
```

### Features

| Group | Count | What it measures |
|---|---|---|
| TF-IDF | 1,032 | Words and word pairs found in at least 2 texts and at most 85% of them (capped at 5,000) |
| Political lexicon | 7 | Counts and ratios of left-leaning, right-leaning and loaded terms, plus a net lean score |
| Sentiment (VADER) | 6 | Overall polarity, and how much it varies between sentences |
| Style | 10 | Sentence and word length, hedging and certainty words, pronouns, punctuation |
| Named entities (spaCy) | 6 | People, organisations and places, plus mentions of left- or right-associated names |
| Readability | 5 | Flesch, Flesch-Kincaid, Gunning Fog, SMOG and ARI scores |

The hand-crafted values are scaled with `MaxAbsScaler` and joined to the TF-IDF matrix, giving 1,066 features per text.

### Models

| Model | Settings | Weight in the ensemble |
|---|---|---|
| Logistic Regression | C=1.0, balanced classes | 3 |
| Linear SVM, calibrated to give probabilities | C=1.0, balanced classes | 4 |
| XGBoost | 200 trees, learning rate 0.1 | 3 |
| Multinomial Naive Bayes | alpha=0.1, TF-IDF only | Not included |

The ensemble averages the three models' probabilities using those weights. Naive Bayes is trained for comparison only: it uses just the TF-IDF columns, so it can't share the ensemble's input.

## Setup

Use Python 3.11. The pinned NumPy version doesn't install on Python 3.12 or later.

```bash
git clone https://github.com/hvs515/Political-bias-detector.git
cd Political-bias-detector
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt "click<8.2"
python -m spacy download en_core_web_sm
python src/train.py
```

- `"click<8.2"` is needed because newer versions break `spacy download` with the pinned spaCy.
- **Don't skip the training step.** The model files in `models/` were saved with different library versions and don't load with the pinned ones. Training takes about 10 seconds and replaces them.

## Usage

Run these from the project root.

```bash
python src/predict.py --text "Your article text here"
python src/predict.py --file path/to/article.txt
python src/predict.py --file path/to/article.txt --threshold 0.6
```

If the highest probability is below the threshold (0.5 by default), the prediction is `UNCERTAIN`. Texts under 100 words get a warning.

For example, this text:

> The government must secure our borders immediately and stop the invasion of illegal aliens destroying our great nation.

gives this result (numbers rounded):

```json
{
  "prediction": "FAR_RIGHT",
  "confidence": 0.678,
  "uncertain": false,
  "breakdown": {
    "CENTER": 0.000,
    "FAR_LEFT": 0.007,
    "FAR_RIGHT": 0.678,
    "LEFT": 0.025,
    "RIGHT": 0.289
  },
  "warning": "Article is short (18 words). Prediction may be less reliable."
}
```

**From Python:**

```python
import sys
sys.path.insert(0, "src")

from predict import BiasPredictor

predictor = BiasPredictor()
result = predictor.predict("Your article text here", confidence_threshold=0.5)
print(result["prediction"], result["confidence"])
```

**Second opinion from Gemini:** put your API key in a `.env` file in the project root:

```
GEM_API=your-gemini-api-key
```

Then add `--llm` to any prediction, or run Gemini on its own:

```bash
python src/predict.py --llm --text "Your article text here"
python src/llm_predict.py --file path/to/article.txt
```

The result gains an `llm` field with Gemini's prediction, confidence and explanation. If one Gemini model is unavailable, the next one in `MODELS` (in `src/llm_predict.py`) is tried.

**Evaluation and tests:**

```bash
python src/evaluate.py      # 5-fold cross-validation, confusion matrix, top terms per class
python -m pytest tests -v
```

## Results

Stratified 5-fold cross-validation on the 500 synthetic texts. F1-macro equals accuracy to the precision shown.

| Model | Accuracy |
|---|---|
| Logistic Regression | 99.8% ± 0.4 |
| Linear SVM | 100% |
| Multinomial Naive Bayes | 100% |
| XGBoost | 99.6% ± 0.5 |
| **Ensemble** | **100%** |

### What the scores mean

Near-perfect scores here come from how the data was made, not from the models having learned to detect bias:

- **The classes are separable by design.** `src/preprocess.py` builds each text from a topic sentence, 4 to 7 phrases from that class's own list, and fixed filler text. No phrase appears in more than one list, so spotting the phrases is enough.
- **The lexicon overlaps with those lists.** It contains all 16 phrases used to build the RIGHT texts and matches 15 of the 16 used for FAR_LEFT, so those features nearly give the label away.
- **There is some leakage.** The TF-IDF vocabulary and the scaler are fitted on all 500 texts before cross-validation. The per-class scores and the confusion matrix are computed on the training data.

Neutral text shows the gap. Two sentences reporting that a central bank had left interest rates unchanged were labelled `LEFT` with 51% confidence.

### Next steps

1. Train and test on real articles with bias labels, for example ones based on AllSides ratings.
2. Keep each news outlet entirely in either the training or the test set, so the model can't score well by recognising an outlet's style.
3. Fit the vectorizer and scaler inside each fold.

## Using your own data

Replace `data/raw/articles.csv` with a file that has these two columns, then run `python src/train.py`:

- `text`: the article
- `bias`: `FAR_LEFT`, `LEFT`, `CENTER`, `RIGHT` or `FAR_RIGHT`

If the file is missing, the synthetic dataset is generated again.

## Project structure

```
├── data/raw/articles.csv       # 500 synthetic texts, 100 per class
├── models/                     # Trained models and the confusion matrix
├── notebooks/exploration.ipynb # Exploratory plots
├── src/
│   ├── preprocess.py           # Loads the dataset or generates it
│   ├── features.py             # Feature extraction
│   ├── train.py                # Trains and saves the models
│   ├── evaluate.py             # Cross-validation and reports
│   ├── predict.py              # Predictions from the command line or Python
│   └── llm_predict.py          # Gemini second opinion
├── tests/test_features.py
└── requirements.txt
```

## License

MIT License. Free to use for research and commercial projects.
