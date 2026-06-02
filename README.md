# IMDb Movie Review Sentiment Classification

Reading a movie review, can a model tell whether the writer liked the film?
This project classifies IMDb reviews as **positive** or **negative**, taking the
text all the way from raw HTML to a model whose decisions you can actually read.

Unlike a black-box approach, it ends by showing *which words* drive the
prediction — so the model is not just accurate but explainable.

## What it does

1. **Clean** raw review text (strip `<br />` HTML tags, lowercase, keep letters).
2. **Vectorise** with TF-IDF over unigrams **and bigrams**, dropping very rare
   and near-universal terms and removing English stop-words.
3. **Compare** four classifiers with 5-fold cross-validation.
4. **Report** the winner on a held-out 20% test set.
5. **Interpret** the model by reading the words with the strongest positive and
   negative weights.

The data is a **balanced 10,000-review subsample** (5,000 positive / 5,000
negative) of the public IMDb sentiment dataset, included in the repo.

## Results

Models compared (5-fold CV accuracy on the training split):

![Model comparison](outputs/model_comparison.png)

| Model | CV Accuracy | Test Accuracy | Fit time |
|---|---|---|---|
| **Logistic Regression** | **0.871** | **0.874** | 10 s |
| Linear SVM | 0.871 | 0.871 | 10 s |
| Multinomial NB | 0.857 | 0.857 | 10 s |
| Random Forest | 0.843 | 0.846 | 91 s |

Best model (Logistic Regression) on the hold-out test set:

| Metric | Value |
|---|---|
| Accuracy | 0.874 |
| ROC AUC | 0.949 |
| F1 | 0.875 |
| Precision | 0.867 |
| Recall | 0.882 |

Confusion matrix:

|  | Predicted Neg | Predicted Pos |
|---|---|---|
| **Actual Neg** | 858 | 142 |
| **Actual Pos** | 118 | 882 |

![ROC curve](outputs/roc_curve.png)

### Two things worth noting

**Simple linear models win — again.** On high-dimensional sparse TF-IDF
features, Logistic Regression and Linear SVM beat Random Forest *and* train
roughly nine times faster (10s vs 91s). High-capacity models don't help when the
feature space is already linearly separable; they just cost more.

**The model is interpretable.** Because the winner is linear, each TF-IDF term
has a single weight, and we can read off exactly what the model learned:

![Influential words](outputs/influential_words.png)

The strongest positive words are *great, excellent, best, love, perfect,
amazing*; the strongest negative words are *bad, worst, poor, awful, boring,
waste*. The model learned genuine sentiment vocabulary, not dataset artefacts —
the kind of sanity check you want before trusting any text classifier.

## Try it

The script ends by classifying a few hand-written reviews:

```
[POSITIVE]  An absolute masterpiece. The acting was superb and the story moved me to tears.
[NEGATIVE]  Boring, predictable and a complete waste of two hours. Awful script.
[NEGATIVE]  It was okay. Some good moments but it dragged in the middle.
```

## Quickstart

```bash
pip install -r requirements.txt
python sentiment_classifier.py
```

The dataset ships with the repo under `data/`, so no download is needed.

## Project structure

```
imdb-sentiment-nlp/
├── sentiment_classifier.py   # clean -> TF-IDF -> compare -> interpret
├── data/
│   └── imdb_reviews.csv       # 10,000 balanced reviews
├── outputs/                   # generated figures
├── requirements.txt
└── README.md
```

## Dataset

A balanced subsample of the public **IMDb Large Movie Review** sentiment
dataset (originally 50,000 labelled reviews). Widely used as a text-classification
benchmark.

## Notes

A learning/portfolio project. Test metrics are reported exactly as computed.
A natural next step would be swapping TF-IDF for word embeddings or a small
transformer to push accuracy past the ~0.87 linear ceiling.

## License

MIT — see [LICENSE](LICENSE).
