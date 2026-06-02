"""
IMDb Movie Review Sentiment Classification
==========================================

Classifies movie reviews as positive or negative on a 10,000-review balanced
subsample of the IMDb dataset.

The pipeline is intentionally classical and interpretable:

  1. Clean the raw review text (strip HTML, lowercase, etc.).
  2. Turn text into features with TF-IDF (unigrams + bigrams).
  3. Compare four linear / tree classifiers with cross-validation.
  4. Report the winner on a held-out 20% test set.
  5. Inspect which words push a prediction toward positive vs negative -
     the interpretability payoff that makes a text model trustworthy.

Every metric printed is computed directly from the hold-out predictions.

Data
----
  data/imdb_reviews.csv - 10,000 reviews (5,000 positive / 5,000 negative),
  a balanced subsample of the public IMDb sentiment dataset.

Usage
-----
    python sentiment_classifier.py
"""

import os
import re
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # headless: save figures instead of opening windows
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report,
    roc_curve,
)

from tabulate import tabulate

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(HERE, "data", "imdb_reviews.csv")
OUTPUT_DIR = os.path.join(HERE, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def section(title: str) -> None:
    bar = "=" * 70
    print(f"\n{bar}\n  {title}\n{bar}\n")


def save_fig(name: str) -> None:
    path = os.path.join(OUTPUT_DIR, name)
    plt.tight_layout()
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"  saved -> outputs/{name}")


# ----------------------------------------------------------------------------
# 1. Load data
# ----------------------------------------------------------------------------
section("Loading data")

df = pd.read_csv(DATA_PATH)
print(f"Reviews: {len(df)}")
print("Class balance:", df["sentiment"].value_counts().to_dict())

# Map labels to integers: positive = 1, negative = 0.
df["label"] = (df["sentiment"] == "positive").astype(int)


# ----------------------------------------------------------------------------
# 2. Clean the text
# ----------------------------------------------------------------------------
section("Cleaning text")

TAG_RE = re.compile(r"<[^>]+>")
NON_ALPHA_RE = re.compile(r"[^a-z\s]")


def clean(text: str) -> str:
    text = text.lower()
    text = TAG_RE.sub(" ", text)        # strip HTML tags like <br />
    text = NON_ALPHA_RE.sub(" ", text)  # keep letters and spaces only
    text = re.sub(r"\s+", " ", text)    # collapse whitespace
    return text.strip()


sample_before = df["review"].iloc[0][:120]
df["clean"] = df["review"].apply(clean)
sample_after = df["clean"].iloc[0][:120]
print("Example before:", sample_before, "...")
print("Example after :", sample_after, "...")
print(f"Average length after cleaning: {int(df['clean'].str.len().mean())} chars")


# ----------------------------------------------------------------------------
# 3. Train / test split
# ----------------------------------------------------------------------------
X = df["clean"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)
print(f"\nTrain reviews: {len(X_train)}   Test reviews: {len(X_test)}")


# ----------------------------------------------------------------------------
# 4. Compare models (each is a TF-IDF -> classifier pipeline)
# ----------------------------------------------------------------------------
section("Comparing models with 5-fold cross-validation")


def make_vectorizer() -> TfidfVectorizer:
    # Unigrams + bigrams, drop very rare and extremely common terms.
    return TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=5,
        max_df=0.9,
        sublinear_tf=True,
        stop_words="english",
    )


models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    "Linear SVM": LinearSVC(random_state=RANDOM_STATE),
    "Multinomial NB": MultinomialNB(),
    "Random Forest": RandomForestClassifier(
        n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1
    ),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
rows = []
pipelines = {}

for name, clf in models.items():
    pipe = Pipeline([("tfidf", make_vectorizer()), ("clf", clf)])

    t0 = time.time()
    cv_acc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy", n_jobs=-1)
    pipe.fit(X_train, y_train)
    elapsed = time.time() - t0

    preds = pipe.predict(X_test)
    rows.append(
        {
            "Model": name,
            "CV Accuracy": cv_acc.mean(),
            "CV std": cv_acc.std(),
            "Test Accuracy": accuracy_score(y_test, preds),
            "Test F1": f1_score(y_test, preds),
            "Fit time (s)": elapsed,
        }
    )
    pipelines[name] = pipe

comparison = (
    pd.DataFrame(rows).sort_values("Test Accuracy", ascending=False).reset_index(drop=True)
)
print(
    tabulate(comparison, headers="keys", tablefmt="grid", floatfmt=".4f", showindex=False)
)

# Bar chart of CV accuracy.
plt.figure(figsize=(8, 5))
ordered = comparison.sort_values("CV Accuracy")
plt.barh(ordered["Model"], ordered["CV Accuracy"], color="steelblue", edgecolor="black")
plt.axvline(0.5, color="grey", ls="--", lw=1, label="Random (0.5)")
plt.xlim(0.5, 1.0)
plt.xlabel("Cross-validated accuracy")
plt.title("Model comparison - 5-fold CV accuracy")
plt.legend()
plt.grid(True, axis="x", alpha=0.3)
save_fig("model_comparison.png")


# ----------------------------------------------------------------------------
# 5. Best model - detailed report
# ----------------------------------------------------------------------------
section("Best model - detailed report")

best_name = comparison.iloc[0]["Model"]
best_pipe = pipelines[best_name]
print(f"Best model by test accuracy: {best_name}\n")

best_preds = best_pipe.predict(X_test)

# LinearSVC has no predict_proba; derive a score for AUC / ROC.
if hasattr(best_pipe, "predict_proba"):
    best_score = best_pipe.predict_proba(X_test)[:, 1]
else:
    raw = best_pipe.decision_function(X_test)
    best_score = 1 / (1 + np.exp(-raw))  # logistic squashing of the margin

print(
    tabulate(
        [[
            best_name,
            accuracy_score(y_test, best_preds),
            roc_auc_score(y_test, best_score),
            f1_score(y_test, best_preds),
            precision_score(y_test, best_preds),
            recall_score(y_test, best_preds),
        ]],
        headers=["Model", "Accuracy", "AUC", "F1", "Precision", "Recall"],
        tablefmt="grid",
        floatfmt=".4f",
    )
)

section("Confusion matrix (best model)")
cm = confusion_matrix(y_test, best_preds)
print(
    tabulate(
        cm,
        headers=["Pred Neg", "Pred Pos"],
        showindex=["Actual Neg", "Actual Pos"],
        tablefmt="grid",
    )
)

section("Classification report (best model)")
print(classification_report(y_test, best_preds, target_names=["Negative", "Positive"]))

# ROC curve.
fpr, tpr, _ = roc_curve(y_test, best_score)
plt.figure(figsize=(7, 6))
plt.plot(fpr, tpr, lw=2, label=f"{best_name} (AUC={roc_auc_score(y_test, best_score):.3f})")
plt.plot([0, 1], [0, 1], "k--", lw=1, label="Random")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title(f"ROC - {best_name}")
plt.legend(loc="lower right")
plt.grid(True, alpha=0.3)
save_fig("roc_curve.png")


# ----------------------------------------------------------------------------
# 6. Interpretability - which words drive the prediction?
# ----------------------------------------------------------------------------
section("Most influential words")

# Use the linear model's coefficients over the TF-IDF vocabulary. For a linear
# classifier, a large positive weight means the term pushes toward "positive".
linear_name = "Logistic Regression"
linear_pipe = pipelines[linear_name]
vectorizer = linear_pipe.named_steps["tfidf"]
clf = linear_pipe.named_steps["clf"]

feature_names = np.array(vectorizer.get_feature_names_out())
coefs = clf.coef_[0]

top_pos_idx = np.argsort(coefs)[-20:][::-1]
top_neg_idx = np.argsort(coefs)[:20]

pos_words = pd.DataFrame(
    {"word": feature_names[top_pos_idx], "weight": coefs[top_pos_idx]}
)
neg_words = pd.DataFrame(
    {"word": feature_names[top_neg_idx], "weight": coefs[top_neg_idx]}
)

print(f"(based on {linear_name} coefficients over the TF-IDF vocabulary)\n")
print("Top words pushing toward POSITIVE:")
print(tabulate(pos_words.head(15), headers="keys", tablefmt="grid", floatfmt=".3f", showindex=False))
print("\nTop words pushing toward NEGATIVE:")
print(tabulate(neg_words.head(15), headers="keys", tablefmt="grid", floatfmt=".3f", showindex=False))

# Diverging bar chart of the strongest words each way.
plt.figure(figsize=(9, 8))
top_pos = pos_words.head(15).iloc[::-1]
top_neg = neg_words.head(15)
words = list(top_neg["word"]) + list(top_pos["word"])
weights = list(top_neg["weight"]) + list(top_pos["weight"])
colors = ["#c0392b"] * len(top_neg) + ["#27ae60"] * len(top_pos)
plt.barh(range(len(words)), weights, color=colors, edgecolor="black")
plt.yticks(range(len(words)), words)
plt.axvline(0, color="black", lw=0.8)
plt.xlabel("Coefficient (negative <-- --> positive)")
plt.title("Most influential words (Logistic Regression)")
plt.grid(True, axis="x", alpha=0.3)
save_fig("influential_words.png")


# ----------------------------------------------------------------------------
# 7. Try it on a couple of hand-written reviews
# ----------------------------------------------------------------------------
section("Predictions on new reviews")

examples = [
    "An absolute masterpiece. The acting was superb and the story moved me to tears.",
    "Boring, predictable and a complete waste of two hours. Awful script.",
    "It was okay. Some good moments but it dragged in the middle.",
]
for text in examples:
    cleaned = clean(text)
    pred = best_pipe.predict([cleaned])[0]
    label = "POSITIVE" if pred == 1 else "NEGATIVE"
    print(f"[{label}]  {text}")

print("\nDone. Figures written to outputs/.")
