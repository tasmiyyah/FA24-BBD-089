"""Multiclass customer support intent classification (Zaha Faisal, FA24-BBD-089).

Run:  python zaha_faisal_fa24-bbd-089_model_training.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             precision_recall_fscore_support)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from zaha_faisal_fa24_bbd_089_text_preprocessing import clean_text

PREFIX = "zaha_faisal_fa24-bbd-089"
TEXT, TARGET = "instruction", "intent"

# ---------- 1. Load data and show information ----------
df = pd.read_csv(f"{PREFIX}_dataset.csv")
info = [f"Shape: {df.shape}", f"Columns: {list(df.columns)}",
        f"Input text column: {TEXT}", f"Target class column: {TARGET}",
        f"Number of classes: {df[TARGET].nunique()}",
        "\nMissing values per column:", df.isna().sum().to_string(),
        f"\nFully duplicated rows: {df.duplicated().sum()}",
        f"Duplicated instruction texts: {df.duplicated(TEXT).sum()}",
        "\nClass distribution:", df[TARGET].value_counts().to_string()]

counts = df[TARGET].value_counts().sort_values()
plt.figure(figsize=(10, 8))
plt.barh(counts.index, counts.values, color="#2a6f97")
plt.title("Class distribution (27 intents)")
plt.xlabel("Number of samples")
plt.tight_layout()
plt.savefig(f"{PREFIX}_class_distribution_chart.png", dpi=150)
plt.close()

# ---------- 2. Clean, then remove missing and duplicate texts ----------
df = df.dropna(subset=[TEXT, TARGET])
df["clean_text"] = df[TEXT].apply(clean_text)
df = df[df["clean_text"] != ""]
# Same cleaned text with two different labels is ambiguous: remove it
df = df[df.groupby("clean_text")[TARGET].transform("nunique") == 1]
# Remove duplicates BEFORE splitting, so the same text cannot be in train and test
df = df.drop_duplicates(subset="clean_text")
info.append(f"\nRows left after cleaning and removing duplicates: {len(df)}")
info.append(f"Smallest / largest class after cleaning: "
            f"{df[TARGET].value_counts().min()} / {df[TARGET].value_counts().max()}")
print("\n".join(info))
with open(f"{PREFIX}_dataset_information.txt", "w") as f:
    f.write("\n".join(info))

# ---------- 3. Train / test split ----------
X_train, X_test, y_train, y_test = train_test_split(
    df["clean_text"], df[TARGET], test_size=0.2, random_state=42, stratify=df[TARGET])

# ---------- 4. TF-IDF: word n-grams + character n-grams (helps with typos) ----------
vectorizer = FeatureUnion([
    ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
    ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True)),
])

models = {
    "Multinomial Naive Bayes": MultinomialNB(alpha=0.1),
    "Logistic Regression": LogisticRegression(C=10, max_iter=2000),
    # Calibration gives the linear SVM probability scores
    "SVM (Linear)": CalibratedClassifierCV(LinearSVC(C=1.0), cv=3),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
}

# ---------- 5. Cross-validation (model selection) and test evaluation ----------
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

rows, predictions, fitted = [], {}, {}
for name, model in models.items():
    # The pipeline refits TF-IDF inside every fold, so there is no data leakage
    pipe = Pipeline([("tfidf", clone(vectorizer)), ("clf", clone(model))])
    cv_f1 = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1_macro").mean()
    fitted[name] = model.fit(X_train_vec, y_train)
    pred = model.predict(X_test_vec)
    predictions[name] = pred
    p, r, f1, _ = precision_recall_fscore_support(y_test, pred, average="macro", zero_division=0)
    rows.append({"Model": name, "CV F1 (macro)": cv_f1, "Accuracy": accuracy_score(y_test, pred),
                 "Precision": p, "Recall": r, "F1-score": f1})
    print(rows[-1])

results = pd.DataFrame(rows).sort_values("CV F1 (macro)", ascending=False)
results.to_csv(f"{PREFIX}_model_comparison_results.csv", index=False)

# ---------- 6. Confusion matrices ----------
labels = sorted(df[TARGET].unique())
for name, pred in predictions.items():
    slug = name.split(" (")[0].lower().replace(" ", "_")
    fig, ax = plt.subplots(figsize=(14, 12))
    ConfusionMatrixDisplay.from_predictions(y_test, pred, labels=labels, ax=ax, cmap="Blues",
                                            xticks_rotation=90, colorbar=False)
    ax.set_title(f"Confusion matrix: {name}")
    plt.tight_layout()
    plt.savefig(f"{PREFIX}_confusion_matrix_{slug}.png", dpi=130)
    plt.close()

# ---------- 7. Save the best model and the vectorizer ----------
best = results.iloc[0]["Model"]
joblib.dump(fitted[best], f"{PREFIX}_trained_svm_model.pkl", compress=3)
joblib.dump(vectorizer, f"{PREFIX}_tfidf_vectorizer.pkl", compress=3)
print(f"\nTrain: {len(X_train)}  Test: {len(X_test)}\nBest model: {best}")
print(results.to_string(index=False))
