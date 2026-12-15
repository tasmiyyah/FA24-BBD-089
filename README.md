# Customer Support Intent Classification
NLP Semester Project | **Zaha Faisal** | **FA24-BBD-089**

Classifies a customer message into one of 27 intents with TF-IDF and a Linear SVM, served by Streamlit.

**Live app:** _paste link_

**GitHub repository:** _paste link_

## Dataset
Bitext Customer Support Intent dataset: 26,872 samples, 27 classes.
- Kaggle: https://www.kaggle.com/datasets/bitext/bitext-gen-ai-chatbot-customer-support-dataset
- Publisher's copy (the CSV used here): https://github.com/bitext/customer-support-llm-chatbot-training-dataset
- Input column: `instruction`. Target column: `intent`.
- Licence: Community Data License Agreement - Sharing 1.0

## Results (test set, macro averages)
| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Linear SVM (selected) | 99.77% | 99.73% | 99.75% | 99.74% |
| Logistic Regression | 99.75% | 99.73% | 99.73% | 99.73% |
| Multinomial Naive Bayes | 99.45% | 99.37% | 99.38% | 99.37% |
| Decision Tree | 97.35% | 97.37% | 97.23% | 97.29% |

**Limitation:** the data is template-generated, so test scores are optimistic. In an informal check on 27 hand-written sentences the model got 19 right.

## Files
| File (prefix `zaha_faisal_fa24-bbd-089_`) | Role |
|---|---|
| `dataset.csv` | Dataset |
| `text_preprocessing.py` (underscore prefix) | Cleans the text |
| `model_training.py` | Trains and evaluates the models |
| `streamlit_web_app.py` | Web application |
| `trained_svm_model.pkl`, `tfidf_vectorizer.pkl` | Saved model and vectorizer |
| `dataset_information.txt`, `class_distribution_chart.png` | Dataset summary |
| `model_comparison_results.csv`, `confusion_matrix_*.png` | Evaluation |
| `final_presentation.pptx` | Slides |

## Run
Python 3.11 or newer.
```
pip install -r requirements.txt
python zaha_faisal_fa24-bbd-089_model_training.py        # optional, saved model is included
streamlit run zaha_faisal_fa24-bbd-089_streamlit_web_app.py
```

## Deploy (Streamlit Community Cloud)
1. Create a public GitHub repository and upload all files in this folder.
2. Sign in at https://share.streamlit.io with GitHub and create an app.
3. Main file: `zaha_faisal_fa24-bbd-089_streamlit_web_app.py`. In Advanced settings choose Python 3.12.
4. Deploy, then put the link in this README and on slide 11.
