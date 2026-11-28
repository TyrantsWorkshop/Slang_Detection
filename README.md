# SLANG.AI — Slang & Hate Speech Toxicity Detection

Interpretable Natural Language Processing pipeline and interactive 3D spatial web application for detecting online hate speech and disambiguating polysemous slang, trained on the deduplicated, artifact-cleaned **`HateSpeechDatasetBalanced.csv`** corpus (`699,876` unique clean messages: `559,900` train / `139,976` held-out test).

* **Live Web Application:** https://slang-ai-nlp.netlify.app
* **Dataset Source:** [Kaggle — Hate Speech Detection Curated Dataset (`726,119` rows)](https://www.kaggle.com/datasets/waalbannyantudre/hate-speech-detection-curated-dataset)

---

## Repository Contents

* **`HateSpeech_Slang_Toxicity_Analysis.ipynb`** — Complete executed Jupyter Notebook covering:
  1. Contraction & upstream artifact normalization, NLTK Penn Treebank POS tagging (`nltk.pos_tag_sents`), POS-aware `WordNetLemmatizer` (`penn_to_wordnet`), POS filtering (`NN*, JJ*, VB*, RB*`), and `WordCloud` visualization.
  2. Binary vs. Frequency Document-Term Matrix, matrix sparsity (`99.97%`), and **200,000-feature SMART `l·t·c` (`sublinear_tf=True, use_idf=True, norm='l2'`) Unigram + Bigram + Trigram (`ngram_range=(1, 3)`)** representation.
  3. Leak-free training-set evaluation of all **10 statistical feature-selection metrics (`DF, Acc, AccR, PR, OddR, OddN, F1, IG, chi2, BNS`)** + **Latent Semantic Analysis (`TruncatedSVD`) & 2D `t-SNE`**.
  4. Dictionary counting baseline, Welch's *t*-test domain polarity analysis, **Naive Bayes Laplace log-odds feature weighting (`NB-LogReg`)**, and **7-Model Soft-Voting Ensemble** evaluation.
* **`app.py` / `index.html` / `model_weights.js`** — Interactive 3-page editorial & Anime.js 3D spatial web studio with dual-model scoring, batch `.CSV`/`.TXT`/`.PDF` auditing, and intercept-calibrated token-level log-odds attribution.
* **`train.py` & `predict.py`** — CLI training and inference utilities.
* **`artifacts/`** — Serialized `200k` SMART `l·t·c` `(1, 3)` production pipelines (`logistic_regression_pipeline.joblib` & `linear_svm_calibrated_pipeline.joblib`).
* **`NLP_Slang_and_Toxicity_Detection_Project_Report.docx`** — Comprehensive NLP project report with native tables and evaluation plots.

---

## Held-Out Test Set Benchmark (`139,976` Deduplicated Unseen Messages)

| Model Architecture | Accuracy (%) | Precision (%) | Recall (%) | F1-Score (%) | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Dictionary Lexicon Count (1,209 terms)** | 64.47 | 71.99 | 50.12 | 59.10 | 0.6544 | 0.6295 |
| **2. Multinomial Naive Bayes ($\alpha = 0.2$)** | 81.75 | 77.61 | **90.47** | 83.55 | 0.9012 | 0.8883 |
| **3. SGD Linear (`modified_huber`)** | 87.00 | 86.79 | 88.03 | 87.40 | 0.9429 | 0.9368 |
| **4. Calibrated Linear SVM ($C = 1.5$, `200k l·t·c`)** | 87.28 | 86.84 | 88.60 | 87.71 | 0.9454 | 0.9426 |
| **5. Tuned Logistic Regression ($C = 8.0$, `200k l·t·c`)** | 87.37 | 86.95 | 88.64 | 87.79 | 0.9462 | 0.9435 |
| **6. NB-Weighted Logistic Regression ($C = 6.0$)** | 87.33 | 86.55 | 89.11 | 87.81 | 0.9469 | 0.9446 |
| **7. Soft-Voting Ensemble (`LR + SVM + NB-LR`)** | **87.55** | **87.00** | 88.99 | **87.98** | **0.9475** | **0.9449** |

---

## Quick Start (Local Server)

```bash
pip install -r requirements.txt
python app.py
```
Then open `http://127.0.0.1:7860` in your browser.
