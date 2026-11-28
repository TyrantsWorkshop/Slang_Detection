# SLANG.AI — Slang & Hate Speech Toxicity Detection

Interpretable Natural Language Processing pipeline and interactive 3D spatial web application for detecting online hate speech and disambiguating polysemous slang, trained on the **`HateSpeechDatasetBalanced.csv`** corpus (`726,119` labeled messages: `580,895` train / `145,224` held-out test).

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

## Held-Out Test Set Benchmark (`145,224` Unseen Messages)

| Model Architecture | Accuracy (%) | Precision (%) | Recall (%) | F1-Score (%) | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Dictionary Lexicon Count (1,209 terms)** | 64.68 | 71.17 | 49.85 | 58.63 | 0.6538 | 0.6205 |
| **2. Multinomial Naive Bayes ($\alpha = 0.2$)** | 82.44 | 77.87 | **90.83** | 83.85 | 0.9089 | 0.8954 |
| **3. SGD Linear (`modified_huber`)** | 87.56 | 86.58 | 89.02 | 87.78 | 0.9471 | 0.9398 |
| **4. Calibrated Linear SVM ($C = 1.5$, `200k l·t·c`)** | 87.92 | **87.53** | 88.55 | 88.04 | 0.9499 | 0.9459 |
| **5. Tuned Logistic Regression ($C = 8.0$, `200k l·t·c`)** | 87.94 | 87.51 | 88.63 | 88.07 | 0.9507 | 0.9468 |
| **6. NB-Weighted Logistic Regression ($C = 6.0$)** | 87.93 | 87.11 | 89.15 | 88.12 | 0.9515 | 0.9481 |
| **7. Soft-Voting Ensemble (`LR + SVM + NB-LR`)** | **88.06** | 87.51 | 88.90 | **88.20** | **0.9518** | **0.9482** |

---

## Quick Start (Local Server)

```bash
pip install -r requirements.txt
python app.py
```
Then open `http://127.0.0.1:7860` in your browser.
