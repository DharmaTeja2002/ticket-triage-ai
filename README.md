# Support Ticket Classification & Triage Assessment

A machine learning ticket classification and automated triage tool built for internal queue routing across four operational categories: **Billing**, **Technical**, **HR**, and **General**.

---

## 📌 Project Briefing

This project implements an end-to-end NLP ticket classification pipeline designed to handle incoming support emails/tickets in real time:

1. **Text Preprocessing**: Normalizes raw subject and body text by lowercasing, stripping URLs/punctuation/numbers, and removing non-informative stop words.
2. **Feature Extraction**: Converts text into TF-IDF unigram and bigram numerical vectors to highlight domain-discriminant terminology.
3. **Model Training & Evaluation**: Compares **Logistic Regression** (90.6% test accuracy) and **Multinomial Naive Bayes** (87.5% test accuracy) using accuracy, precision, recall, F1-scores, and confusion matrices.
4. **Triage Engine**:
   - Predicts category and outputs top **confidence score %**.
   - **Human Review Routing**: Flags tickets with **`< 60%` confidence** for manual agent review instead of auto-assigning low-confidence predictions.
   - **SLA Priority Tagging**: Detects urgent keywords (`down`, `urgent`, `error 500`, `crashed`, `asap`) to assign `Urgent` vs `Normal` SLA tags.
5. **Testing**: Evaluated on **15 unseen mixed-category test tickets** and edge cases (empty / ambiguous text).

---

## 📁 File Structure

- **`ticket_triage_classifier.ipynb`**: Main Jupyter Notebook (Google Colab & VS Code compatible).
- **`triage_engine.py`**: Core ML pipeline, text cleaner, model trainer, and triage logic.
- **`main.py`**: Command-line execution script.
- **`app.py`**: Streamlit interactive live demo web application.
- **`REFLECTION.md`**: Developer reflection note on scaling with more data or time.

---

## 🚀 How to Run

### 1. Jupyter / Colab Notebook
Open `ticket_triage_classifier.ipynb` in Google Colab or VS Code and run all cells sequentially.

### 2. Command Line Interface (CLI)
```bash
python main.py
```

### 3. Streamlit Web Demo
```bash
python -m streamlit run app.py
```
Open `http://localhost:8501` in your browser to interactively test custom tickets or preset samples.
