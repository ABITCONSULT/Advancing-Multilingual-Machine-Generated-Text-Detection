# CIC-NLP at GenAI Detection Task 1: Advancing Multilingual Machine-Generated Text Detection

This repository contains the official system description implementation and code framework developed by the **CIC-NLP** team for **Task 1 Subtask B (Multilingual Machine-Generated Text Detection) of the GenAI Content Detection Workshop at COLING 2025**.

The project establishes a highly robust, cross-lingual binary classification framework utilizing Multilingual BERT (**mBERT**) to successfully differentiate between human-authored text (HWT) and Large Language Model (LLM) outputs across nine diverse languages, scripts, and structural contexts.

---

##  Abstract

Machine-written texts are gradually becoming indistinguishable from human-generated texts, leading to the need to use sophisticated methods to detect them. Team CIC-NLP presents work in the Gen-AI Content Detection Task 1 at COLING 2025 Workshop: the focus of our work is on Subtask B of Task 1, which is the classification of text written by machines and human authors, with particular attention paid to identifying multilingual binary classification problem. Using mBERT, we addressed the binary classification task using the dataset provided by the GenAI Detection Task team. mBERT achieved a macro-average F1-score of 0.72 as well as an accuracy score of 0.73.

---

##  Architectural & Pipeline Design

Unlike monolingual detection architectures, Subtask B introduces deep complexity stemming from multi-script characters, vastly differing grammatical paradigms, and localized styling footprints across diverse language streams.

Our pipeline targets these issues via a multi-tier preparation and deep fine-tuning stack:

* **Language Identification & Routing:** Evaluates input distributions to safely manage script differences during sequence optimization.
* **Base Architecture:** Fine-tunes the cased version of Multilingual BERT (`bert-base-multilingual-cased`), allowing the shared hidden states to map cross-lingual artifacts and universal punctuation habits characteristic of generative models.
* **Regularization Over Cross-Lingual Splits:** Utilizes dynamic padding buffers, optimal gradient clipping thresholds, and specific learning rate schedules to avoid gradient underflow or localized collapses on specific minority languages within the training pool.

---

##  Evaluation Metrics

The final fine-tuned framework achieved robust, generalized performance across the official tournament evaluation test set splits:

* **Macro-Average F1-Score:** **0.72**
* **Overall Classification Accuracy:** **0.73**

---

##  Getting Started

### Prerequisites

* Python 3.9+
* PyTorch
* Transformers & Tokenizers (Hugging Face)
* Scikit-Learn
* Pandas, NumPy

### Installation

```bash
git clone https://github.com/YOUR_GITHUB_USERNAME/REPO_NAME.git
cd REPO_NAME
pip install -r requirements.txt

```

### Usage

1. **Preprocess and Tokenize Multi-Script Corpora:**
```bash
python src/preprocess_multilingual.py --data_path ./data/subtask_b

```



```
2. **Execute Multilingual Fine-Tuning Suite:**
   ```bash
   python src/train_multilingual_detector.py --model bert-base-multilingual-cased --epochs 4 --batch_size 16 --learning_rate 3e-5

```

3. **Evaluate Across Test Subsets & Language Clusters:**
```bash
python src/evaluate_multilingual.py --checkpoint ./models/best_mbert_detector.pt

```



---

##  Citation
If you implement this multilingual framework or contrast against the CIC-NLP workshop results, please cite our official paper:

```bibtex
@inproceedings{abiola-etal-2025-cic-multilingual,
    title = "{CIC}-{NLP} at {G}en{AI} Detection Task 1: Advancing Multilingual Machine-Generated Text Detection",
    author = "Abiola, Tolulope Olalekan and Bizuneh, Tewodros Achamaleh and Uroosa, Fatima and Hafeez, Nida Susma and Sidorov, Grigori Clarissa and Kolesnikova, Olga and Ojo, Olumide Ebenezer",
    booktitle = "Proceedings of the 1st Workshop on GenAI Content Detection (GenAIDetect)",
    month = jan,
    year = "2025",
    address = "Abu Dhabi, UAE",
    publisher = "Association for Computational Linguistics",
    pages = "262--270",
    url = "https://aclanthology.org/2025.genaidetect-1.28"
}

```

---
