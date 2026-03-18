# 🎭 LSTM Sentiment Analysis on IMDB Reviews

A deep learning project that performs binary sentiment classification (positive/negative) on IMDB movie reviews using an LSTM (Long Short-Term Memory) neural network, with a Streamlit web application for interactive inference.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Model Architecture](#model-architecture)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
  - [Training the Model](#training-the-model)
  - [Running the Web App](#running-the-web-app)
- [Results](#results)
- [Technologies Used](#technologies-used)

---

## Overview

This project builds an end-to-end sentiment analysis pipeline:

1. **Data Preprocessing** – tokenizes and pads raw IMDB review text.
2. **Model Training** – trains an LSTM network to classify reviews as positive or negative.
3. **Evaluation** – plots accuracy/loss curves and reports test-set metrics.
4. **Deployment** – serves predictions through an interactive Streamlit web application.

---

## Dataset

| Property | Value |
|---|---|
| Source | [IMDB Dataset of 50K Movie Reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) |
| Total samples | 50,000 |
| Classes | Positive / Negative (balanced) |
| Train / Test split | 80 % / 20 % |

---

## Model Architecture

| Layer | Details |
|---|---|
| Embedding | Vocab size: 5,000 · Output dim: 128 |
| LSTM | 128 units · Dropout: 0.2 · Recurrent dropout: 0.2 |
| Dense (output) | 1 unit · Sigmoid activation |

**Training configuration**

| Hyperparameter | Value |
|---|---|
| Optimizer | Adam |
| Loss | Binary cross-entropy |
| Epochs | 5 |
| Batch size | 64 |
| Validation split | 20 % |
| Max sequence length | 200 tokens |

---

## Project Structure

```
├── IMDB Dataset.csv          # Raw dataset
├── Sentiment Analysis.ipynb  # Training & evaluation notebook
├── Web_App.py                # Streamlit inference application
├── model.pkl                 # Saved trained model
└── tokenizer.pkl             # Saved Keras tokenizer
```

---

## Installation

**Prerequisites:** Python 3.8 or higher

1. **Clone the repository**

   ```bash
   git clone https://github.com/Moham3d-3ssam/LSTM-Sentiment-Analysis-on-IMDB-Reviews.git
   cd LSTM-Sentiment-Analysis-on-IMDB-Reviews
   ```

2. **Install dependencies**

   ```bash
   pip install tensorflow keras numpy pandas scikit-learn matplotlib seaborn streamlit
   ```

---

## Usage

### Training the Model

Open and run `Sentiment Analysis.ipynb` in Jupyter:

```bash
jupyter notebook "Sentiment Analysis.ipynb"
```

Running all cells will:
- Load and preprocess the IMDB dataset.
- Train the LSTM model for 5 epochs.
- Display accuracy and loss plots.
- Save `model.pkl` and `tokenizer.pkl`.

### Running the Web App

```bash
streamlit run Web_App.py
```

The app will open in your browser. Paste any movie review into the text area and click **Analyze Sentiment ✨** to receive a **Positive ✅** or **Negative ❌** prediction.

---

## Results

The model is evaluated on a held-out test set of 10,000 reviews after 5 training epochs. Training and validation accuracy/loss curves are generated inside the notebook to monitor for overfitting.

---

## Technologies Used

| Category | Libraries / Tools |
|---|---|
| Deep Learning | TensorFlow, Keras |
| Data Processing | Pandas, NumPy, Scikit-learn |
| Visualization | Matplotlib, Seaborn |
| Web Application | Streamlit |
| Language | Python 3 |

---

*Developed with ❤️ by [Mohamed Essam](https://github.com/Moham3d-3ssam).*
