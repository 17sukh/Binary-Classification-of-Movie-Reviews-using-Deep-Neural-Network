# Binary Classification of Movie Reviews using Deep Neural Networks

## 📌 Project Overview

This project implements **Binary Classification using a Deep Neural Network (DNN)** to classify movie reviews into two categories:

* **Positive Reviews**
* **Negative Reviews**

The **IMDB movie reviews dataset** is used for sentiment classification. The model analyzes the **text content of the reviews** and predicts whether a review expresses a positive or negative sentiment.

---

## 🎯 Objective

To build a Deep Neural Network-based binary classification model that can classify movie reviews as **positive** or **negative** based on their text content.

---

## 📂 Dataset

**Dataset:** IMDB Movie Reviews Dataset

The dataset contains movie reviews along with their corresponding sentiment labels.

| Column      | Description                                   |
| ----------- | --------------------------------------------- |
| `review`    | Text content of the movie review              |
| `sentiment` | Sentiment of the review: positive or negative |

The sentiment labels are converted into binary values:

```text
Positive → 1
Negative → 0
```

---

## 🛠 Technologies Used

* Python
* Pandas
* NumPy
* TensorFlow
* Keras
* Scikit-learn
* Jupyter Notebook / Google Colab

---

## 📁 Project Structure

```text
Movie-Review-Binary-Classification/
│
├── IMDB Dataset.csv
├── movies.ipynb
└──  README.md
```

---

## ⚙️ Implementation Steps

### 1. Read the Dataset

The IMDB dataset is loaded using Pandas.

```python
df = pd.read_csv("IMDB Dataset.csv")
```

---

### 2. Preprocess the Target Variable

The sentiment labels are converted into binary numerical values.

```text
positive → 1
negative → 0
```

This makes the problem a **binary classification problem**.

---

### 3. Separate Features and Target

The **review text** is used as the input feature, while **sentiment** is used as the target.

```text
Input (X)  → Review text
Target (y) → Sentiment
```

---

### 4. Split the Dataset

The dataset is divided into training and testing sets.

```text
80% → Training Data
20% → Testing Data
```

The training data is used to train the neural network, while the testing data is used to evaluate its performance.

---

### 5. Convert Text into Numerical Features

A neural network cannot directly process raw text. Therefore, the review text is converted into numerical features using TensorFlow's **TextVectorization** layer.

The vocabulary is limited to **10,000 tokens**.

```python
TextVectorization(
    max_tokens=10000,
    output_mode="binary"
)
```

---

## 🧠 Deep Neural Network Model

A Deep Neural Network is used for binary sentiment classification.

### Architecture

```text
Movie Review Text
       │
       ▼
Text Vectorization
       │
       ▼
Dense Layer
32 Neurons
ReLU
       │
       ▼
Dense Layer
16 Neurons
ReLU
       │
       ▼
Output Layer
1 Neuron
Sigmoid
       │
       ▼
Positive / Negative
```

### Model Configuration

| Layer          |         Neurons | Activation |
| -------------- | --------------: | ---------- |
| Input          | 10,000 features | —          |
| Hidden Layer 1 |              32 | ReLU       |
| Hidden Layer 2 |              16 | ReLU       |
| Output Layer   |               1 | Sigmoid    |

---

## ⚙️ Model Compilation

The neural network is compiled using:

* **Optimizer:** Adam
* **Loss Function:** Binary Crossentropy
* **Evaluation Metric:** Accuracy

```python
model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)
```

---

## 🏋️ Model Training

The model is trained using the training reviews.

```text
Epochs     : 10
Batch Size : 512
Validation : 20%
```

The validation data is used to monitor the model's performance during training.

---

## 📊 Model Evaluation

After training, the model is evaluated using the test dataset.

The primary metric used is:

### Accuracy

Accuracy measures the percentage of movie reviews that are correctly classified as positive or negative.

---

## 📈 Results

The trained Deep Neural Network achieved approximately:

| Metric        |     Result |
| ------------- | ---------: |
| Test Accuracy |  **86.8%** |
| Test Loss     | **0.5333** |

The result shows that the model can effectively classify movie reviews into positive and negative categories based on their text content.

---

## 🔄 Classification Pipeline

```text
IMDB Dataset
     │
     ▼
Read Movie Reviews
     │
     ▼
Convert Sentiment
Positive → 1
Negative → 0
     │
     ▼
Train-Test Split
     │
     ▼
Text Vectorization
     │
     ▼
Deep Neural Network
     │
     ▼
Model Training
     │
     ▼
Prediction
     │
     ▼
Positive / Negative
     │
     ▼
Accuracy Evaluation
```

---

## 📌 Learning Outcomes

* Binary classification
* Sentiment analysis
* Text preprocessing
* Text vectorization
* Deep Neural Networks
* ReLU activation function
* Sigmoid activation function
* Binary Crossentropy
* Adam optimizer
* Model training and validation
* Movie review sentiment classification

---

## ▶️ How to Run

### Open the Notebook

```text
movies.ipynb
```

Open it using **Jupyter Notebook** or **Google Colab**.

### Dataset

Place the following file in the required location:

```text
IMDB Dataset.csv
```

Then run all notebook cells sequentially.

---

## 📦 Requirements

```text
numpy
pandas
scikit-learn
tensorflow
keras
jupyter
```

---

## 👩‍💻 Author

**Sukhada Tamboli**

Interested in:

* Data Science
* Machine Learning
* Deep Learning
* Artificial Intelligence
* Natural Language Processing
* Python Development
