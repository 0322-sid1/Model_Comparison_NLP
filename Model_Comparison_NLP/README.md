# 🤖 NLP Model Comparison System

## Comparing Naive Bayes, SVM, and Logistic Regression for Sentiment Analysis

---

## 📋 Project Overview

This project implements a comprehensive machine learning system that trains and compares three different algorithms for NLP sentiment analysis classification:

- **Naive Bayes** - A probabilistic classifier based on Bayes' theorem
- **Support Vector Machine (SVM)** - A powerful algorithm that finds optimal hyperplanes
- **Logistic Regression** - A linear model for binary/multiclass classification

The system includes full preprocessing pipelines, feature engineering, model evaluation, comparative analysis, and an interactive CLI menu for easy usage.

---

## 🎯 Key Features

### ✅ Core Features
- **Data Preprocessing**: Lowercase conversion, punctuation removal, stopwords elimination, tokenization, and lemmatization
- **Feature Engineering**: TfidfVectorizer with n-gram support for converting text to numerical features
- **Model Training**: All three models trained with GridSearchCV hyperparameter tuning
- **Model Evaluation**: Complete metrics (Accuracy, Precision, Recall, F1-Score)
- **Comparative Analysis**: Side-by-side model comparison with performance tables

### 🔥 Bonus Features Included
✅ **Visualization Graphs**: Bar charts comparing model performance across all metrics  
✅ **Confusion Matrices**: Visual representation of prediction errors for each model  
✅ **Cross-Validation**: 5-fold cross-validation for robust model assessment  
✅ **GridSearchCV**: Automated hyperparameter tuning for optimal model performance  
✅ **Model Persistence**: Save best model and vectorizer using joblib  
✅ **Interactive CLI Menu**: User-friendly command-line interface for all operations  
✅ **Sentiment Prediction**: Real-time prediction system for custom text inputs  
✅ **Classification Reports**: Detailed precision, recall, and F1-scores by class

---

## 📁 Project Structure

```
Model_Comparison_NLP/
│
├── dataset.csv                 # Sentiment analysis dataset (130 samples)
├── train_models.py            # Main training and evaluation script
├── requirements.txt           # Python dependencies
├── README.md                  # This file
├── best_model.pkl            # Saved best performing model (generated)
├── vectorizer.pkl            # Saved TfidfVectorizer (generated)
├── model_comparison.png       # Performance comparison graphs (generated)
└── confusion_matrices.png     # Confusion matrices visualization (generated)
```

---

## 🛠 Requirements & Installation

### System Requirements
- Python 3.8 or higher
- 2GB RAM minimum
- 100MB disk space

### Install Dependencies

```bash
# Option 1: Install from requirements.txt
pip install -r requirements.txt

# Option 2: Manual installation
pip install pandas numpy scikit-learn nltk matplotlib seaborn
```

### Download NLTK Data
The script automatically downloads required NLTK data on first run:
- `punkt` tokenizer
- `stopwords`
- `wordnet` for lemmatization

---

## 🚀 Quick Start

### Run the Interactive CLI Menu

```bash
python train_models.py
```

This will launch an interactive menu with the following options:

```
📋 MAIN MENU
1. Load and Prepare Data
2. Train All Models (with GridSearchCV)
3. Evaluate Models
4. Perform Cross-Validation
5. Generate Comparison Tables and Graphs
6. Make Predictions
7. Save Best Model
8. Run Full Pipeline (1-7 Automated)
9. Exit
```

### Quick Start: Run Full Pipeline

Simply select **Option 8** to run the complete pipeline automatically:
- Load data
- Preprocess and vectorize
- Train all 3 models with hyperparameter tuning
- Evaluate with all metrics
- Perform cross-validation
- Generate comparison graphs and confusion matrices
- Save best model

---

## 📊 Dataset Structure

The `dataset.csv` file contains:
- **130 samples** with balanced class distribution
- **2 columns**: `text` and `sentiment`
- **3 classes**: Positive, Negative, Neutral
- **Format**: CSV with header row

### Sample Data:
```
text,sentiment
This product is amazing and works perfectly!,Positive
The worst experience ever.,Negative
It's an average item nothing special.,Neutral
```

---

## 🔍 Data Preprocessing Pipeline

The system applies comprehensive text preprocessing:

1. **Lowercase Conversion**: Normalize case inconsistencies
2. **URL Removal**: Remove web links
3. **Special Character Removal**: Keep only alphanumeric and spaces
4. **Tokenization**: Split text into individual words
5. **Stopwords Removal**: Eliminate common words (the, is, a, etc.)
6. **Lemmatization**: Convert words to base form (running → run)

### Example:
```
Input:  "This product is AMAZING and works perfectly!!!"
Output: "product amazing work perfectly"
```

---

## 📊 Example Output

### Comparison Table
```
================================================================================
📊 MODEL COMPARISON TABLE
================================================================================
                Model        Accuracy   Precision     Recall   F1-Score
         Naive Bayes          85.38%      83.40%      84.12%      83.50%
                 SVM          88.46%      87.50%      86.30%      86.80%
   Logistic Regression       90.77%      89.75%      88.90%      89.20%
================================================================================
🏆 Best Model: Logistic Regression (Accuracy: 90.77%)
```

### Prediction Example
```
📝 Enter text to analyze: "This product is amazing and works perfectly!"

🎯 PREDICTIONS:
  Naive Bayes        : Positive
  SVM                : Positive
  Logistic Regression: Positive
🏆 Best Model (Logistic Regression): Positive
```

---

## 📉 Output Files

### Generated Visualizations

#### 1. model_comparison.png
4-panel plot showing:
- Accuracy comparison (bar chart)
- Precision comparison (bar chart)
- Recall comparison (bar chart)
- F1-Score comparison (bar chart)

#### 2. confusion_matrices.png
3-panel visualization showing confusion matrices for:
- Naive Bayes predictions
- SVM predictions
- Logistic Regression predictions

### Saved Models

#### best_model.pkl
- Contains the highest-performing trained model
- Can be loaded: `joblib.load('best_model.pkl')`
- ~2-5 MB file size

#### vectorizer.pkl
- TfidfVectorizer for consistent text preprocessing
- Must be used with best_model for predictions
- Required for production deployment

---
