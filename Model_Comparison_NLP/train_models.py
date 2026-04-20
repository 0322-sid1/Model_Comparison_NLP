import pandas as pd
import numpy as np
import re
import joblib
import warnings
import os
from pathlib import Path

# Data processing and ML libraries
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression

# NLP libraries
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# Import evaluation module
from evaluate import ModelEvaluator

# Suppress warnings
warnings.filterwarnings('ignore')

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')


# DATA PREPROCESSING CLASS
class TextPreprocessor:
    """Handle all text preprocessing operations"""
    
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
    
    def preprocess_text(self, text):
        """
        Complete preprocessing pipeline:
        1. Convert to lowercase
        2. Remove URLs and special characters
        3. Remove punctuation
        4. Tokenization
        5. Remove stopwords
        6. Lemmatization
        """
        # Convert to lowercase
        text = str(text).lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+', '', text)
        
        # Remove special characters and digits
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Tokenization
        words = word_tokenize(text)
        
        # Remove stopwords and lemmatize
        words = [self.lemmatizer.lemmatize(word) for word in words 
                if word not in self.stop_words and len(word) > 2]
        
        return ' '.join(words)


# ================================================================================
# MODEL TRAINING CLASS
# ================================================================================
class ModelTrainer:
    """Handle model training operations"""
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.preprocessor = TextPreprocessor()
        self.models = {}
        self.results = {}
        self.vectorizer = None
        self.best_model_name = None
        self.best_model = None
        self.X_test = None
        self.y_test = None
        self.predictions = {}
    
    def load_data(self, filepath):
        """Load dataset from CSV file"""
        print("\n📂 Loading dataset...")
        df = pd.read_csv(filepath)
        print(f"✓ Dataset loaded: {len(df)} samples")
        print(f"✓ Columns: {df.columns.tolist()}")
        print(f"\nClass distribution:")
        print(df['sentiment'].value_counts())
        return df
    
    def preprocess_data(self, texts):
        """Apply preprocessing to all texts"""
        print("\n🔄 Preprocessing text data...")
        processed_texts = []
        for i, text in enumerate(texts):
            if (i + 1) % 50 == 0:
                print(f"   Processed {i + 1}/{len(texts)} texts")
            processed_texts.append(self.preprocessor.preprocess_text(text))
        print(f"✓ All {len(texts)} texts preprocessed successfully")
        return processed_texts
    
    def prepare_data(self, df, test_size=0.2):
        """Split and vectorize data"""
        print("\n⚙️ Preparing data for training...")
        
        # Preprocess texts
        texts = self.preprocess_data(df['text'].values)
        
        # Map sentiment labels
        label_map = {'Positive': 1, 'Negative': 0, 'Neutral': 2}
        y_numeric = df['sentiment'].map(label_map)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            texts, y_numeric, test_size=test_size, random_state=self.random_state
        )
        
        # Vectorize using TfidfVectorizer
        print("   Vectorizing text using TfidfVectorizer...")
        self.vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
        X_train_vec = self.vectorizer.fit_transform(X_train)
        X_test_vec = self.vectorizer.transform(X_test)
        
        print(f"✓ Data split: {len(X_train)} train, {len(X_test)} test")
        print(f"✓ Feature vector size: {X_train_vec.shape[1]} features")
        
        self.X_test = X_test_vec
        self.y_test = y_test
        
        return X_train_vec, X_test_vec, y_train, y_test
    
    def train_models(self, X_train, y_train):
        """Train all three models with GridSearchCV tuning"""
        print("\n🤖 Training models with GridSearchCV tuning...\n")
        
        # 1. Multinomial Naive Bayes
        print("1️⃣ Training Naive Bayes...")
        param_grid_nb = {'alpha': [0.1, 0.5, 1.0]}
        nb = GridSearchCV(MultinomialNB(), param_grid_nb, cv=5)
        nb.fit(X_train, y_train)
        self.models['Naive Bayes'] = nb.best_estimator_
        print(f"   ✓ Best alpha: {nb.best_params_['alpha']}")
        
        # 2. Support Vector Machine
        print("\n2️⃣ Training Support Vector Machine (SVM)...")
        param_grid_svm = {'C': [0.1, 1, 10], 'loss': ['squared_hinge']}
        svm = GridSearchCV(LinearSVC(max_iter=2000, random_state=self.random_state), 
                          param_grid_svm, cv=5)
        svm.fit(X_train, y_train)
        self.models['SVM'] = svm.best_estimator_
        print(f"   ✓ Best C: {svm.best_params_['C']}")
        
        # 3. Logistic Regression
        print("\n3️⃣ Training Logistic Regression...")
        param_grid_lr = {'C': [0.1, 1, 10], 'max_iter': [100, 200]}
        lr = GridSearchCV(LogisticRegression(random_state=self.random_state), 
                         param_grid_lr, cv=5)
        lr.fit(X_train, y_train)
        self.models['Logistic Regression'] = lr.best_estimator_
        print(f"   ✓ Best C: {lr.best_params_['C']}")
        print(f"   ✓ Best max_iter: {lr.best_params_['max_iter']}")
        
        print("\n✅ All models trained successfully!")
    
    def predict_sentiment(self, text):
        """Predict sentiment using all models"""
        # Preprocess text
        processed_text = self.preprocessor.preprocess_text(text)
        
        # Vectorize
        text_vec = self.vectorizer.transform([processed_text])
        
        # Map predictions
        label_map_reverse = {0: 'Negative', 1: 'Positive', 2: 'Neutral'}
        
        predictions = {}
        for model_name, model in self.models.items():
            pred = model.predict(text_vec)[0]
            predictions[model_name] = label_map_reverse[pred]
        
        return predictions


# ================================================================================
# CLI MENU SYSTEM
# ================================================================================
class CLIMenu:
    """Interactive CLI menu system"""
    
    def __init__(self, trainer, evaluator=None):
        self.trainer = trainer
        self.evaluator = evaluator
        self.X_train = None
        self.y_train = None
    
    def clear_screen(self):
        """Clear console screen"""
        os.system('cls' if os.name == 'nt' else 'clear')
    
    def print_header(self):
        """Print application header"""
        print("\n" + "="*80)
        print("                  🤖 NLP MODEL COMPARISON SYSTEM 🤖")
        print("         Comparing Naive Bayes, SVM, and Logistic Regression")
        print("="*80)
    
    def print_menu(self):
        """Display main menu"""
        print("\n" + "-"*80)
        print("📋 MAIN MENU")
        print("-"*80)
        print("1. Load and Prepare Data")
        print("2. Train All Models (with GridSearchCV)")
        print("3. Evaluate Models")
        print("4. Perform Cross-Validation")
        print("5. Generate Comparison Tables and Graphs")
        print("6. Make Predictions")
        print("7. Save Best Model")
        print("8. Run Full Pipeline (1-7 Automated)")
        print("9. Exit")
        print("-"*80)
    
    def run_full_pipeline(self, dataset_path='dataset.csv'):
        """Run complete pipeline automatically"""
        print("\n⚙️ Running Full Pipeline...\n")
        
        try:
            # Load data
            df = self.trainer.load_data(dataset_path)
            
            # Prepare data
            X_train, X_test, y_train, y_test = self.trainer.prepare_data(df)
            self.X_train = X_train
            self.y_train = y_train
            
            # Train models
            self.trainer.train_models(X_train, y_train)
            
            # Evaluate models
            if self.evaluator:
                self.evaluator.evaluate_models(X_test, y_test)
                self.evaluator.perform_cross_validation(X_train, y_train)
                self.evaluator.generate_comparison_table()
                self.evaluator.plot_performance_comparison()
                self.evaluator.plot_confusion_matrices()
                self.evaluator.save_best_model()
            
            print("\n✅ Full pipeline completed successfully!")
            
        except Exception as e:
            print(f"\n❌ Error during pipeline execution: {str(e)}")
    
    def prediction_menu(self):
        """Interactive prediction menu"""
        print("\n" + "-"*80)
        print("🔮 SENTIMENT PREDICTION")
        print("-"*80)
        
        if not self.trainer.models:
            print("❌ Models not trained yet. Please train models first.")
            return
        
        while True:
            text = input("\n📝 Enter text to analyze (or 'back' to return): ").strip()
            
            if text.lower() == 'back':
                break
            
            if not text:
                print("⚠️ Please enter some text.")
                continue
            
            # Get predictions from all models
            predictions = self.trainer.predict_sentiment(text)
            
            print("\n" + "-"*40)
            print("🎯 PREDICTIONS:")
            print("-"*40)
            for model_name, pred in predictions.items():
                print(f"  {model_name:20s}: {pred}")
            print("-"*40)
            if self.trainer.best_model_name:
                print(f"🏆 Best Model ({self.trainer.best_model_name}): "
                      f"{predictions[self.trainer.best_model_name]}")
            print("-"*40)
    
    def run(self):
        """Main CLI loop"""
        while True:
            self.clear_screen()
            self.print_header()
            self.print_menu()
            
            choice = input("👉 Select option (1-9): ").strip()
            
            try:
                if choice == '1':
                    print("\n📂 Loading dataset...")
                    df = self.trainer.load_data('dataset.csv')
                    print("\n⚙️ Preparing data for training...")
                    X_train, X_test, y_train, y_test = self.trainer.prepare_data(df)
                    self.X_train = X_train
                    self.y_train = y_train
                    print("\n✅ Data prepared! You can now train models.")
                    input("\nPress Enter to continue...")
                
                elif choice == '2':
                    if self.X_train is None:
                        print("\n❌ Please load data first (Option 1)")
                    else:
                        self.trainer.train_models(self.X_train, self.y_train)
                        print("\n✅ Models trained! You can now evaluate them.")
                    input("\nPress Enter to continue...")
                
                elif choice == '3':
                    if not self.trainer.models:
                        print("\n❌ Please train models first (Option 2)")
                    elif not self.evaluator:
                        print("\n❌ Evaluator not initialized")
                    else:
                        self.evaluator.evaluate_models(self.trainer.X_test, 
                                                       self.trainer.y_test)
                        print("\n✅ Models evaluated!")
                    input("\nPress Enter to continue...")
                
                elif choice == '4':
                    if self.X_train is None or not self.trainer.models:
                        print("\n❌ Please load data and train models first")
                    elif not self.evaluator:
                        print("\n❌ Evaluator not initialized")
                    else:
                        self.evaluator.perform_cross_validation(self.X_train, 
                                                                 self.y_train)
                    input("\nPress Enter to continue...")
                
                elif choice == '5':
                    if not self.evaluator or not self.trainer.results:
                        print("\n❌ Please evaluate models first (Option 3)")
                    else:
                        self.evaluator.generate_comparison_table()
                        self.evaluator.plot_performance_comparison()
                        self.evaluator.plot_confusion_matrices()
                        print("\n✅ Comparison analysis completed!")
                    input("\nPress Enter to continue...")
                
                elif choice == '6':
                    self.prediction_menu()
                
                elif choice == '7':
                    if not self.trainer.best_model or not self.evaluator:
                        print("\n❌ Please evaluate models first to find best model")
                    else:
                        self.evaluator.save_best_model()
                    input("\nPress Enter to continue...")
                
                elif choice == '8':
                    self.run_full_pipeline()
                    input("\nPress Enter to continue...")
                
                elif choice == '9':
                    print("\n👋 Thank you for using NLP Model Comparison System!")
                    print("Goodbye!\n")
                    break
                
                else:
                    print("\n❌ Invalid option. Please select 1-9.")
                    input("\nPress Enter to continue...")
            
            except Exception as e:
                print(f"\n❌ Error: {str(e)}")
                input("\nPress Enter to continue...")


# ================================================================================
# MAIN EXECUTION
# ================================================================================
def main():
    """Main entry point"""
    print("\n🚀 Initializing NLP Model Comparison System...\n")
    
    # Check if dataset exists
    if not Path('dataset.csv').exists():
        print("❌ Error: dataset.csv not found in current directory.")
        print("Please ensure dataset.csv exists in the same directory as this script.")
        return
    
    # Initialize components
    trainer = ModelTrainer()
    evaluator = ModelEvaluator(trainer)
    cli = CLIMenu(trainer, evaluator)
    
    # Run interactive menu
    cli.run()


if __name__ == "__main__":
    main()
