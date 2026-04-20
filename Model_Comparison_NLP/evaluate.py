"""
================================================================================
                 NLP MODEL COMPARISON SYSTEM - EVALUATE MODULE
        Evaluation, Comparison, and Visualization Functions
================================================================================
Task: Sentiment Analysis Classification - Evaluation Pipeline
Author: AI Intern
Date: April 2026
================================================================================
"""

import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

# ================================================================================
# MODEL EVALUATION CLASS
# ================================================================================
class ModelEvaluator:
    """Evaluate, compare, and visualize multiple NLP models"""
    
    def __init__(self, comparator):
        """Initialize with a trained ModelComparator instance"""
        self.comparator = comparator
    
    def evaluate_models(self, X_test, y_test):
        """Evaluate all trained models and store results"""
        print("\n📊 Evaluating models...\n")
        
        if not self.comparator.models:
            print("❌ No models found. Please train models first.")
            return
        
        from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score)
        
        for model_name, model in self.comparator.models.items():
            print(f"Evaluating {model_name}...")
            
            # Make predictions
            y_pred = model.predict(X_test)
            self.comparator.predictions[model_name] = y_pred
            
            # Calculate metrics
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, average='weighted')
            recall = recall_score(y_test, y_pred, average='weighted')
            f1 = f1_score(y_test, y_pred, average='weighted')
            
            # Store results
            self.comparator.results[model_name] = {
                'Accuracy': accuracy,
                'Precision': precision,
                'Recall': recall,
                'F1-Score': f1,
                'y_true': y_test,
                'y_pred': y_pred
            }
            
            print(f"  ✓ Accuracy:  {accuracy:.4f}")
            print(f"  ✓ Precision: {precision:.4f}")
            print(f"  ✓ Recall:    {recall:.4f}")
            print(f"  ✓ F1-Score:  {f1:.4f}\n")
        
        # Identify best model
        self.comparator.best_model_name = max(self.comparator.results, 
                                   key=lambda x: self.comparator.results[x]['Accuracy'])
        self.comparator.best_model = self.comparator.models[self.comparator.best_model_name]
        print(f"🏆 Best Model: {self.comparator.best_model_name} "
              f"(Accuracy: {self.comparator.results[self.comparator.best_model_name]['Accuracy']:.4f})")
    
    def perform_cross_validation(self, X_train, y_train):
        """Perform 5-fold cross-validation for all models"""
        from sklearn.model_selection import cross_val_score
        
        print("\n🔄 Performing 5-Fold Cross-Validation...\n")
        
        cv_results = {}
        for model_name in self.comparator.models:
            scores = cross_val_score(self.comparator.models[model_name], X_train, y_train, 
                                    cv=5, scoring='accuracy')
            cv_results[model_name] = scores
            print(f"{model_name}:")
            print(f"  CV Scores: {[f'{s:.4f}' for s in scores]}")
            print(f"  Mean: {scores.mean():.4f}, Std: {scores.std():.4f}\n")
        
        return cv_results
    
    def generate_comparison_table(self):
        """Generate comparison table of all models"""
        print("\n" + "="*80)
        print("📊 MODEL COMPARISON TABLE")
        print("="*80)
        
        if not self.comparator.results:
            print("❌ No evaluation results found. Please evaluate models first.")
            return None
        
        comparison_df = pd.DataFrame({
            'Model': list(self.comparator.results.keys()),
            'Accuracy': [self.comparator.results[m]['Accuracy'] for m in self.comparator.results],
            'Precision': [self.comparator.results[m]['Precision'] for m in self.comparator.results],
            'Recall': [self.comparator.results[m]['Recall'] for m in self.comparator.results],
            'F1-Score': [self.comparator.results[m]['F1-Score'] for m in self.comparator.results]
        })
        
        # Format percentages
        for col in ['Accuracy', 'Precision', 'Recall', 'F1-Score']:
            comparison_df[col] = comparison_df[col].apply(lambda x: f"{x*100:.2f}%")
        
        print(comparison_df.to_string(index=False))
        print("="*80)
        
        return comparison_df
    
    def plot_performance_comparison(self):
        """Plot comparison graphs for all models"""
        print("\n📈 Generating performance comparison plots...\n")
        
        if not self.comparator.results:
            print("❌ No evaluation results found. Please evaluate models first.")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold')
        
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
        
        for idx, metric in enumerate(metrics):
            ax = axes[idx // 2, idx % 2]
            
            values = [self.comparator.results[model][metric] for model in self.comparator.models]
            bars = ax.bar(self.comparator.models.keys(), values, color=colors, alpha=0.8, 
                         edgecolor='black', linewidth=1.5)
            
            # Add value labels on bars
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.4f}', ha='center', va='bottom', fontweight='bold')
            
            ax.set_ylabel(metric, fontweight='bold')
            ax.set_ylim([0, 1])
            ax.set_title(f'{metric} Comparison', fontweight='bold')
            ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
        print("✓ Comparison plot saved as 'model_comparison.png'")
        plt.close()
    
    def plot_confusion_matrices(self):
        """Plot confusion matrices for all models"""
        print("\n🔍 Generating confusion matrices...\n")
        
        if not self.comparator.results:
            print("❌ No evaluation results found. Please evaluate models first.")
            return
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        fig.suptitle('Confusion Matrices', fontsize=14, fontweight='bold')
        
        label_names = ['Negative', 'Positive', 'Neutral']
        
        for idx, (model_name, model) in enumerate(self.comparator.models.items()):
            y_true = self.comparator.results[model_name]['y_true']
            y_pred = self.comparator.results[model_name]['y_pred']
            
            cm = confusion_matrix(y_true, y_pred)
            
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx],
                       xticklabels=label_names, yticklabels=label_names,
                       cbar=False)
            axes[idx].set_title(model_name, fontweight='bold')
            axes[idx].set_ylabel('True Label')
            axes[idx].set_xlabel('Predicted Label')
        
        plt.tight_layout()
        plt.savefig('confusion_matrices.png', dpi=300, bbox_inches='tight')
        print("✓ Confusion matrices saved as 'confusion_matrices.png'")
        plt.close()
    
    def save_best_model(self):
        """Save the best model and vectorizer using joblib"""
        if not self.comparator.best_model:
            print("❌ No best model found. Please evaluate models first.")
            return
        
        print(f"\n💾 Saving best model ({self.comparator.best_model_name})...\n")
        
        joblib.dump(self.comparator.best_model, 'best_model.pkl')
        joblib.dump(self.comparator.vectorizer, 'vectorizer.pkl')
        
        print(f"✓ Best model saved as 'best_model.pkl'")
        print(f"✓ Vectorizer saved as 'vectorizer.pkl'")


# ================================================================================
# EVALUATION MENU SYSTEM
# ================================================================================
class EvaluationMenu:
    """Interactive evaluation menu"""
    
    def __init__(self, evaluator):
        self.evaluator = evaluator
        self.comparator = evaluator.comparator
    
    def run_full_evaluation(self, X_train=None, y_train=None):
        """Run complete evaluation pipeline"""
        print("\n⚙️ Running Full Evaluation Pipeline...\n")
        
        try:
            # Evaluate models
            self.evaluator.evaluate_models(self.comparator.X_test, self.comparator.y_test)
            
            # Perform cross-validation
            if X_train is not None and y_train is not None:
                self.evaluator.perform_cross_validation(X_train, y_train)
            
            # Generate comparisons
            self.evaluator.generate_comparison_table()
            self.evaluator.plot_performance_comparison()
            self.evaluator.plot_confusion_matrices()
            
            # Save best model
            self.evaluator.save_best_model()
            
            print("\n✅ Full evaluation pipeline completed successfully!")
            
        except Exception as e:
            print(f"\n❌ Error during evaluation: {str(e)}")
    
    def print_evaluation_menu(self):
        """Display evaluation menu"""
        print("\n" + "-"*80)
        print("📊 EVALUATION MENU")
        print("-"*80)
        print("1. Evaluate All Models")
        print("2. Perform Cross-Validation")
        print("3. Generate Comparison Table")
        print("4. Plot Performance Comparison")
        print("5. Plot Confusion Matrices")
        print("6. Save Best Model")
        print("7. Run Full Evaluation (1-6)")
        print("8. Back to Main Menu")
        print("-"*80)


if __name__ == "__main__":
    print("This module should be imported from train_models.py")
