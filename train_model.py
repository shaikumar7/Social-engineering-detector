import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, recall_score
import joblib
import matplotlib.pyplot as plt
import os
from generate_data import generate_data

def train_and_evaluate():
    print("Loading data for training...")
    # Generate data using the separated function
    df = generate_data()
    
    X = df.drop('label', axis=1)
    y = df['label']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("Training Random Forest model...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    
    print(f"Calculated Accuracy: {acc:.4f}")
    
    os.makedirs('static/images', exist_ok=True)
    
    # Generate individual graphs
    metrics = {'accuracy': acc, 'f1': f1, 'recall': rec}
    colors = {'accuracy': 'skyblue', 'f1': 'salmon', 'recall': 'lightgreen'}
    
    for name, value in metrics.items():
        plt.figure(figsize=(6, 4))
        plt.bar([name.capitalize()], [value], color=colors[name])
        plt.ylim(0, 1.1)
        plt.title(f'{name.capitalize()} Score')
        plt.text(0, value + 0.02, f"{value:.4f}", ha='center')
        plt.savefig(f'static/images/{name}_graph.png')
        plt.close()

    # Accuracy Curve
    train_acc = accuracy_score(y_train, model.predict(X_train))
    plt.figure(figsize=(6, 4))
    plt.bar(['Train Accuracy', 'Test Accuracy'], [train_acc, acc], color=['blue', 'green'])
    plt.ylim(0, 1.1)
    plt.title('Accuracy Curve (Train vs Test)')
    plt.savefig('static/images/accuracy_curve.png')
    plt.close()
    
    os.makedirs('model_files', exist_ok=True)
    joblib.dump(model, 'model_files/social_engineering_model.pkl')
    print("Model saved to model_files/social_engineering_model.pkl")

if __name__ == "__main__":
    train_and_evaluate()
