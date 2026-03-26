from flask import Flask, render_template, request
import joblib
import pandas as pd
import numpy as np

app = Flask(__name__)

# Load the model
try:
    model = joblib.load('model_files/social_engineering_model.pkl')
except:
    model = None

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return "Model not found. Please train the model first.", 500
    
    # Get inputs from form
    try:
        features = [
            float(request.form['urgency']),
            float(request.form['authority']),
            float(request.form['greeting']),
            float(request.form['links']),
            float(request.form['attachments']),
            float(request.form['sensitive_info']),
            float(request.form['timing']),
            float(request.form['sender_rep'])
        ]
        
        # Prepare for prediction
        feature_names = ['urgency', 'authority', 'greeting', 'links', 'attachments', 'sensitive_info', 'timing', 'sender_rep']
        df = pd.DataFrame([features], columns=feature_names)
        
        prediction = model.predict(df)[0]
        probability = model.predict_proba(df)[0][1]
        
        result = "HACK" if prediction == 1 else "NOT A HACK"
        color = "danger" if prediction == 1 else "success"
        
        return render_template('index.html', result=result, color=color, probability=round(probability*100, 2))
    except Exception as e:
        return f"Error: {str(e)}", 400

@app.route('/dashboard')
def dashboard():
    # Accuracy from the training (stored in a way or just hardcoded for simplicity if needed, 
    # but let's assume we want to show the saved graphs)
    return render_template('dashboard.html')

if __name__ == '__main__':
    app.run(debug=True)
