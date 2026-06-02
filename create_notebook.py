# Project summary: Utility script that programmatically generates a walkthrough notebook
# for the hybrid Autoencoder + SVM intrusion-detection pipeline.
import json

cells = []
def add_md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": [text + "\n"]})

def add_code(text):
    # split lines but keep \n
    lines = [line + "\n" if not line.endswith("\n") else line for line in text.split("\n")]
    if lines and lines[-1] == "\n":
        lines.pop()
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": lines})

add_md("# 🛡️ Hybrid Autoencoder + SVM Intrusion Detection Pipeline 🔥\nThis notebook implements the complete detection pipeline step-by-step, exactly as requested.")

add_md("## Step 0: Imports and Loading Models\nWe'll load your trained Autoencoder and SVM models, plus the dataset.")
add_code("""import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from tensorflow.keras.models import load_model

# Load Models
print("Loading models...")
# Using the models from your workspace
autoencoder = load_model('artifacts/autoencoder.keras') # Replace with 'autoencoder_model.keras' if needed
svm_model = joblib.load('svm_model.pkl') 

print("Models loaded successfully!")""")

add_md("## Step 1: Reconstruction Error (Core Idea)\nWe define a function to measure how well the autoencoder reconstructs the input.")
add_code("""def reconstruction_error(original, reconstructed):
    return np.mean(np.square(original - reconstructed), axis=1)""")

add_md("## Step 2: Get Errors from Model\nLet's load a subset of our data to test this out.")
add_code("""# Load 50k rows from a benign file for thresholding
print("Loading sample data...")
df = pd.read_csv("Monday-WorkingHours.pcap_ISCX.csv", nrows=50000)

# Clean and normalize the data
df.columns = df.columns.str.strip()
df.replace([np.inf, -np.inf], np.nan, inplace=True)
df.dropna(inplace=True)

# Separate features
X_test = df.drop("Label", axis=1).values if "Label" in df.columns else df.values

# Use the EXACT SAME scaler that was used during training
print("Normalizing data...")
scaler = joblib.load('artifacts/scaler.joblib')
X_test_scaled = scaler.transform(X_test)

print("Data shape:", X_test_scaled.shape)

# Get Reconstructions
print("Calculating reconstruction errors...")
reconstructed = autoencoder.predict(X_test_scaled)
errors = reconstruction_error(X_test_scaled, reconstructed)
print("Errors extracted!")""")

add_md("## Step 3: Set Threshold\nSetting threshold at the 95th percentile of normal data.")
add_code("""threshold = np.percentile(errors, 95)
print(f"Anomaly Threshold (95th percentile): {threshold:.4f}")""")

add_md("## Step 4: Detect Anomalies")
add_code("""def detect_anomaly(errs, thresh):
    return errs > thresh""")

add_md("## Step 5: Final Hybrid Pipeline (SVM + Autoencoder)\nCombining both models for robust detection.")
add_code("""# Helper logic to match model implementations
def final_prediction(sample):
    # Expand dims for single sample prediction
    sample_reshaped = sample.reshape(1, -1)
    
    # 1. Known Attack Check (SVM)
    svm_pred = svm_model.predict(sample_reshaped)[0]
    
    # If the SVM labels anything other than BENIGN/0/"normal", it's a known attack.
    if svm_pred != "BENIGN" and svm_pred != 0 and svm_pred != "normal":
        return "Known Attack"
        
    # 2. Potential Zero-Day Check (Autoencoder)
    reconstructed_sample = autoencoder.predict(sample_reshaped, verbose=0)
    error = np.mean((sample - reconstructed_sample[0]) ** 2)
    
    if error > threshold:
        return "Potential Zero-Day (Anomaly)"
        
    return "Normal" """)

add_md("## Step 6: Test with Synthetic Attacks\nLet's generate some heavy noise to simulate a zero-day and see if the Autoencoder catches it!")
add_code("""def generate_noise_attacks(data, num_samples=10, noise_factor=5.0):
    samples = data[:num_samples].copy()
    noise = np.random.normal(loc=0.0, scale=noise_factor, size=samples.shape)
    return samples + noise

synthetic_samples = generate_noise_attacks(X_test_scaled)

print("--- Testing Synthetic Zero-Day Attacks ---")
for i, sample in enumerate(synthetic_samples):
    pred = final_prediction(sample)
    print(f"Sample {i+1}: {pred}")""")

add_md("## Step 7: Visualize (For the Judges 🔥)\nVisualizing the distribution of normal errors against our calculated threshold.")
add_code("""plt.figure(figsize=(10, 6))
plt.hist(errors, bins=50, color='skyblue', edgecolor='black', alpha=0.7)
plt.axvline(threshold, color='red', linestyle='dashed', linewidth=2, label=f'Threshold ({threshold:.4f})')
plt.title("Autoencoder Reconstruction Error Distribution")
plt.xlabel("Mean Squared Error")
plt.ylabel("Frequency")
plt.legend()
plt.show()""")

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.13"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 4
}

with open("hybrid_ids_pipeline.ipynb", "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=2)
print("Created successfully!")
