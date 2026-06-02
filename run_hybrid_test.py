"""Quick sanity-check script for the hybrid IDS artifacts.

This is not a full benchmark. It is a lightweight smoke test that answers:
- can the saved models and scaler be loaded?
- do benign samples mostly look normal?
- do noisy synthetic samples get flagged more often?
"""
import numpy as np
import pandas as pd
import joblib
from tensorflow.keras.models import load_model

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' # Hide tensorflow warnings

print("Step 1: Loading models...")
autoencoder = load_model('artifacts_test/autoencoder.keras') 
svm_model = joblib.load('artifacts_test/ocsvm.joblib') 
print("Models loaded successfully from 'artifacts_test'!")

def reconstruction_error(original, reconstructed):
    # Matches the scoring logic used elsewhere in the project: one mean-squared error
    # value per sample row.
    return np.mean(np.square(original - reconstructed), axis=1)

print("\nStep 2: Loading sample benign data from Monday-WorkingHours.pcap_ISCX.csv...")
df = pd.read_csv("Monday-WorkingHours.pcap_ISCX.csv", nrows=5000)
df.columns = df.columns.str.strip()
df.replace([np.inf, -np.inf], np.nan, inplace=True)
df.dropna(inplace=True)

# The smoke test does not use the label column as a feature. If the CSV lacks labels,
# it still proceeds using the raw numeric matrix.
X_test = df.drop("Label", axis=1).values if "Label" in df.columns else df.values

print("Normalizing data using saved scaler...")
scaler = joblib.load('artifacts_test/scaler.joblib')
X_test_scaled = scaler.transform(X_test)
print("Data shape:", X_test_scaled.shape)

print("\nStep 3: Calculating expected reconstruction errors...")
reconstructed = autoencoder.predict(X_test_scaled, verbose=0)
errors = reconstruction_error(X_test_scaled, reconstructed)

# This script derives a local threshold from the loaded benign sample itself instead of
# reading one from metadata. That makes it self-contained, but it also means the exact
# cutoff can differ from the main production/demo threshold.
threshold = np.percentile(errors, 95)
print(f"--> Calculated Anomaly Threshold (95th percentile): {threshold:.4f}")

def final_prediction(sample):
    sample_reshaped = sample.reshape(1, -1)
    
    # 1. Known Attack Check:
    # The OCSVM acts first here because it gives a crisp inlier/outlier decision over the
    # latent or transformed space the model was trained on.
    svm_pred = svm_model.predict(sample_reshaped)[0]
    if svm_pred == -1:
        return f"🚨 Known Attack (OCSVM flagged outlier)"
        
    # 2. Potential Zero-Day Check:
    # If the sample is not a strong OCSVM outlier, fall back to reconstruction error to
    # catch unusual patterns that still evade the boundary-based detector.
    reconstructed_sample = autoencoder.predict(sample_reshaped, verbose=0)
    error = np.mean((sample - reconstructed_sample[0]) ** 2)
    
    if error > threshold:
        return f"⚠️ Potential Zero-Day Anomaly (Error: {error:.4f} > {threshold:.4f})"
        
    return "✅ Normal"

def generate_noise_attacks(data, num_samples=10, noise_factor=7.0):
    # Synthetic attacks are created by pushing benign points away from their original
    # location with additive Gaussian noise. This is a simple test input generator, not
    # a true representation of real-world attacker tradecraft.
    samples = data[:num_samples].copy()
    noise = np.random.normal(loc=0.0, scale=noise_factor, size=samples.shape)
    return samples + noise

synthetic_samples = generate_noise_attacks(X_test_scaled)
normal_samples = X_test_scaled[:5]

print("\n--- Testing 5 Normal Samples (Should be Normal) ---")
for i, sample in enumerate(normal_samples):
    print(f"Normal Sample {i+1}: {final_prediction(sample)}")

print("\n--- Testing 10 Synthetic Zero-Day Attacks (Should be Anomalies) ---")
for i, sample in enumerate(synthetic_samples):
    print(f"Synthetic Attack {i+1}: {final_prediction(sample)}")
