import numpy as np

def detect_uidai_anomalies(model, X):
    # Isolation Forest output:
    #  1 = normal
    # -1 = anomaly
    preds = model.predict(X)

    anomalies = preds == -1

    # Convert anomaly score to confidence (0–1)
    scores = model.decision_function(X)
    confidence = (scores - scores.min()) / (scores.max() - scores.min())

    print(f"⚠️ Anomalies detected: {anomalies.sum()}")

    return anomalies, confidence
