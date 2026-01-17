from sklearn.ensemble import IsolationForest

def train_uidai_model(X):
    print("🧠 Training anomaly detection model...")

    model = IsolationForest(
        n_estimators=100,
        contamination=0.05,
        random_state=42
    )

    model.fit(X)
    return model
