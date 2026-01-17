from uidai_data import load_uidai_data
from uidai_model import train_uidai_model
import numpy as np
import matplotlib.pyplot as plt

def main():
    print("=" * 60)
    print("🚀 UIDAI AADHAAR DATA INTELLIGENCE SYSTEM")
    print("=" * 60)

    # -----------------------------------
    # Load historical UIDAI data
    # -----------------------------------
    X, raw_df, scaler = load_uidai_data()

    # -----------------------------------
    # Train anomaly detection model
    # -----------------------------------
    model = train_uidai_model(X)

    # -----------------------------------
    # USER INPUT MODE
    # -----------------------------------
    print("\n✍️ ENTER NEW AADHAAR ACTIVITY RECORD")
    enrol = float(input("Enrolment Count: "))
    update = float(input("Update Count: "))
    month = int(input("Month (1–12): "))

    new_record = np.array([[enrol, update, month]])
    new_scaled = scaler.transform(new_record)

    # -----------------------------------
    # Prediction & confidence
    # -----------------------------------
    pred = model.predict(new_scaled)
    score = model.decision_function(new_scaled)

    # For single input → use absolute score
    confidence = abs(score[0])

    print("\n🔍 DECISION RESULT")
    if pred[0] == -1:
        print("⚠️ STATUS: ANOMALOUS ACTIVITY — INVESTIGATION REQUIRED")
    else:
        print("🟢 STATUS: NORMAL OPERATION")

    print(f"📊 Confidence Score: {confidence:.2f}")

    # -----------------------------------
    # GRAPH: Historical vs New Input
    # -----------------------------------
    scores_hist = model.decision_function(X)

    plt.hist(scores_hist, bins=30, alpha=0.7)
    plt.axvline(
        score[0],
        color="red",
        linestyle="--",
        linewidth=2,
        label="New Input"
    )

    plt.title("Operational Confidence Distribution")
    plt.xlabel("Decision Score (Higher = More Normal)")
    plt.ylabel("Frequency")
    plt.legend()
    plt.show()

    print("\n✅ DECISION COMPLETED SUCCESSFULLY")

if __name__ == "__main__":
    main()
