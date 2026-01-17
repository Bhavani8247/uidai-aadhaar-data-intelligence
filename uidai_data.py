import pandas as pd
from sklearn.preprocessing import StandardScaler

def load_uidai_data(csv_path="uidai_sample_data.csv"):
    df = pd.read_csv(csv_path)

    features = df[[
        "Enrolment_Count",
        "Update_Count",
        "Month"
    ]]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(features)

    return X_scaled, df, scaler
