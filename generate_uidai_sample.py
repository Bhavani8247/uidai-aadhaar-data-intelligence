import os
import pandas as pd
import numpy as np

def generate_uidai_sample(rows=500):
    np.random.seed(42)

    states = ["Andhra Pradesh", "Telangana", "Karnataka", "Tamil Nadu", "Maharashtra"]
    districts = ["District A", "District B", "District C", "District D"]

    data = {
        "State": np.random.choice(states, rows),
        "District": np.random.choice(districts, rows),
        "Enrolment_Count": np.random.poisson(lam=1200, size=rows),
        "Update_Count": np.random.poisson(lam=800, size=rows),
        "Month": np.random.randint(1, 13, rows)
    }

    df = pd.DataFrame(data)

    # 🔴 FORCE SAVE IN CURRENT SCRIPT DIRECTORY
    base_dir = os.path.dirname(os.path.abspath(__file__))
    output_path = os.path.join(base_dir, "uidai_sample_data.csv")

    df.to_csv(output_path, index=False)

    print("✅ UIDAI sample dataset generated at:")
    print(output_path)

if __name__ == "__main__":
    generate_uidai_sample()
