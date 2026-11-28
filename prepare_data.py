import pandas as pd
import os

DATA_PATH = "data/doctor_notes.csv"
OUTPUT_PATH = "data/processed"

os.makedirs(OUTPUT_PATH, exist_ok=True)

def main():
    df = pd.read_csv(DATA_PATH)

    df = df.dropna()
    df['note'] = df['note'].astype(str)

    # Save processed data
    df.to_csv(os.path.join(OUTPUT_PATH, "doctor_notes_processed.csv"), index=False)

    print("✅ Dataset prepared successfully")

if __name__ == "__main__":
    main()
