"""Trains the lead-conversion model and writes metrics.json."""
import json, pathlib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
import joblib

TARGET = "converted"

def main():
    df = pd.read_csv("data/leads.csv")
    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=200, max_depth=1, random_state=42, n_jobs=-1
    )
    model.fit(X_train, y_train)

    auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])

    pathlib.Path("artifacts").mkdir(exist_ok=True)
    joblib.dump(model, "artifacts/model.pkl")
    json.dump({"auc": round(float(auc), 4), "rows": len(df)},
              open("artifacts/metrics.json", "w"), indent=2)

    print(f"Trained on {len(X_train)} rows. Test AUC = {auc:.4f}")
    return auc

if __name__ == "__main__":
    main()
