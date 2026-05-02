import warnings
warnings.filterwarnings("ignore")

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# ----------------------------------------------------------
# CONFIGURATION
# ----------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(SCRIPT_DIR, "student_data.csv")

def main():
    print("\n" + "="*60)
    print(" TASK 2: PREDICTIVE ANALYSIS USING MACHINE LEARNING")
    print("         (Student Pass/Fail Prediction)")
    print("="*60)

    # ---------------------------------------------------------
    # 1. LOAD DATASET
    # ---------------------------------------------------------
    print("\n[1] Loading Dataset: student_data.csv ...")
    df = pd.read_csv(DATASET_PATH)
    print(f"    Dataset Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"\n    First 5 rows:")
    print(df.head().to_string(index=False))

    # ---------------------------------------------------------
    # 2. FEATURE SELECTION (manual selection shown, then auto)
    # ---------------------------------------------------------
    print("\n[2] Performing Feature Selection...")
    feature_cols = ["age", "study_hours", "attendance", "prev_score", "assignments"]
    target_col   = "passed"

    X = df[feature_cols]
    y = df[target_col]

    # AutoSelect top 4 using ANOVA F-score
    selector = SelectKBest(score_func=f_classif, k=4)
    selector.fit(X, y)
    selected_features = [feature_cols[i] for i in selector.get_support(indices=True)]

    print(f"    All Features    : {feature_cols}")
    print(f"    Selected (Top 4): {selected_features}")

    X_selected = df[selected_features]

    # ---------------------------------------------------------
    # 3. SPLIT DATA
    # ---------------------------------------------------------
    print("\n[3] Splitting data (80% Train / 20% Test)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X_selected, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"    Training Samples : {len(X_train)}")
    print(f"    Testing Samples  : {len(X_test)}")

    # ---------------------------------------------------------
    # 4. SCALE FEATURES
    # ---------------------------------------------------------
    print("\n[4] Scaling Features (StandardScaler)...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    # ---------------------------------------------------------
    # 5. TRAIN MODEL
    # ---------------------------------------------------------
    print("\n[5] Training Model: Random Forest Classifier...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train_scaled, y_train)
    print("    Model Training Complete!")

    # ---------------------------------------------------------
    # 6. EVALUATE MODEL
    # ---------------------------------------------------------
    print("\n[6] Evaluating Model on Test Data...")
    y_pred = model.predict(X_test_scaled)

    accuracy = accuracy_score(y_test, y_pred)
    print(f"\n    Accuracy Score: {accuracy * 100:.2f}%")

    print("\n    Classification Report:")
    print("    " + "-"*52)
    report = classification_report(y_test, y_pred, target_names=["Failed (0)", "Passed (1)"])
    for line in report.splitlines():
        print("    " + line)
    print("    " + "-"*52)

    print("\n    Confusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(f"    [[TN={cm[0][0]}  FP={cm[0][1]}]")
    print(f"     [FN={cm[1][0]}  TP={cm[1][1]}]]")

    print("\n" + "="*60)
    print(" ANALYSIS COMPLETE")
    print("="*60 + "\n")

if __name__ == "__main__":
    main()
