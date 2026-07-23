import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, average_precision_score, roc_auc_score

def train_and_save_model():
    print("📥 Loading dataset from data/creditcard.csv...")
    if not os.path.exists("data/creditcard.csv"):
        raise FileNotFoundError("Dataset not found! Please place 'creditcard.csv' inside the 'data/' folder.")
        
    df = pd.read_csv("data/creditcard.csv")
    
    print("⚙️ Preprocessing Amount and Time features...")
    scaler = RobustScaler()
    df["scaled_amount"] = scaler.fit_transform(df["Amount"].values.reshape(-1, 1))
    df["scaled_time"] = scaler.fit_transform(df["Time"].values.reshape(-1, 1))
    
    df.drop(["Time", "Amount"], axis=1, inplace=True)
    
    X = df.drop("Class", axis=1)
    y = df["Class"]
    
    print("✂️ Splitting dataset (Stratified)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    
    print("⚖️ Applying SMOTE on Training Set...")
    smote = SMOTE(sampling_strategy=0.1, random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    
    print("🚀 Training XGBoost Classifier...")
    model = XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=2,
        random_state=42,
        eval_metric="logloss"
    )
    model.fit(X_train_res, y_train_res)
    
    print("📊 Evaluating Model Performance...")
    y_pred = model.predict(X_test)
    y_probs = model.predict_proba(X_test)[:, 1]
    
    print("\n" + "="*50)
    print("CLASSIFICATION REPORT:")
    print("="*50)
    print(classification_report(y_test, y_pred, target_names=["Legitimate", "Fraud"]))
    print(f"Area Under PR Curve (AUPRC): {average_precision_score(y_test, y_probs):.4f}")
    print(f"ROC AUC Score:               {roc_auc_score(y_test, y_probs):.4f}")
    
    print("💾 Saving model artifacts...")
    joblib.dump(model, "fraud_model.pkl")
    joblib.dump(scaler, "scaler.pkl")
    print("✅ Done! 'fraud_model.pkl' and 'scaler.pkl' generated successfully.")
    
if __name__ == "__main__":
    train_and_save_model()