import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
import joblib

df = pd.read_csv("UNSW_NB15_balanced_30k.csv")
print(df["attack_cat"].value_counts())
print(df[["proto", "service", "state"]].nunique())

X = df.drop(columns=["id","label","attack_cat"])
y_binary = df['label']
y_multi = df['attack_cat']

categorical_features = ["proto", "service", "state"]

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ],
    remainder="passthrough"
)

binaryPipeline = Pipeline(
    steps=[
        ("preprocess", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=60,
            max_depth=10,
            random_state=42,
        ))
    ]
)

multiclassPipeline = Pipeline(
    steps=[
        ("preprocess", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=70,
            max_depth=12,
            min_samples_split=5,
            random_state=30,
            class_weight="balanced"
        ))
    ]
)

X_train, X_val, y_binary_train, y_binary_val, y_multi_train, y_multi_val = train_test_split(
    X,
    y_binary,
    y_multi,
    test_size=0.2,
    random_state=42,
    stratify=y_multi
)

binaryPipeline.fit(X_train, y_binary_train)
multiclassPipeline.fit(X_train, y_multi_train)

binary_pred = binaryPipeline.predict(X_val)
multi_pred = multiclassPipeline.predict(X_val)

print("\nBinary Model Metrics")
print("Accuracy:", accuracy_score(y_binary_val, binary_pred))
print("Precision:", precision_score(y_binary_val, binary_pred))
print("Recall:", recall_score(y_binary_val, binary_pred))
print("F1:", f1_score(y_binary_val, binary_pred))

print("\nMulticlass Model Metrics")
print("Accuracy:", accuracy_score(y_multi_val, multi_pred))
print("Macro Precision:", precision_score(y_multi_val, multi_pred, average="macro", zero_division=0))
print("Macro Recall:", recall_score(y_multi_val, multi_pred, average="macro", zero_division=0))
print("Macro F1:", f1_score(y_multi_val, multi_pred, average="macro", zero_division=0))

print("\nMulticlass Classification Report")
print(classification_report(y_multi_val, multi_pred, zero_division=0))

joblib.dump({
    "binaryModel": binaryPipeline,
    "multiclassModel": multiclassPipeline,
}, "randomForestModel.joblib")

models = joblib.load("randomForestModel.joblib")
raw = df.drop(columns=["id", "label", "attack_cat"]).head(5)

print(models.keys())
print(models["binaryModel"].predict(raw))
print(models["multiclassModel"].predict(raw))