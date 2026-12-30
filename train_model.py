"""Step 2: train Decision Tree (baseline) and Random Forest, save metrics + best model."""
import json, joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

FEATURES = ["hour", "weekday", "month", "speed_limit", "road_type", "junction_detail", "first_road_class",
            "light_conditions", "weather_conditions", "road_surface_conditions", "urban_or_rural_area"]
LABELS = ["Low", "Medium", "High"]

df = pd.read_csv("data/clean.csv")
if len(df) > 300000:
    df = df.sample(300000, random_state=42)
X, y = df[FEATURES], df["risk"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

models = {
    "Decision Tree (baseline)": DecisionTreeClassifier(max_depth=10, class_weight="balanced", random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=150, max_depth=18, min_samples_leaf=5,
                                            class_weight="balanced", n_jobs=-1, random_state=42),
}
results, best_name, best_f1 = {}, None, -1
for name, m in models.items():
    m.fit(X_tr, y_tr)
    pred = m.predict(X_te)
    f1 = f1_score(y_te, pred, average="macro")
    results[name] = {
        "accuracy": accuracy_score(y_te, pred), "macro_f1": f1,
        "report": classification_report(y_te, pred, labels=LABELS, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y_te, pred, labels=LABELS).tolist(),
    }
    print(f"{name}: accuracy={results[name]['accuracy']:.3f}  macro-F1={f1:.3f}")
    if f1 > best_f1:
        best_name, best_f1 = name, f1

best = models[best_name]
imp = dict(zip(FEATURES, best.feature_importances_.round(4).tolist()))
json.dump({"best": best_name, "results": results, "importance": imp, "labels": LABELS},
          open("models/metrics.json", "w"), indent=2)
joblib.dump({"model": best, "features": FEATURES}, "models/model.joblib")
print("Best model:", best_name)
