import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
import matplotlib.pyplot as plt
from sklearn.model_selection import cross_val_predict

train = pd.read_csv("train.csv")
print(train.shape)
print(train.columns.tolist())

features = [c for c in train.columns if c.endswith(("_1", "_2"))]
train = train.dropna(subset=["O2_1"])
print("Baris dipakai:", len(train))
X, y = train[features], train["target"]

print("Baseline MAE:", mean_absolute_error(y, X["O2_1"]))

cv = KFold(n_splits=5, shuffle=True, random_state=42)
for model in [LinearRegression(), RandomForestRegressor(random_state=42)]:
    pipe = make_pipeline(SimpleImputer(strategy="median"), model)
    scores = -cross_val_score(pipe, X, y, cv=cv, scoring="neg_mean_absolute_error")
    print(type(model).__name__, "MAE:", scores.mean())

feature_sets = {
    "O2 saja": ["O2_1", "O2_2"],
    "semua indikator": features,
}
models = {
    "Ridge": Ridge(alpha=10),
    "RandomForest": RandomForestRegressor(min_samples_leaf=5, random_state=42),
}

for set_name, cols in feature_sets.items():
    for model_name, model in models.items():
        pipe = make_pipeline(SimpleImputer(strategy="median"), model)
        scores = -cross_val_score(pipe, train[cols], y, cv=cv,
                                  scoring="neg_mean_absolute_error")
        print(f"{set_name} | {model_name}: {scores.mean():.3f} ± {scores.std():.3f}")

final = make_pipeline(
    SimpleImputer(strategy="median"),
    RandomForestRegressor(min_samples_leaf=5, random_state=42),
)
cols = ["O2_1", "O2_2"]
pred = cross_val_predict(final, train[cols], y, cv=cv)

plt.figure(figsize=(6, 6))
plt.scatter(y, pred, alpha=0.7)
limits = [min(y.min(), pred.min()), max(y.max(), pred.max())]
plt.plot(limits, limits, "r--", label="tebakan sempurna")
plt.xlabel("O2 asli (mg/L)")
plt.ylabel("O2 prediksi (mg/L)")
plt.title("Random Forest: asli vs prediksi")
plt.legend()
plt.savefig("actual_vs_predicted.png", dpi=150, bbox_inches="tight")
plt.show()