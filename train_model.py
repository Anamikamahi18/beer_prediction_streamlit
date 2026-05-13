import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Load dataset
df = pd.read_csv("beer-servings.csv")

# Remove unnecessary column
df.drop(columns=["Unnamed: 0"], inplace=True)

# Remove duplicates
df.drop_duplicates(inplace=True)

# Handle missing values
numeric_cols = [
    "beer_servings",
    "spirit_servings",
    "wine_servings",
    "total_litres_of_pure_alcohol",
]

for col in numeric_cols:
    df[col] = df[col].fillna(df[col].median())

# Features and target
X = df[["beer_servings", "spirit_servings", "wine_servings"]]

y = df["total_litres_of_pure_alcohol"]

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()

model.fit(X_train, y_train)

# Save model
joblib.dump(model, "model.pkl")

print("Model trained successfully!")
print("model.pkl saved successfully!")
