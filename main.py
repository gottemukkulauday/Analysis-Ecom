import pandas as pd
import matplotlib.pyplot as plt
import pickle
import os

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.cluster import KMeans

# =====================================
# STEP 1 : LOAD DATASET
# =====================================

print("=" * 60)
print("E-COMMERCE PURCHASE PREDICTION SYSTEM")
print("=" * 60)

df = pd.read_csv("archive/online_shoppers_intention.csv")

print("\nDataset Loaded Successfully!")
print("\nDataset Shape:")
print(df.shape)

print("\nFirst 5 Rows:")
print(df.head())

print("\nDataset Information:")
print(df.info())

# =====================================
# STEP 2 : CHECK MISSING VALUES
# =====================================

print("\nMissing Values:")
print(df.isnull().sum())

# =====================================
# STEP 3 : ENCODE CATEGORICAL FEATURES
# =====================================

month_encoder = LabelEncoder()
visitor_encoder = LabelEncoder()
weekend_encoder = LabelEncoder()
revenue_encoder = LabelEncoder()

df["Month"] = month_encoder.fit_transform(df["Month"])
df["VisitorType"] = visitor_encoder.fit_transform(df["VisitorType"])
df["Weekend"] = weekend_encoder.fit_transform(df["Weekend"])
df["Revenue"] = revenue_encoder.fit_transform(df["Revenue"])

print("\nCategorical Features Encoded Successfully!")

# =====================================
# STEP 4 : PREPARE FEATURES & TARGET
# =====================================

X = df.drop("Revenue", axis=1)
y = df["Revenue"]

print("\nFeature Matrix Shape:", X.shape)
print("Target Shape:", y.shape)

# =====================================
# STEP 5 : TRAIN TEST SPLIT
# =====================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

# =====================================
# STEP 6 : TRAIN RANDOM FOREST MODEL
# =====================================

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

print("\nRandom Forest Model Trained Successfully!")

# =====================================
# STEP 7 : PREDICTIONS
# =====================================

y_pred = model.predict(X_test)

# =====================================
# STEP 8 : MODEL EVALUATION
# =====================================

accuracy = accuracy_score(y_test, y_pred)

print("\n" + "=" * 60)
print("MODEL PERFORMANCE")
print("=" * 60)

print(f"\nAccuracy : {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# =====================================
# STEP 9 : FEATURE IMPORTANCE
# =====================================

importance = model.feature_importances_

feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": importance
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nFeature Importance:")
print(feature_importance)

# Save Feature Importance

feature_importance.to_csv(
    "feature_importance.csv",
    index=False
)

print("\nfeature_importance.csv saved successfully!")

# =====================================
# STEP 10 : PLOT FEATURE IMPORTANCE
# =====================================

plt.figure(figsize=(10, 6))

plt.barh(
    feature_importance["Feature"],
    feature_importance["Importance"]
)

plt.xlabel("Importance")
plt.ylabel("Features")
plt.title("Feature Importance Analysis")

plt.tight_layout()

plt.show()

# =====================================
# STEP 11 : SAVE ML MODEL
# =====================================

os.makedirs("models", exist_ok=True)

with open(
    "models/purchase_model.pkl",
    "wb"
) as file:

    pickle.dump(model, file)

print("\nModel Saved Successfully!")
print("Location : models/purchase_model.pkl")

# =====================================
# STEP 12 : CUSTOMER SEGMENTATION
# =====================================

print("\nStarting Customer Segmentation...")

segmentation_features = df[[
    "ProductRelated",
    "ProductRelated_Duration",
    "PageValues"
]]

kmeans = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)

df["CustomerSegment"] = kmeans.fit_predict(
    segmentation_features
)

# =====================================
# STEP 13 : SEGMENT LABELS
# =====================================

segment_map = {
    0: "Premium Buyers",
    1: "Frequent Visitors",
    2: "Potential Customers",
    3: "Low Engagement Users"
}

df["SegmentName"] = df[
    "CustomerSegment"
].map(segment_map)

# =====================================
# STEP 14 : SAVE SEGMENT DATA
# =====================================

df.to_csv(
    "customer_segments.csv",
    index=False
)

print("\ncustomer_segments.csv saved successfully!")

print("\nCustomer Segments Summary:")

print(
    df["SegmentName"]
    .value_counts()
)

print("\nCustomer Segmentation Completed!")
