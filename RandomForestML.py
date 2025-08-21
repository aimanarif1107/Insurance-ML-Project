import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import LabelEncoder
from imblearn.over_sampling import SMOTE
from collections import Counter
import matplotlib.pyplot as plt
import seaborn as sns

# Read the four CSV files into dataframes
policy_df = pd.read_csv('sample_data/DM_Policy.csv')
claim_df = pd.read_csv('sample_data/DM_Claim.csv')
customer_df = pd.read_csv('sample_data/DM_Customer.csv')
risk_df = pd.read_csv('sample_data/DM_Risk.csv')

# Merge the four dataframes into a single master_df
master_df = pd.merge(customer_df, policy_df, on='Customer_ID', how='left', suffixes=('', '_policy'))
master_df = pd.merge(master_df, claim_df, on='Customer_ID', how='left', suffixes=('', '_claim'))
master_df = pd.merge(master_df, risk_df, on='Customer_ID', how='left', suffixes=('', '_risk'))

# Create the new risk profile column based on the Total_Risk_Score
def assign_total_risk_profile(score):
    if score <= 51:
        return "Low Risk"
    elif score <= 71:
        return "Moderate Risk"
    else:
        return "High Risk"

master_df['Total_Risk_Profile'] = master_df['Total_Risk_Score'].apply(assign_total_risk_profile)

# Prepare the data for the machine learning model
features_combined = [
    "Age", "Vehicle_Age", "Premium_Amount", "Gender",
    "Policy_Term", "Policy_Type", "Coverage_Type", "Renewal_History",
    "Vehicle_Ownership_Count", "Number_of_Policies",
    "Occupation", "Marital_Status", "Income_Bracket", "Location"
]

# Create a new X dataframe with the new features
X_combined = master_df[features_combined].copy()

# Replace NaN values in numerical columns with a sensible value (e.g., 0 or mean)
for col in ["Premium_Amount", "Policy_Term", "Renewal_History", "Vehicle_Ownership_Count", "Number_of_Policies"]:
    if col in X_combined.columns:
        X_combined[col] = X_combined[col].fillna(X_combined[col].median())

# Replace NaN values in categorical columns with a placeholder
for col in ["Gender", "Policy_Type", "Coverage_Type", "Occupation", "Marital_Status", "Income_Bracket", "Location"]:
    if col in X_combined.columns:
        X_combined[col] = X_combined[col].fillna('Unknown')


# Apply One-Hot Encoding
X_combined = pd.get_dummies(X_combined, columns=["Gender", "Policy_Type", "Coverage_Type", "Occupation", "Marital_Status", "Income_Bracket", "Location"], dummy_na=False)

# Target variable
y = master_df['Total_Risk_Profile']

# Handle potential NaN values in the target variable
y = y.dropna()
X_combined = X_combined.loc[y.index] # Ensure X aligns with non-NaN y

# Encode target labels
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Split data into training and testing sets
X_train_comb, X_test_comb, y_train_comb, y_test_comb = train_test_split(X_combined, y_encoded, test_size=0.3, random_state=42, stratify=y_encoded)


# Apply SMOTE to the training data
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train_comb, y_train_comb)

# Check the class distribution after SMOTE
print('Original training dataset shape %s' % Counter(y_train_comb))
print('Resampled training dataset shape %s' % Counter(y_train_smote))


# Train the best model (the one with the tuned hyperparameters) on the resampled training data
best_model_smote = RandomForestClassifier(n_estimators=300, max_depth=30, min_samples_leaf=1, min_samples_split=5, random_state=42, class_weight='balanced')
best_model_smote.fit(X_train_smote, y_train_smote)

# Make predictions with the best model
y_pred_best_smote = best_model_smote.predict(X_test_comb)

# Evaluate the best model
print("\n--- ML Model Evaluation (SMOTE) ---")
print("Accuracy:", accuracy_score(y_test_comb, y_pred_best_smote))
print("\nConfusion Matrix:\n", confusion_matrix(y_test_comb, y_pred_best_smote))
print("\nClassification Report:\n", classification_report(y_test_comb, y_pred_best_smote, target_names=le.classes_))


# Feature importance (for Random Forest)
print("\n--- Feature Importance (SMOTE) ---")
importances_best_smote = best_model_smote.feature_importances_
feature_names_best_smote = X_combined.columns
forest_importances_best_smote = pd.Series(importances_best_smote, index=feature_names_best_smote).sort_values(ascending=False)

fig, ax = plt.subplots(figsize=(10, 8))
forest_importances_best_smote.plot.bar(ax=ax)
ax.set_title("Feature Importances (SMOTE)")
ax.set_ylabel("Mean decrease in impurity")
plt.tight_layout()
plt.show()

# Visualize Confusion Matrix
cm_best_smote = confusion_matrix(y_test_comb, y_pred_best_smote)
plt.figure(figsize=(8, 6))
sns.heatmap(cm_best_smote, annot=True, fmt='d', cmap='Blues', xticklabels=le.classes_, yticklabels=le.classes_)
plt.title('Confusion Matrix (SMOTE)')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.show()