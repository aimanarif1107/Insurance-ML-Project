import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import xgboost as xgb
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

# 1. Read the CSV files
df = pd.read_csv('sample_data/DM_Risk.csv')
df_claim = pd.read_csv('sample_data/DM_Claim.csv')
df_customer = pd.read_csv('sample_data/DM_Customer.csv')
df_policy = pd.read_csv('sample_data/DM_Policy.csv')

# 2. Merge the dataframes
master_df = pd.merge(df, df_customer, on='Customer_ID', how='left', suffixes=('', '_customer'))
master_df = pd.merge(master_df, df_policy, on='Customer_ID', how='left', suffixes=('', '_policy'))
master_df = pd.merge(master_df, df_claim, on='Policy_ID', how='left', suffixes=('', '_claim'))

# 3. Feature Engineering
master_df['Policy_End_Date'] = pd.to_datetime(master_df['Policy_End_Date'], errors='coerce')
master_df['Register_Date'] = pd.to_datetime(master_df['Register_Date'], errors='coerce')
master_df['Customer_Tenure'] = (master_df['Policy_End_Date'] - master_df['Register_Date']).dt.days

age_bins = [18, 30, 40, 50, 60, 70]
age_labels = ['18-30', '31-40', '41-50', '51-60', '61-70']
master_df['Age_Group'] = pd.cut(master_df['Age'], bins=age_bins, labels=age_labels, right=False)

income_mapping = {'<3000': 1, '3000-5000': 2, '5000-8000': 3, '>8000': 4}
master_df['Income_Level'] = master_df['Income_Bracket'].map(income_mapping)
master_df['Income_Level'] = master_df['Income_Level'].fillna(0)

# 4. Prepare Data for Modeling
y = master_df['Churn_Flag']
X = master_df.drop(columns=['Churn_Flag', 'Risk_ID', 'Underwriting_ID', 'Customer_ID', 'Policy_ID', 'Load_Date', 'Load_Date_customer', 'Load_Date_policy', 'Load_Date_claim', 'Register_Date', 'Policy_End_Date', 'Age', 'Income_Bracket', 'Total_Risk_Score'])
X['Age_Group'] = X['Age_Group'].astype(str)
X = X.fillna(0)
X_encoded = pd.get_dummies(X, drop_first=True)

# 5. Split the data
X_train, X_test, y_train, y_test = train_test_split(X_encoded, y, test_size=0.2, random_state=42, stratify=y)

# Clean column names for XGBoost
X_train.columns = ["".join (c if c.isalnum() else "_" for c in str(x)) for x in X_train.columns]
X_test.columns = ["".join (c if c.isalnum() else "_" for c in str(x)) for x in X_test.columns]

# 6. Train the XGBoost model
scale_pos_weight = y_train.value_counts()[0] / y_train.value_counts()[1]
model_xgb = xgb.XGBClassifier(random_state=42, scale_pos_weight=scale_pos_weight, eval_metric='logloss')
model_xgb.fit(X_train, y_train)

# 7. Evaluate the model
y_pred_xgb = model_xgb.predict(X_test)
print("Accuracy with XGBoost:", accuracy_score(y_test, y_pred_xgb))
print("\nClassification Report with XGBoost:\n", classification_report(y_test, y_pred_xgb))

cm_xgb = confusion_matrix(y_test, y_pred_xgb)
plt.figure(figsize=(8, 6))
sns.heatmap(cm_xgb, annot=True, fmt='d', cmap='Blues', xticklabels=['Not Churn', 'Churn'], yticklabels=['Not Churn', 'Churn'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix (XGBoost)')
plt.show()

# 8. Plot Feature Importances
importances = model_xgb.feature_importances_
feature_names = X_train.columns
feature_importance_df = pd.DataFrame({'feature': feature_names, 'importance': importances})
feature_importance_df = feature_importance_df.sort_values(by='importance', ascending=False)

plt.figure(figsize=(12, 8))
sns.barplot(x='importance', y='feature', data=feature_importance_df.head(20))
plt.title('Top 20 Most Important Features (XGBoost)')
plt.show()