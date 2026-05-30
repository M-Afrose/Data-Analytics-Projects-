
#========================= # 1. IMPORT LIBRARIES # ========================= 
import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt 
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import ( 
    accuracy_score, 
    confusion_matrix,
      classification_report,
        roc_curve, auc ) 
import joblib

# ========================= # 2. LOAD CSV DATASET # ========================= 
df = pd.read_csv("loan_data.csv")
print(df.head())

print(df.info())
print(df.isnull().sum())

df.fillna(df.mean(numeric_only=True), inplace=True) # Fill categorical missing values df.fillna(df.mode().iloc[0], inplace=True)
encoder = LabelEncoder()
categorical_cols = df.select_dtypes(include='object').columns 
for col in categorical_cols: df[col] = encoder.fit_transform(df[col])

# =========================  DROP IRRELEVANT COLUMNS  ========================= 
df.drop(columns=['Loan_ID'], inplace=True)

# =========================  SPLIT FEATURES & TARGET # =========================
X = df.drop('Loan_Status', axis=1) 
y = df['Loan_Status']

#=========================  TRAIN TEST SPLIT # ========================= 
X_train, X_test, y_train, y_test = train_test_split( 
    X, y, 
    test_size=0.2, 
    random_state=42 )

# ========================= TRAIN LOGISTIC REGRESSION MODEL # ========================= 
model = LogisticRegression() 
model.fit(X_train, y_train)

# ========================= #  PREDICT TEST VALUES # =========================
y_pred = model.predict(X_test)
#  # ========================= #  PREDICT PROBABILITIES # ========================= 
y_prob = model.predict_proba(X_test)[:,1]
print(y_prob[:10])

# ========================= #  ACCURACY SCORE # ========================= 
accuracy = accuracy_score(y_test, y_pred) 
print("Accuracy:", accuracy) 
#========================= # CONFUSION MATRIX # ========================= 
cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:") 
print(cm)

# ========================= CLASSIFICATION REPORT # ========================= 
report = classification_report(y_test, y_pred) 
print(report)

# ========================= #  ADJUST DECISION THRESHOLD # =========================
threshold = 0.6 
y_pred_new = (y_prob >= threshold).astype(int) 
print("New Predictions:")
print(y_pred_new[:10])

# =========================  ROC CURVE # =========================
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
plt.figure(figsize=(8,6)) 
plt.plot(fpr, tpr, label='ROC Curve') 
plt.plot([0,1], [0,1], linestyle='--') 
plt.xlabel("False Positive Rate") 
plt.ylabel("True Positive Rate") 
plt.title("ROC Curve")
plt.legend() 
plt.show()

# ========================= #  AUC SCORE # ========================= 
auc_score = auc(fpr, tpr) 
print("AUC Score:", auc_score)


print(""" Classification Insights: 
      1. Logistic Regression predicts loan approval.
       2. High accuracy indicates better performance. 
      3. ROC curve shows model discrimination ability.
       4. AUC close to 1 means excellent model. 
      5. Threshold adjustment changes sensitivity. """)

# Classify emails as spam or non-spam
# =========================  IMPORT LIBRARIES # ========================= 
import pandas as pd 
import numpy as np 
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split 
from sklearn.feature_extraction.text import CountVectorizer 
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
     accuracy_score, 
     confusion_matrix, 
     classification_report, 
     roc_curve, 
     auc )

#=========================  LOAD CSV DATASET # ========================= 
df = pd.read_csv("spam_email.csv") 
# =========================  PREVIEW DATASET # ========================= 
print(df.head())

# ========================= # CHECK DATA TYPES & MISSING VALUES # ========================= 
print(df.info()) 
print(df.isnull().sum())

# ========================= #  FILL MISSING VALUES # ========================= 
df.fillna('', inplace=True) 
# ========================= # ENCODE TARGET VARIABLE # ========================= 
df['label'] = df['label'].map({ 'ham':0, 'spam':1 })

# ========================= #  DROP IRRELEVANT COLUMNS # ========================= 
# Example: 
#df.drop(columns=['id'], inplace=True)

# ========================= # 8. SPLIT FEATURES & TARGET # =========================
X = df['message'] 
y = df['label']

#========================= # 9. TRAIN TEST SPLIT # =========================
X_train, X_test, y_train, y_test = train_test_split( 
    X, y,
      test_size=0.2,
        random_state=42 )

# ========================= # 10. TEXT VECTORIZATION # ========================= 
vectorizer = CountVectorizer() 
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# ========================= # 11. TRAIN LOGISTIC REGRESSION MODEL # ========================= 
model = LogisticRegression() 
model.fit(X_train_vec, y_train)

# ========================= # 12. PREDICT TEST VALUES # ========================= 
y_pred = model.predict(X_test_vec) 
# ========================= # 13. PREDICT PROBABILITIES # ========================= 
y_prob = model.predict_proba(X_test_vec)[:,1]

# ========================= # 14. ACCURACY SCORE # =========================
accuracy = accuracy_score(y_test, y_pred) 
print("Accuracy:", accuracy) 
# ========================= # 15. CONFUSION MATRIX # ========================= 
cm = confusion_matrix(y_test, y_pred) 
print(cm)

# ========================= # 16. CLASSIFICATION REPORT # ========================= 
report = classification_report(y_test, y_pred) 
print(report) # =========================
 # 17. ADJUST DECISION THRESHOLD # ========================= 
threshold = 0.7
y_pred_new = (y_prob >= threshold).astype(int) 
print(y_pred_new[:10])

# ========================= # 18. ROC CURVE # ========================= 
fpr, tpr, thresholds = roc_curve(y_test, y_prob) 
plt.figure(figsize=(8,6)) 
plt.plot(fpr, tpr, label='ROC Curve')
plt.plot([0,1], [0,1], linestyle='--') 
plt.xlabel("False Positive Rate") 
plt.ylabel("True Positive Rate") 
plt.title("Spam Classification ROC Curve") 
plt.legend() 
plt.show()

# =========================  AUC SCORE # ========================= 
auc_score = auc(fpr, tpr) 
print("AUC Score:", auc_score)


# ======================== DOCUMENT INSIGHTS # ========================= 
print(""" Spam Classification Insights:
       1. Model predicts spam vs non-spam emails.
       2. Higher accuracy means better classification. 
      3. ROC curve evaluates spam detection quality. 
      4. AUC close to 1 indicates strong classifier. 
      5. Threshold tuning controls spam sensitivity. """)