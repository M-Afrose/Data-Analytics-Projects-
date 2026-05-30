
# =========================================================
# Customer Churn Prediction - Mini Project
# Logistic Regression vs Random Forest using ROC-AUC
# =========================================================

# =========================================================
# 1. Import Libraries
# =========================================================

import pandas as pd
import numpy as np

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns

# Train Test Split
from sklearn.model_selection import train_test_split

# Encoding
from sklearn.preprocessing import LabelEncoder #categorical encoding #text to numbers #preprocessing #feature transformation

# Models
from sklearn.linear_model import LogisticRegression #classification model #probability prediction #Churn (Yes = 1) #Not Churn (No = 0) #0.90 (90%) #0.20 (20%)
from sklearn.ensemble import RandomForestClassifier  #decision trees #high accuracy model

# Evaluation Metrics
from sklearn.metrics import (
    confusion_matrix, #TP, TN #FP, FN
    classification_report,
    accuracy_score,
    precision_score, #Of all predicted positives, how many are actually correct                    - decerease the Focuses on false positives
    recall_score,    #Find all actual positives -                                                    avoding Focuses on false negatives
    f1_score,        #Balance between Precision + Recall
    roc_curve,       #Detecting positives correctly (TPR) #Avoiding false alarms (FPR) #ROC = curve (TPR vs FPR at all thresholds)
    auc              #area under that curve #Overall quality of classification model
)

# =========================================================
# 2. Load Dataset
# =========================================================

df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
print(df)

print("Dataset Shape:")
print(df.shape)

print("\nFirst 5 Rows:")
print(df.head())

# =========================
# 2. Encode categorical data
# =========================
le = LabelEncoder()

df["Gender"] = le.fit_transform(df["Gender"])
df["Contract"] = le.fit_transform(df["Contract"])
df["InternetService"] = le.fit_transform(df["InternetService"])

print("Gender")
print(df["Gender"])

print("Contract")
print(df["Contract"])

print("InternetService")
print(df["InternetService"])

# =========================
# 3. Split features & target
# =========================
X = df.drop(["Churn", "CustomerID"], axis=1, errors='ignore')
y = df["Churn"]
X = df.drop(["Churn", "CustomerID", "Churn_Reason"], axis=1, errors='ignore')

# =========================
# 4. Train-test split
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# =========================
# 5. Logistic Regression
# =========================
lr = LogisticRegression()
lr.fit(X_train, y_train)

lr_pred = lr.predict(X_test)
lr_prob = lr.predict_proba(X_test)[:,1]

# =========================
# 6. Metrics - Logistic Regression
# =========================
print("\nLOGISTIC REGRESSION")
print("Accuracy:", accuracy_score(y_test, lr_pred))
print("Precision:", precision_score(y_test, lr_pred))
print("Recall:", recall_score(y_test, lr_pred))
print("F1 Score:", f1_score(y_test, lr_pred))

# =========================
#7. Random Forest
# =========================
rf = RandomForestClassifier()
rf.fit(X_train, y_train)

rf_pred = rf.predict(X_test)
rf_prob = rf.predict_proba(X_test)[:,1]

# =========================
# 8. Metrics - Random Forest
# =========================
print("\nRANDOM FOREST")
print("Accuracy:", accuracy_score(y_test, rf_pred))
print("Precision:", precision_score(y_test, rf_pred))
print("Recall:", recall_score(y_test, rf_pred))
print("F1 Score:", f1_score(y_test, rf_pred))

# =========================
# 9. ROC Curve + AUC
# =========================
lr_fpr, lr_tpr, _ = roc_curve(y_test, lr_prob)
rf_fpr, rf_tpr, _ = roc_curve(y_test, rf_prob)

lr_auc = auc(lr_fpr, lr_tpr)
rf_auc = auc(rf_fpr, rf_tpr)

print("\nAUC Scores")
print("Logistic Regression AUC:", lr_auc)
print("Random Forest AUC:", rf_auc)

# =========================
# 10. Plot ROC Curve
# =========================
plt.figure(figsize=(6,5))

plt.plot(lr_fpr, lr_tpr, label=f"Logistic Regression (AUC = {lr_auc:.2f})")
plt.plot(rf_fpr, rf_tpr, label=f"Random Forest (AUC = {rf_auc:.2f})")

plt.plot([0,1], [0,1], linestyle="--")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")

plt.legend()
plt.show()

# =========================
# 11. Confusion Matrix Heatmap (Logistic Regression)
# =========================
cm = confusion_matrix(y_test, lr_pred)

sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix")
plt.show()

# =========================
# 12. Misclassified count
# =========================
print("\nMisclassified samples:", np.sum(y_test != lr_pred))


#1,5 ===================================================== # SPAM EMAIL / CHURN PREDICTION PERFORMANCE ANALYSIS # =====================================================
# ========================= # 1. IMPORT LIBRARIES # ========================= 
import pandas as pd 
import numpy as np 
import matplotlib.pyplot as plt 
import seaborn as sns 
from sklearn.model_selection import train_test_split 
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression 
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import ( 
    confusion_matrix, 
    classification_report, 
    accuracy_score, 
    precision_score,
      recall_score, 
      f1_score, 
      roc_curve, 
      auc )

# ========================= # 2. LOAD DATASET # ========================= 
df = pd.read_csv("spam_email.csv") 
# # ========================= # 3. PREVIEW DATASET # ========================= 
print(df.head())

# ========================= # 4. HANDLE MISSING VALUES # ========================= 
print(df.isnull().sum()) 
df.fillna('', inplace=True)

# ========================= # 5. ENCODE TARGET COLUMN # ========================= 
df['label'] = df['label'].map({ 'ham':0, 'spam':1 })

# ========================= # 6. FEATURES & TARGET # ========================= 
X = df['message'] 
print(X)
y = df['label']
print(y)

# ========================= # 7. TRAIN TEST SPLIT # ========================= 
X_train, X_test, y_train, y_test = train_test_split(
     X, 
     y,
       test_size=0.2,
         random_state=42 )
#========================= # 8. TEXT VECTORIZATION # ========================= 
vectorizer = CountVectorizer() 
X_train_vec = vectorizer.fit_transform(X_train) 
X_test_vec = vectorizer.transform(X_test)

# ========================= # 9. TRAIN LOGISTIC REGRESSION # ========================= 
lr_model = LogisticRegression() 
lr_model.fit(X_train_vec, y_train) 
# ======================= # 10. MAKE PREDICTIONS # ========================= 
lr_pred = lr_model.predict(X_test_vec)

# ========================= # 11. CONFUSION MATRIX # ========================= 
lr_cm = confusion_matrix(y_test, lr_pred) 
print("Logistic Regression Confusion Matrix") 
print(lr_cm)

# ========================= # 12. CLASSIFICATION REPORT # ========================= 
print("\nClassification Report") 
print(classification_report(y_test, lr_pred))

# ========================= # 13. ACCURACY SCORE # ========================= 
lr_accuracy = accuracy_score(y_test, lr_pred) 
print("Accuracy:", lr_accuracy)

# ========================= # 14. PRECISION, RECALL, F1 # ========================= 
lr_precision = precision_score(y_test, lr_pred) 
lr_recall = recall_score(y_test, lr_pred) 
lr_f1 = f1_score(y_test, lr_pred) 
print("Precision:", lr_precision) 
print("Recall:", lr_recall) 
print("F1 Score:", lr_f1)

# ========================= # 15. PREDICT PROBABILITIES # ========================= 
lr_prob = lr_model.predict_proba(X_test_vec)[:,1] 
# ========================= # 16. COMPUTE ROC CURVE # ========================= 
lr_fpr, lr_tpr, thresholds = roc_curve( y_test, lr_prob )

# ========================= # 17. CALCULATE AUC # ========================= 
lr_auc = auc(lr_fpr, lr_tpr) 
print("Logistic Regression AUC:", lr_auc)

# ========================= # 18. TRAIN RANDOM FOREST # ========================= 
rf_model = RandomForestClassifier(
     n_estimators=100, 
     random_state=42 ) 
rf_model.fit(X_train_vec, y_train)

# ========================= # 19. RANDOM FOREST PREDICTIONS # ========================= 
rf_pred = rf_model.predict(X_test_vec) 
rf_prob = rf_model.predict_proba(X_test_vec)[:,1]

# ========================= # 20. RANDOM FOREST ROC & AUC # ========================= 
rf_fpr, rf_tpr, thresholds = roc_curve( y_test, rf_prob ) 
rf_auc = auc(rf_fpr, rf_tpr) 
print("Random Forest AUC:", rf_auc)

# ===================================================== # 21. COMPARE AUC VALUES # ===================================================== 
print("\nModel Comparison")
print("Logistic Regression AUC:", lr_auc) 
print("Random Forest AUC:", rf_auc) 
if rf_auc > lr_auc: 
   print("Random Forest performs better") 
else: print("Logistic Regression performs better")

# ===================================================== # 22. PLOT ROC CURVES # ===================================================== 
plt.figure(figsize=(8,6)) 
# Logistic Regression ROC 
plt.plot( 
   lr_fpr, 
   lr_tpr, 
   label=f'Logistic Regression AUC = {lr_auc:.2f}' )

# Random Forest ROC
plt.plot(
 rf_fpr, rf_tpr,
   label=f'Random Forest AUC = {rf_auc:.2f}' ) 
      #Reference Diagonal Lin
plt.plot( [0,1], [0,1], linestyle='--' )

plt.xlabel("False Positive Rate") 
plt.ylabel("True Positive Rate") 
plt.title("ROC Curve Comparison") 
plt.legend() 
plt.show()

# ===================================================== # 23. MISCLASSIFIED SAMPLES COUNT # ===================================================== 
misclassified = np.sum(y_test != lr_pred) 
print("Misclassified Samples:", misclassified)

# ===================================================== # 24. CONFUSION MATRIX HEATMAP # ===================================================== 
plt.figure(figsize=(6,5))
sns.heatmap( lr_cm, annot=True, fmt='d' )

plt.xlabel("Predicted") 
plt.ylabel("Actual") 
plt.title("Confusion Matrix Heatmap") 
plt.show()

# ===================================================== # 25. INTERPRET AUC VALUE # =====================================================
print("\nAUC Interpretation") 
if lr_auc >= 0.9: 
    print("Excellent Model") 
elif lr_auc >= 0.8: print("Good Model") 
elif lr_auc >= 0.7: print("Fair Model")
else: print("Poor Model")

# ===================================================== # 26. DOCUMENT FINDINGS # ===================================================== 
print(""" Evaluation Findings:
       1. Logistic Regression and Random Forest models were trained successfully.
       2. ROC Curve evaluates classifier performance. 
      3. AUC measures model discrimination ability. 
      4. Higher AUC indicates better prediction.
      5. Confusion matrix shows classification errors.
       6. Precision focuses on False Positives. 
      7. Recall focuses on False Negatives. 
      8. F1-score balances Precision and Recall.
       9. Misclassified count shows prediction mistakes. 
      10. Random Forest usually handles complex patterns better than Logistic Regression. """)











