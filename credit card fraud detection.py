# ================================
# 1. Import Libraries
# ================================
from __future__ import print_function
import pandas as pd
import matplotlib.pyplot as plt
%matplotlib inline

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import normalize, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import roc_auc_score
from sklearn.svm import LinearSVC

import warnings
warnings.filterwarnings('ignore')


# ================================
# 2. Load Dataset
# ================================
url = "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/IBMDeveloperSkillsNetwork-ML0101EN-SkillsNetwork/labs/Module%203/data/creditcard.csv"
raw_data = pd.read_csv(url)

print("Dataset Shape:", raw_data.shape)
raw_data.head()


# ================================
# 3. Class Distribution (Visualization)
# ================================
labels = raw_data.Class.unique()
sizes = raw_data.Class.value_counts().values

fig, ax = plt.subplots()
ax.pie(sizes, labels=labels, autopct='%1.3f%%')
ax.set_title('Target Variable Value Counts')
plt.show()


# ================================
# 4. Correlation Analysis
# ================================
correlation_values = raw_data.corr()['Class'].drop('Class')
correlation_values.plot(kind='barh', figsize=(10,6))
plt.title("Feature Correlation with Class")
plt.show()


# ================================
# 5. Data Preprocessing
# ================================
# Standardization
raw_data.iloc[:, 1:30] = StandardScaler().fit_transform(raw_data.iloc[:, 1:30])

# Convert to matrix
data_matrix = raw_data.values

# Features and Labels
X = data_matrix[:, 1:30]   # exclude Time column
y = data_matrix[:, 30]     # Class column

# Normalization
X = normalize(X, norm='l1')


# ================================
# 6. Train-Test Split
# ================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)


# ================================
# 7. Decision Tree Model
# ================================
# Handle imbalance
w_train = compute_sample_weight('balanced', y_train)

# Create model
dt = DecisionTreeClassifier(max_depth=4, random_state=35)

# Train model
dt.fit(X_train, y_train, sample_weight=w_train)

# Prediction (probability)
y_pred_dt = dt.predict_proba(X_test)[:, 1]

# Evaluation
roc_auc_dt = roc_auc_score(y_test, y_pred_dt)
print("Decision Tree ROC-AUC score : {:.3f}".format(roc_auc_dt))


# ================================
# 8. Support Vector Machine Model
# ================================
svm = LinearSVC(
    class_weight='balanced',
    random_state=31,
    loss="hinge",
    fit_intercept=False
)

# Train model
svm.fit(X_train, y_train)

# Prediction (decision score)
y_pred_svm = svm.decision_function(X_test)

# Evaluation
roc_auc_svm = roc_auc_score(y_test, y_pred_svm)
print("SVM ROC-AUC score : {:.3f}".format(roc_auc_svm))


# ================================
# 9. Final Comparison
# ================================
print("\nModel Comparison:")
print("Decision Tree ROC-AUC :", round(roc_auc_dt, 3))
print("SVM ROC-AUC           :", round(roc_auc_svm, 3))