# credit-card-fraud-detection
💳 Credit Card Fraud Detection using Machine Learning

📌 Overview

This project focuses on detecting fraudulent credit card transactions using Machine Learning techniques.
The dataset is highly imbalanced, and special techniques are applied to handle this issue.

---

🎯 Objective

- Identify fraudulent transactions (Class = 1)
- Build and compare Machine Learning models
- Evaluate performance using ROC-AUC score

---

📊 Dataset

- Source: IBM Skills Network
- Total Features: 31
- Target Variable: Class
  - 0 → Legitimate Transaction
  - 1 → Fraudulent Transaction

---

⚙️ Technologies Used

- Python 🐍
- Pandas
- Matplotlib
- Scikit-learn

---

🧠 Models Implemented

1. Decision Tree Classifier
2. Support Vector Machine (SVM)

---

🔄 Workflow

1. Data Loading
2. Data Visualization (Class imbalance)
3. Data Preprocessing (Scaling & Normalization)
4. Train-Test Split (70:30)
5. Model Training
6. Model Evaluation (ROC-AUC Score)

---

📈 Results

Model| ROC-AUC Score
Decision Tree| ~0.91
SVM| ~0.97

👉 SVM performs better in detecting fraudulent transactions.

---

📌 Key Insights

- Dataset is highly imbalanced
- Class weighting improves performance
- SVM provides better classification than Decision Tree

---

▶️ How to Run

pip install pandas matplotlib scikit-learn

Run the notebook:

jupyter notebook

---

📷 Output

(Add screenshots of graphs and results here)

---

👨‍💻 Author

Manush
📧 your-email@example.com
