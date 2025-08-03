# 🧪 Assignment 5 – Classification vs Clustering Comparative Analysis

This project extends the prostate cancer risk modeling pipeline to include **unsupervised learning** using clustering techniques and compares the results to **classification models**.

---

## 🧠 Summary

- Regression models were found unsuitable for ordinal targets.
- Classification (Logistic, Decision Tree, XGBoost) performed strongly, with **XGBoost reaching 83.5% accuracy**.
- KMeans clustering with PCA projection and Elbow Method identified weak natural clusters (Silhouette Score: 0.0988).

---

## ✅ Assignment Criteria Checklist

| Section                  | Points | Completed | Notes |
|--------------------------|--------|-----------|-------|
| Dataset Preparation      | 1      | ✅ Yes     | Used Kaggle synthetic prostate dataset |
| Classification Impl.     | 3      | ✅ Yes     | Logistic, Tree, and XGBoost with metrics |
| Clustering Impl.         | 3      | ✅ Yes     | KMeans, Elbow Method, PCA, silhouette |
| Comparative Analysis     | 2      | ✅ Yes     | Included metric tables + when-to-use |
| Use Case Summary         | 1      | ✅ Yes     | Added guidelines for classification vs clustering |

---

## 📁 Project Structure

```
prostate_cancer_risk_cluster/
├── data/                           # Auto-downloaded prostate_cancer.csv
├── scripts/                        # Preprocessing, training, clustering
│   ├── preprocess.py
│   ├── train_regression.py
│   ├── train_classification.py
│   └── run_clustering.py
├── outputs/                        # Results and plots
│   ├── evaluation_metrics.csv
│   ├── evaluation_metrics_classification.csv
│   ├── cluster_assignments.csv
│   └── plots/
│       ├── elbow_method.png
│       └── kmeans_clusters.png
├── report/
│   └── summary_assignment_5.md
└── main.py                         # Runs end-to-end pipeline
```

---

## 🧪 Models and Clustering

### 🎯 Classification
- Logistic Regression
- Decision Tree Classifier
- XGBoost Classifier

> **Best Accuracy**: 83.5% (XGBoost), **F1 Score**: 81.5%

### 🌀 Clustering
- KMeans with Elbow Method
- Silhouette Score: **0.0988**
- PCA Projection: PC1 = 13.8%, PC2 = 10.1%

---

## 📊 Comparison Table

| Method            | Technique            | Score Type        | Result         |
|------------------|----------------------|-------------------|----------------|
| Classification   | XGBoost Classifier   | Accuracy / F1     | 83.5% / 81.5%  |
| Clustering       | KMeans (k=9)         | Silhouette Score  | 0.0988         |
| PCA Explained Var| PC1 / PC2            |                   | 13.8% / 10.1%  |

---

## 🤔 When to Use Each

| Scenario                       | Classification                     | Clustering                          |
|--------------------------------|------------------------------------|-------------------------------------|
| Labeled risk levels available  | ✅ Best suited                      | ❌ Not necessary                     |
| Exploring unknown patterns     | ❌ Redundant                        | ✅ Useful for subgroup discovery     |
| Building predictive models     | ✅ Logistic/XGBoost recommended     | ❌ Weak silhouette, avoid predictive use |

---

## 📈 Visuals

- Elbow plot: `outputs/plots/elbow_method.png`
- PCA projection: `outputs/plots/kmeans_clusters.png`

---

## ✅ How to Run

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Run pipeline:
   ```bash
   python main.py
   ```

3. Outputs saved in the `outputs/` folder.

---

## 🔐 Kaggle Credentials

Store your `kaggle.json` file in:

```
prostate_cancer_risk_cluster/.kaggle/kaggle.json
```
