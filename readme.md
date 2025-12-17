# **Feature Efficiency Analysis for the Santander Customer Transaction Dataset Using LightGBM**

This repository presents a structured feature efficiency study on the Santander Customer Transaction Prediction dataset.

Starting from strong baseline models, I investigate how predictive performance scales as the number of input features is reduced, using permutation importance–based feature ranking and stratified cross-validation.

# ⭐ Results Summary

| Experiment Type                                   | ROC-AUC    |
|---------------------------------------------------|------------|
| Baseline Logistic Regression Model                | **0.8593** |
| LightGBM Model with 200 Features                  | **0.8902** |
| LightGBM Model with 100 Features                  | **0.8786** |

*Observation:* LightGBM achieves a substantial gain over logistic regression, and performance degrades gracefully as features are removed, indicating high feature redundancy.

# **Dataset Citation**

> [Santander Customer Transaction Prediction Competition - Kaggle](https://www.kaggle.com/competitions/santander-customer-transaction-prediction)

# **Dataset Overview**

The Santander Customer Transaction dataset consists of **200 anonymized numerical features** and a binary target indicating whether a customer made a specific transaction.

* **Samples:** 200,000
* **Features:** 200 continuous variables (`var_0` … `var_199`)
* **Target:** Binary classification
* **Class imbalance:** Heavy Imbalance (~90% vs ~10%), handled via `scale_pos_weight` in LightGBM
* **Feature semantics:** Fully anonymized, requiring model-driven importance analysis

Due to the lack of domain semantics, this dataset is well-suited for studying **feature relevance, redundancy, and model robustness** rather than manual feature engineering.

# **Core Contribution**

The main contribution of this project is a systematic feature budget analysis. By ranking features using permutation importance, I observed that the model retained ~99% of full-model ROC-AUC while using only 50% of the original feature set.

# **How to Use This Repository**

### **1. Download the Santander Customer Transaction Prediction Dataset**

Download the original dataset from the Kaggle Competition:

🔗 **[https://www.kaggle.com/competitions/santander-customer-transaction-prediction/data](https://www.kaggle.com/competitions/santander-customer-transaction-prediction/data)**

### **2. Install dependencies**

```bash
pip install -r requirements.txt
```

### **3. Run the notebooks in order**

```
01_Baseline_LR.ipynb
02_Baseline_LightGBM.ipynb
03_Feature_Ranking.ipynb
04_Feature_Efficiency.ipynb
```

* **01_Baseline_LR.ipynb** — Baseline LR model with K-Fold Cross Validation
* **02_Baseline_LightGBM.ipynb** — Improved LightGBM model with K-Fold Cross Validation
* **03_Feature_Ranking.ipynb** — Ranks all 200 features based on permutation importance
* **04_Feature_Efficiency.ipynb** — Few-Feature Experiment where I test out how the model performs with 10, 20, 50, 100, 200 features.