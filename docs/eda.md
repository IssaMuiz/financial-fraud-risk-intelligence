# Exploratory Data Analysis (EDA) Report

## Financial Fraud Detection and Risk Intelligence System

**Dataset:** PaySim Financial Transactions Dataset  
**Project:** Financial Fraud Detection and Risk Intelligence System  
**Analysis Stage:** Exploratory Data Analysis  
**Status:** EDA investigations completed to the current stage; modeling implications documented  
**Dataset File:** `paysim1.csv`

## Reproducing the analysis

Use Python 3.12 or later and install the project and notebook dependencies from
the repository root:

```bash
uv sync --locked --group dev
```

Obtain the PaySim CSV from the dataset source linked in the main README and
place it at
`data/raw/PS_20174392719_1491204439457_log.csv`. Raw data is excluded from
version control. From the repository root, start Jupyter with:

```bash
uv run jupyter lab
```

Open `notebooks/02_exploratory_data_analysis.ipynb` and run all cells. The
notebook locates the repository by walking up from the current working
directory to `pyproject.toml`, so it can be started from the repository root
or its `notebooks` directory. The full dataset is several hundred megabytes;
loading and analysis require sufficient memory.

---

# 1. Introduction

## 1.1 Purpose of the Analysis

The purpose of this Exploratory Data Analysis (EDA) is to understand the structure, quality, characteristics, and underlying patterns of the PaySim financial transaction dataset before proceeding to data preparation and model development.

The analysis focuses on identifying patterns that may influence fraud detection, discovering potential predictive signals, understanding relationships between variables, identifying data quality concerns, and detecting possible sources of data leakage.

Rather than performing visualizations for their own sake, this investigation prioritizes findings that can inform practical machine learning decisions.

The findings will guide:

- Data preprocessing and transformation.
- Feature selection and feature engineering.
- Handling of imbalanced classes.
- Model training strategy.
- Prevention of data leakage.
- Model evaluation and validation.
- Future development of the fraud risk intelligence system.

## 1.2 Analysis Objectives

The main objectives are:

1. Understand the dataset's structure and composition.
2. Examine data quality and identify potential anomalies.
3. Understand the distribution of fraudulent and legitimate transactions.
4. Investigate transaction categories and their relationship with fraud.
5. Examine account identifiers and their potential relevance to behavioral features.
6. Investigate numerical feature distributions, skewness, and extreme values.
7. Understand zero-value patterns in financial variables.
8. Examine relationships and correlations between numerical features.
9. Investigate fraud patterns over simulated time.
10. Identify potential data leakage and determine which features may be available at prediction time.
11. Translate EDA findings into decisions for subsequent model development.

---

# 2. Dataset Overview

## 2.1 Dataset Description

The analysis uses the PaySim financial transaction dataset, a synthetic dataset designed to simulate mobile money transactions and fraudulent activities.

The dataset represents individual financial transactions and contains information about transaction types, amounts, originating and destination accounts, account balances before and after transactions, and fraud labels.

The unit of observation is **one transaction record**.

Each row represents one transaction, not necessarily one unique customer or account. An account may participate in multiple transactions.

## 2.2 Dataset Dimensions

The full dataset contains:

| Property                  |     Value |
| ------------------------- | --------: |
| Total transactions        | 6,362,620 |
| Total columns             |        11 |
| Missing values            |         0 |
| Exact duplicate rows      |         0 |
| Distinct simulation steps |       743 |

The dataset contains approximately 6.36 million transaction records and 11 variables.

## 2.3 Dataset Variables

| Variable         | Description                                                                             | Data type          |
| ---------------- | --------------------------------------------------------------------------------------- | ------------------ |
| `step`           | Simulation time-step representing an hour                                               | Integer            |
| `type`           | Transaction category                                                                    | String/Categorical |
| `amount`         | Transaction amount                                                                      | Float              |
| `nameOrig`       | Originating account identifier                                                          | String             |
| `oldbalanceOrg`  | Originating account balance before the transaction                                      | Float              |
| `newbalanceOrig` | Originating account balance after the transaction                                       | Float              |
| `nameDest`       | Destination account identifier                                                          | String             |
| `oldbalanceDest` | Destination account balance before the transaction                                      | Float              |
| `newbalanceDest` | Destination account balance after the transaction                                       | Float              |
| `isFraud`        | Indicates whether the transaction is fraudulent                                         | Integer/Binary     |
| `isFlaggedFraud` | Indicates whether the transaction was flagged by the existing fraud detection mechanism | Integer/Binary     |

**Important:** The meaning and availability of each variable at the intended prediction time must be considered before using it for model training. In particular, post-transaction balances may introduce data leakage depending on when the system is expected to make its prediction.

---

# 3. Data Quality and Structural Assessment

## 3.1 Missing Values

The initial dataset inspection revealed that all 11 columns contain 6,362,620 non-null records.

No missing values were detected.

| Assessment                  | Result    |
| --------------------------- | --------- |
| Total records               | 6,362,620 |
| Columns with missing values | 0         |
| Total missing values        | 0         |

### Interpretation

The dataset does not have an explicit missing-value problem based on the initial inspection.

However, the absence of missing values does not necessarily imply that all records are valid or that all values are meaningful.

For example, zero balances may represent legitimate financial states rather than missing information.

### Modeling Implication

No general missing-value imputation strategy is currently required based on the observed missingness.

Further preprocessing should focus on the meaning and validity of individual variables rather than automatically applying imputation.

## 3.2 Data Types

The dataset contains:

- Numerical variables representing transaction amounts, account balances, and simulation steps.
- Categorical variables representing transaction types.
- Identifier variables representing originating and destination accounts.
- Binary target and flag variables.

The account identifiers were preserved as strings to prevent them from being interpreted as numerical quantities.

### Modeling Implication

Categorical and numerical variables will require different preprocessing strategies.

Account identifiers should not be treated as ordinary continuous numerical features. Their potential usefulness should instead be investigated through carefully constructed behavioral features.

## 3.3 Duplicate Records

An exact duplicate check was performed across all columns.

**Result: 0 exact duplicate records.**

### Interpretation

No records were found to be completely identical across all 11 variables.

This does not rule out repeated accounts, repeated transactions involving the same accounts, or other forms of behavioral duplication.

### Modeling Implication

There is no evidence from this check that exact duplicate rows need to be removed.

Account-level repetition must be considered separately when designing validation and splitting strategies.

---

# 4. Categorical Feature Analysis

## 4.1 Transaction Type Distribution

The dataset contains five transaction categories.

| Transaction type | Transaction count | Percentage |
| ---------------- | ----------------: | ---------: |
| CASH_OUT         |         2,237,500 |   35.1663% |
| PAYMENT          |         2,151,495 |   33.8146% |
| CASH_IN          |         1,399,284 |   21.9923% |
| TRANSFER         |           532,909 |    8.3756% |
| DEBIT            |            41,432 |    0.6512% |
| **Total**        |     **6,362,620** |   **100%** |

### Findings

- CASH_OUT represents the largest transaction category.
- PAYMENT is the second-largest category.
- CASH_IN accounts for approximately 22% of all transactions.
- TRANSFER accounts for approximately 8.38%.
- DEBIT is the least frequent category.

### Interpretation

The dataset is not evenly distributed across transaction categories.

CASH_OUT and PAYMENT together account for approximately 69% of all transaction records.

Transaction type may therefore provide useful contextual information for identifying suspicious activity.

### Modeling Implication

The `type` variable should be retained for further investigation and considered as a candidate predictive feature.

Categorical encoding will be required before using it in most machine learning algorithms.

## 4.2 Target Variable Distribution

The target variable is `isFraud`.

- `0`: Legitimate transaction.
- `1`: Fraudulent transaction.

The observed distribution is:

| Target         |         Count | Percentage |
| -------------- | ------------: | ---------: |
| Legitimate (0) |     6,354,407 |   99.8709% |
| Fraudulent (1) |         8,213 |    0.1291% |
| **Total**      | **6,362,620** |   **100%** |

### Findings

Fraudulent transactions account for only approximately 0.1291% of the entire dataset.

This indicates an extremely imbalanced classification problem.

For every fraudulent transaction, there are approximately 774 legitimate transactions.

### Interpretation

A model trained on this dataset could achieve very high accuracy simply by predicting every transaction as legitimate.

Such a model would fail to identify fraudulent transactions despite appearing successful when evaluated using accuracy alone.

### Modeling Implications

The class imbalance must influence the training and evaluation strategy.

Accuracy should not be used as the primary performance metric.

Metrics to consider include:

- Precision.
- Recall.
- F1-score.
- Precision-Recall AUC (PR-AUC).
- Precision at K.
- Recall at K.
- False-positive rate.
- Cost-based evaluation.

Resampling, class weighting, and threshold adjustment may be investigated during model development.

However, these techniques should be applied only within the training process to avoid contaminating validation and test data.

---

# 5. Existing Fraud Flag Analysis

The dataset contains an additional variable named `isFlaggedFraud`.

This variable represents an existing fraud flag and should be distinguished from the actual target variable, `isFraud`.

## 5.1 Distribution

Only 16 transactions were flagged.

| Flag value |     Count | Percentage |
| ---------- | --------: | ---------: |
| 0          | 6,362,604 |   99.9997% |
| 1          |        16 |    0.0003% |

## 5.2 Relationship with Actual Fraud

The comparison between `isFlaggedFraud` and `isFraud` produced:

| Actual fraud status | Not flagged | Flagged |
| ------------------- | ----------: | ------: |
| Legitimate          |   6,354,407 |       0 |
| Fraudulent          |       8,197 |      16 |

All 16 flagged transactions were fraudulent.

However, only 16 of the 8,213 fraudulent transactions were flagged.

This corresponds to:

- Precision: 100%.
- Recall: approximately 0.1948%.

### Interpretation

The existing flag identified a very small proportion of fraudulent transactions.

Its observed precision is high, but its recall is extremely low.

This demonstrates why a fraud detection mechanism cannot be judged using a single performance metric.

### Modeling Implications

The `isFlaggedFraud` variable requires further investigation before being considered for model training.

We must establish:

1. How the flag was generated.
2. Whether it is available at the intended prediction time.
3. Whether it was generated using information that would cause target leakage.
4. Whether it represents an existing detection system that should be benchmarked separately.

For now, it should be preserved for analysis and comparison rather than automatically included as a predictive feature.

---

# 6. Fraud Analysis by Transaction Type

The relationship between transaction categories and fraudulent activity was investigated.

| Transaction type | Total transactions | Fraudulent transactions | Fraud rate |
| ---------------- | -----------------: | ----------------------: | ---------: |
| TRANSFER         |            532,909 |                   4,097 |    0.7688% |
| CASH_OUT         |          2,237,500 |                   4,116 |    0.1840% |
| CASH_IN          |          1,399,284 |                       0 |         0% |
| DEBIT            |             41,432 |                       0 |         0% |
| PAYMENT          |          2,151,495 |                       0 |         0% |

## 6.1 Findings

Two transaction categories contain all the observed fraudulent transactions:

- TRANSFER.
- CASH_OUT.

TRANSFER has the highest observed fraud rate at approximately 0.7688%.

CASH_OUT has a slightly higher absolute number of fraudulent transactions, with 4,116 compared with 4,097 for TRANSFER.

This highlights the distinction between fraud count and fraud rate.

## 6.2 Interpretation

TRANSFER transactions have a higher observed concentration of fraud relative to their total transaction volume.

Although CASH_OUT has a lower fraud rate, its much larger transaction volume produces a slightly higher total fraud count.

No fraudulent transactions were observed in CASH_IN, DEBIT, or PAYMENT.

These findings describe the patterns in this particular synthetic dataset. They should not be interpreted as proof that those transaction categories are inherently safe in real financial systems.

## 6.3 Modeling Implications

The `type` variable appears relevant to fraud classification and should be retained as a candidate feature.

The concentration of fraud in TRANSFER and CASH_OUT also suggests that transaction-specific and account-behavior features may be worth investigating.

However, the model should not simply learn to classify transaction categories as fraudulent or legitimate. It must be evaluated on its ability to distinguish suspicious transactions within relevant categories.

---

# 7. Account Identifier Analysis

The dataset contains two account identifiers:

- `nameOrig`: Originating account.
- `nameDest`: Destination account.

These variables were examined to understand account repetition and the potential for behavioral feature engineering.

## 7.1 Originating Account (`nameOrig`)

| Metric                                          |    Result |
| ----------------------------------------------- | --------: |
| Total transaction records                       | 6,362,620 |
| Unique originating accounts                     | 6,353,307 |
| Repeated occurrences beyond first appearances   |     9,313 |
| Accounts appearing more than once               |     9,298 |
| Maximum transactions by one originating account |         3 |

### Findings

Almost all originating account identifiers appear only once.

Only 9,298 originating accounts appear more than once.

Most repeated originating accounts appear exactly twice, while a small number appear three times.

### Interpretation

The dataset contains relatively little repeated originating-account activity compared with its total number of transactions.

This limits the amount of historical behavioral information that can be constructed from repeated origin accounts.

Nevertheless, repeated activity may still provide useful signals in selected cases.

## 7.2 Destination Account (`nameDest`)

| Metric                                        |    Result |
| --------------------------------------------- | --------: |
| Total transaction records                     | 6,362,620 |
| Unique destination identifiers                | 2,722,362 |
| Repeated occurrences beyond first appearances | 3,640,258 |
| Percentage of unique identifiers              |  42.7868% |

### Findings

Destination identifiers repeat much more frequently than originating identifiers.

This suggests that multiple transactions are directed towards the same destination identifiers.

The dataset's destination identifiers may represent different types of receiving entities, but their exact operational meaning should not be assumed without further evidence.

### Modeling Implications

Account identifiers should not automatically be passed directly into the model as ordinary categorical or numerical features.

Doing so could encourage memorization of particular identifiers rather than learning generalizable fraud patterns.

Instead, future feature engineering may investigate:

- Number of previous transactions associated with an account.
- Number of distinct counterparties.
- Historical transaction frequency.
- Number of distinct originating accounts sending money to a destination.
- Recent transaction activity within a defined time window.

Any behavioral feature must be calculated using only information available before the transaction being evaluated.

Account repetition also reinforces the need to investigate data splitting and possible account-level leakage during model validation.

---

# 8. Numerical Feature Analysis

Descriptive statistics were examined for the numerical variables.

## 8.1 Summary Statistics

| Variable       |      Mean |    Median | Standard deviation | Minimum |     Maximum |
| -------------- | --------: | --------: | -----------------: | ------: | ----------: |
| step           |  243.3972 |       239 |           142.3320 |       1 |         743 |
| amount         | 179,861.9 | 74,871.94 |          603,858.2 |       0 |  92,445,520 |
| oldbalanceOrg  | 833,883.1 |    14,208 |          2,888,243 |       0 |  59,585,040 |
| newbalanceOrig | 855,113.7 |         0 |          2,924,049 |       0 |  49,585,040 |
| oldbalanceDest | 1,100,702 |         0 |          3,399,180 |       0 | 356,015,900 |
| newbalanceDest | 1,224,996 |         0 |          3,674,129 |       0 | 356,179,300 |

The target and flag variables are excluded from this table because their binary distributions were examined separately.

## 8.2 Findings

Several numerical variables have substantial differences between their means and medians.

The standard deviations are also large relative to their means.

The transaction amount has a maximum value of approximately 92.45 million, considerably higher than its median of approximately 74,872.

The balance variables also contain very large maximum values compared with their respective medians.

### Interpretation

These differences suggest that the numerical variables have highly dispersed distributions and substantial right-skewness.

The mean alone is therefore not sufficient to describe a typical transaction or account balance.

The median and quartiles provide important additional context.

### Modeling Implications

The distributions should be considered when selecting preprocessing methods and model algorithms.

Potential approaches to investigate include:

- Robust scaling.
- Logarithmic transformations where appropriate.
- Tree-based models that do not require conventional feature scaling.
- Careful treatment of extreme values.

No transformation or scaling method should be applied automatically. Its usefulness should be evaluated during model development.

---

# 9. Skewness Analysis

Skewness was calculated using the original, untransformed numerical values.

## 9.1 Results

| Variable       | Raw skewness |
| -------------- | -----------: |
| amount         |    30.993949 |
| oldbalanceDest |    19.921758 |
| newbalanceDest |    19.352302 |
| oldbalanceOrg  |     5.249136 |
| newbalanceOrig |     5.176884 |

## 9.2 Findings

All five financial variables exhibit strong positive skewness.

The transaction amount has the highest skewness, followed by the destination balance variables.

The originating balance variables also exhibit substantial positive skewness.

### Interpretation

Positive skewness indicates that the distributions have longer right tails.

A relatively small number of observations have values substantially larger than the majority of observations.

The transaction amount is particularly affected by extreme high-value transactions.

Skewness is sensitive to extreme observations, so it should be interpreted alongside histograms, quartiles, and other distribution statistics.

### Modeling Implications

The raw distributions should be preserved as the baseline reference.

During preprocessing and model experimentation, we can investigate whether transformations improve model performance or numerical behavior.

Any transformation should be fitted using training data only and then applied consistently to validation and test data.

The observed skewness alone is not sufficient justification for removing extreme values.

---

# 10. Zero-Value Analysis

Zero values were examined in the main financial variables.

## 10.1 Overall Zero Distribution

| Variable       | Zero count | Percentage |
| -------------- | ---------: | ---------: |
| amount         |         16 |    0.0003% |
| oldbalanceOrg  |  2,102,449 |   33.0438% |
| newbalanceOrig |  3,609,566 |   56.7308% |
| oldbalanceDest |  2,704,388 |   42.5043% |
| newbalanceDest |  2,439,433 |   38.3401% |

### Findings

The transaction amount contains almost no zero values.

However, zero balances are common across the account balance variables.

More than half of all records have a zero `newbalanceOrig`.

The destination balance variables also contain substantial proportions of zero values.

### Interpretation

Zero values are a significant characteristic of the dataset.

They should not automatically be treated as missing values or invalid observations.

A zero account balance may represent a genuine financial state.

## 10.2 Zero Values by Fraud Status

The percentage of records with zero values was also compared between legitimate and fraudulent transactions.

| Variable       | Legitimate transactions | Fraudulent transactions |
| -------------- | ----------------------: | ----------------------: |
| amount         |                 0.0000% |                 0.1948% |
| oldbalanceOrg  |                33.0858% |                 0.4992% |
| newbalanceOrig |                56.6774% |                98.0519% |
| oldbalanceDest |                42.4750% |                65.1528% |
| newbalanceDest |                38.3252% |                49.8113% |

### Findings

Some notable differences appear between the two classes.

Almost all fraudulent transactions have a zero `newbalanceOrig`.

The percentage of fraudulent transactions with zero `oldbalanceOrg` is considerably lower than that of legitimate transactions.

Fraudulent transactions also have a higher proportion of zero `oldbalanceDest` and `newbalanceDest` values.

### Interpretation

Zero-balance patterns may contain useful information for distinguishing fraudulent from legitimate transactions.

However, these patterns may be influenced by transaction type and the way the synthetic dataset was generated.

They should not be interpreted independently of other transaction characteristics.

### Modeling Implications

Zero values should be preserved during initial preprocessing.

Potential features may include indicators showing whether particular account balances are zero.

The usefulness of these indicators should be evaluated during feature engineering and model experimentation.

No zero-value imputation or deletion should be performed without a clear justification.

---

# 11. Boxplot and Outlier Analysis

Boxplots were examined for the major financial variables.

The analysis covered:

- amount
- oldbalanceOrg
- newbalanceOrig
- oldbalanceDest
- newbalanceDest

## 11.1 Findings

The boxplots show substantial concentration near the lower end of the distributions, with many observations appearing beyond the upper whiskers.

For several balance variables, the first quartile and median are both zero.

The quartiles are:

| Variable       |        Q1 |    Median |          Q3 |
| -------------- | --------: | --------: | ----------: |
| amount         | 13,389.57 | 74,871.94 |  208,721.50 |
| oldbalanceOrg  |         0 |    14,208 |  107,315.20 |
| newbalanceOrig |         0 |         0 |  144,258.40 |
| oldbalanceDest |         0 |         0 | 132,705.665 |
| newbalanceDest |         0 |         0 |  214,661.44 |

### Interpretation

The compressed boxes in several balance variables are explained by their zero-heavy distributions.

The large number of points above the whiskers indicates that many observations are statistically classified as potential outliers under the boxplot's IQR rule.

However, statistical outliers are not necessarily erroneous values.

In financial transaction data, large transactions and balances may be legitimate.

### Modeling Implications

Extreme values should not automatically be removed.

Further investigation should determine whether extreme observations are valid and whether they contain useful fraud signals.

Any clipping or winsorization strategy should be justified and evaluated against an unmodified baseline.

---

# 12. Correlation Analysis

Pearson correlation was calculated between the numerical variables.

The purpose was to identify potential linear relationships and investigate redundancy between features.

## 12.1 Important Correlations

| Variable pair                   | Pearson correlation |
| ------------------------------- | ------------------: |
| oldbalanceOrg – newbalanceOrig  |               0.999 |
| oldbalanceDest – newbalanceDest |               0.977 |
| amount – newbalanceDest         |               0.459 |
| amount – oldbalanceDest         |               0.294 |

Most other numerical relationships with `isFraud` were weak in terms of linear correlation.

For example:

| Variable       | Correlation with isFraud |
| -------------- | -----------------------: |
| step           |                    0.032 |
| amount         |                    0.077 |
| oldbalanceOrg  |                    0.010 |
| newbalanceOrig |                   -0.008 |
| oldbalanceDest |                   -0.006 |
| newbalanceDest |                    0.001 |

## 12.2 Findings

There is an extremely strong positive correlation between:

- `oldbalanceOrg` and `newbalanceOrig`.
- `oldbalanceDest` and `newbalanceDest`.

The transaction amount also has moderate positive correlations with the destination balance variables.

The numerical variables have relatively weak Pearson correlations with the fraud target.

### Interpretation

The strong balance correlations indicate that some features contain overlapping linear information.

However, correlation does not establish that two variables are interchangeable or that one should automatically be removed.

Similarly, weak Pearson correlation with the fraud target does not prove that a feature is useless.

Fraud patterns may involve nonlinear relationships, thresholds, interactions, and combinations of variables.

The `isFlaggedFraud` example also demonstrates why correlation alone is insufficient for evaluating detection usefulness: its relationship with the target is weak, yet its observed precision is 100% at a very low recall.

### Modeling Implications

The correlation matrix should guide further investigation rather than determine feature selection.

Potentially redundant features can be evaluated during model experimentation.

Tree-based models and other nonlinear approaches may capture relationships that Pearson correlation does not reveal.

---

# 13. Temporal Analysis

The `step` variable represents the simulation's hourly time-step.

It ranges from 1 to 743.

It should not be interpreted as a real calendar timestamp.

The temporal analysis investigated transaction activity and fraud distribution across simulation steps.

## 13.1 Fraud Across Simulation Time

The fraud count per simulation step was examined.

### Finding

Fraudulent activity was observed across the simulation period rather than being restricted to a small number of isolated time steps.

This suggests that the model cannot rely on a simple assumption that fraud only occurs during a particular period.

## 13.2 Fraud Rate Over Time

Fraud rate per simulation step was also examined.

### Finding

The observed fraud rate appeared more intense from approximately simulation step 400 onward.

This indicates a possible change in the distribution of fraudulent activity over the simulation period.

However, a visual increase should not automatically be interpreted as a statistically significant change.

Transaction volume also matters because fraud rates based on very small numbers of transactions can fluctuate substantially.

### Modeling Implications

The temporal pattern is important when designing model validation.

A random train/test split may distribute transactions from different simulation periods across both sets, potentially making future-period generalization harder to assess.

A chronological validation strategy should therefore be considered.

A later experiment should compare:

- A stratified random split as a baseline.
- A chronological train/validation/test split.

The chronological approach should preserve the order of simulation time and avoid using future transactions to predict earlier ones.

The exact period boundaries should be determined and documented during the validation design stage.

**Note:** The observed increase after step 400 is currently a qualitative observation from the visualization. Exact early-versus-late fraud rates and transaction counts should be added once the period comparison has been quantified.

---

# 14. Data Leakage and Feature Availability Considerations

One of the most important outcomes of the EDA is the need to define when the fraud detection system is expected to make its prediction.

A model can achieve misleadingly good performance if it uses information that would not have been available when the prediction was supposed to occur.

For this project, feature availability must be considered before training.

## 14.1 Post-Transaction Balance Variables

The following variables describe account balances after a transaction:

- `newbalanceOrig`
- `newbalanceDest`

If the intended system must assess a transaction before it is completed, these values may not be available at prediction time.

Using them could introduce data leakage.

Their inclusion must therefore depend on the intended prediction point and the operational availability of those balances.

## 14.2 Existing Fraud Flag

`isFlaggedFraud` is an existing flag and may represent the output of another detection mechanism.

Its generation process and availability must be investigated before it is used as a model feature.

## 14.3 Account Identifiers

`nameOrig` and `nameDest` identify accounts.

Using raw identifiers may encourage memorization and may produce misleading validation results.

Any account-based behavioral feature must be constructed using historical information available before the transaction being scored.

## 14.4 Target Variable

`isFraud` is the target variable.

It must never be included as a model input.

### Leakage Review Principle

Every candidate feature must satisfy the following question:

**Would this information genuinely be available to the fraud detection system at the exact moment it is expected to make its prediction?**

If the answer is no, the feature must not be used for that prediction scenario.

---

# 15. Consolidated EDA Findings and Modeling Implications

The following table summarizes the most important findings and how they influence subsequent development.

| EDA finding                                 | Interpretation                                 | Modeling implication                                         |
| ------------------------------------------- | ---------------------------------------------- | ------------------------------------------------------------ |
| 6.36 million transactions                   | Large transaction-level dataset                | Use memory-conscious processing                              |
| No missing values                           | No initial missing-value problem               | No general imputation currently required                     |
| No exact duplicate rows                     | No exact duplicate records detected            | No duplicate removal required from this check                |
| 0.1291% fraud prevalence                    | Extremely imbalanced target                    | Prioritize precision, recall, PR-AUC and operational metrics |
| Fraud concentrated in TRANSFER and CASH_OUT | Transaction category contains useful context   | Retain `type` as a candidate feature                         |
| Existing fraud flag has very low recall     | Existing mechanism misses most fraud cases     | Investigate and benchmark separately                         |
| Origin identifiers rarely repeat            | Limited repeated origin activity               | Assess the usefulness of origin behavioral features          |
| Destination identifiers repeat frequently   | Potential shared receiving-account behavior    | Investigate destination activity features                    |
| Strong positive skewness                    | Financial variables have long right tails      | Evaluate transformations and robust methods                  |
| High zero-value proportions                 | Zero is an important data characteristic       | Preserve zeros and investigate zero indicators               |
| Extreme observations                        | Potentially meaningful high-value transactions | Avoid automatic outlier removal                              |
| Strong balance correlations                 | Potentially overlapping information            | Evaluate redundancy during modeling                          |
| Fraud rate appears higher after step 400    | Possible temporal distribution change          | Investigate chronological validation                         |
| Post-transaction balances exist             | Potential prediction-time leakage              | Establish feature availability before training               |

---

# 16. Decisions for the Next Development Stage

Based on the findings, the following decisions will guide the transition from EDA to data preparation and modeling.

## 16.1 Data Preparation

- Preserve the original dataset as the reference source.
- Do not remove zero balances automatically.
- Do not remove statistical outliers without evidence.
- Apply categorical encoding where required.
- Evaluate scaling and transformation methods based on model requirements.
- Keep preprocessing operations reproducible and fit them using training data only.

## 16.2 Feature Engineering

Investigate candidate features involving:

- Transaction amount.
- Transaction type.
- Account balance relationships.
- Zero-balance indicators.
- Historical account transaction frequency.
- Destination-account activity.
- Transaction behavior over time.

All engineered features must respect the prediction-time constraint.

## 16.3 Model Training

The initial modeling stage should establish a simple, reproducible baseline before more complex algorithms are introduced.

Candidate approaches can include:

- Logistic Regression.
- Decision Tree.
- Random Forest.
- Gradient-boosted tree models.

The baseline should be evaluated using metrics suitable for highly imbalanced classification.

## 16.4 Validation Strategy

The temporal patterns observed in the dataset justify investigating chronological validation.

The final evaluation design should also account for account repetition and possible behavioral leakage.

A random split may be useful as a comparison, but it should not automatically be treated as evidence of real-world future performance.

## 16.5 Evaluation

Model performance should be evaluated beyond overall accuracy.

The evaluation should consider:

- How many fraudulent transactions are detected.
- How many legitimate transactions are incorrectly flagged.
- The proportion of flagged transactions that are actually fraudulent.
- The ability to rank high-risk transactions.
- The number of transactions an investigation team can realistically review.
- Model calibration and threshold selection.
- Performance across transaction categories and time periods.

---

# 17. Limitations of the Analysis

The following limitations should be considered when interpreting the findings.

1. **Synthetic dataset:** PaySim is a simulated financial transaction dataset. Its patterns may not represent actual banking or mobile money fraud behavior.

2. **Limited real-world context:** The dataset does not provide sufficient operational context to establish how a real financial institution would generate, verify, or investigate every transaction.

3. **Temporal representation:** The `step` variable represents simulation time rather than a real calendar timestamp.

4. **Correlation limitations:** Pearson correlation captures linear relationships and may fail to reveal nonlinear predictive patterns.

5. **Observed fraud distribution:** The absence of fraud in certain transaction categories is specific to the observed dataset and should not be generalized to real financial systems.

6. **Feature availability:** The precise prediction-time availability of some variables requires further investigation.

7. **Temporal change:** The apparent increase in fraud rate after step 400 requires quantitative confirmation before drawing stronger conclusions.

8. **Model generalization:** Findings from EDA alone do not establish that any particular variable or model will perform well on unseen transactions.

---

# 18. Conclusion

The EDA established an understanding of the PaySim dataset's structure, distribution, numerical characteristics, account activity, and observed fraud patterns.

The most important findings are:

- The dataset contains 6,362,620 transactions and no detected missing values or exact duplicate rows.
- Fraudulent transactions represent only 0.1291% of the dataset, making this an extremely imbalanced classification problem.
- All observed fraudulent transactions belong to the TRANSFER and CASH_OUT categories.
- The existing fraud flag identifies only a very small proportion of actual fraudulent transactions.
- Destination account identifiers repeat much more frequently than originating account identifiers.
- Financial variables exhibit substantial positive skewness and many zero values.
- Several financial variables have strong correlations with their corresponding post-transaction balance variables.
- Fraudulent activity occurs throughout the simulation period, with a visually higher fraud rate from approximately step 400 onward.
- Prediction-time feature availability must be established to prevent data leakage.

These findings provide a foundation for the next stage of the project: data preparation, feature engineering, baseline model development, and rigorous evaluation.

The goal of the next stage is not simply to train a model that achieves a high accuracy score. It is to develop a fraud detection system that can identify suspicious transactions reliably, minimize unnecessary false alarms, and provide useful risk intelligence for investigation.

---

**End of EDA Report**
