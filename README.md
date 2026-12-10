# Financial Fraud Detection and Risk Intelligence System

An end-to-end machine learning engineering project focused on detecting fraudulent financial transactions, estimating transaction risk, identifying anomalous behaviour, and developing reliable data-driven risk intelligence systems.

## Project Overview

Financial fraud detection is a challenging machine learning problem involving highly imbalanced datasets, evolving fraudulent patterns, complex transaction behaviours, and the need to make reliable predictions under operational constraints.

This project aims to design and develop a comprehensive fraud detection and risk intelligence system using modern machine learning, deep learning, statistical analysis, and production-oriented engineering practices.

The project uses the **PaySim synthetic mobile money transaction dataset** as its primary research and development dataset.

The system will progressively explore multiple approaches to fraud detection, from traditional supervised learning to anomaly detection and deep learning, while emphasizing rigorous experimentation, reliable evaluation, explainability, and production readiness.

## Project Objectives

- Investigate and understand financial transaction data and fraudulent behaviour.
- Develop robust data validation and preprocessing pipelines.
- Perform exploratory data analysis and statistical investigation.
- Engineer meaningful transaction and behavioural features.
- Build and evaluate classical machine learning models.
- Investigate anomaly detection techniques for identifying suspicious transactions.
- Explore deep learning approaches where justified.
- Address severe class imbalance and optimize fraud detection thresholds.
- Develop explainable risk scores to support human investigation.
- Build a scalable inference service and monitoring infrastructure.
- Evaluate model reliability, generalization, and operational limitations.

## Technology Stack

The project will progressively adopt the following technologies:

- **Programming:** Python
- **Data Processing:** NumPy, Pandas, SciPy
- **Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn, XGBoost, LightGBM
- **Deep Learning:** PyTorch
- **Explainability:** SHAP
- **Experiment Tracking:** MLflow
- **API Development:** FastAPI
- **Testing and Code Quality:** Pytest, Ruff
- **Environment and Dependency Management:** uv
- **Database and Deployment:** PostgreSQL, Docker
- **Version Control and CI/CD:** Git, GitHub Actions

Dependencies will be introduced progressively as the project develops.

## Engineering Principles

This project follows a research-driven and engineering-oriented development process:

1. Learn
2. Understand
3. Investigate
4. Design
5. Implement
6. Review
7. Test
8. Experiment
9. Evaluate
10. Improve
11. Document
12. Deploy

Key principles include:

- Preventing data leakage during preprocessing, feature engineering, and model evaluation.
- Using appropriate temporal validation where necessary.
- Establishing meaningful baselines before introducing complex models.
- Evaluating models beyond accuracy, particularly precision, recall, PR-AUC, and operational costs.
- Maintaining reproducible experiments and documented decisions.
- Prioritizing reliability, interpretability, and maintainability.
- Avoiding unsupported performance claims.

## Dataset

**Primary dataset:** [PaySim – Synthetic Financial Dataset for Fraud Detection](https://www.kaggle.com/datasets/ealaxi/paysim1)

PaySim is a synthetic mobile money transaction dataset designed to simulate financial transaction behaviour and fraudulent activities.

Since the dataset is synthetic, experimental results will be interpreted within the limitations of the simulation and will not be presented as proof of real-world banking fraud detection performance.

Raw datasets will not be committed to this repository.

## Data ingestion and validation

The `fraud_detection.data` package currently provides a reusable CSV loader
and a PaySim-specific validation report. The loader preserves `nameOrig` and
`nameDest` as strings; validation checks the expected schema and reports data
quality findings without changing or removing rows.

See the [data ingestion and validation guide](docs/data-ingestion-validation.md)
for setup, usage examples, validation rules, and report interpretation.

## Development checks

Install the locked development environment and run the checks with `uv`:

```bash
uv sync --locked --group dev
uv run --locked pytest
uv run --locked ruff check .
```

GitHub Actions runs the same test and lint checks for pushes and pull requests.

## Planned Development Milestones

- [ ] Project foundation and engineering setup
- [ ] Dataset acquisition, ingestion, and validation
- [ ] Exploratory data analysis and statistical
