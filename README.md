# Random Forest vs. XGBoost Classification Comparison

An advanced machine learning and data engineering project developed in Google Colab. This repository features an end-to-end classification pipeline focused on evaluating and comparing two powerful ensemble learning methodologies: Bagging (Random Forest) and Gradient Boosting (XGBoost).

## Project Overview
Building upon foundational classification techniques, this project implements an advanced comparative framework. The core objective is to analyze the underlying patterns within the dataset, manage predictive features, and directly compare how a robust Random Forest model stacks up against a state-of-the-art Gradient Boosting tree (XGBoost) in terms of accuracy, precision, and generalization capability.

## Dataset & Domain Focus
The dataset used in this pipeline is the **Teen Phone Addiction Dataset** (`teen_phone_addiction_dataset.csv`). This dataset captures critical behavioral, psychological, and lifestyle metrics designed to analyze and predict smartphone dependency and addiction levels among teenagers.

The analytical focus involves a classification task to identify levels of user dependency and evaluate the behavioral impact of screen-time habits.

### Key Feature Attributes Include:
* **Usage Metrics:** Daily screen time, social media app usage, and notification frequency.
* **Behavioral & Psychological Indicators:** Sleep disturbance patterns, anxiety levels related to phone absence, and self-reported attention span metrics.
* **Demographics & Environment:** Age, academic performance indicators, and parental control settings.

## Technologies & Libraries Used
* **Environment:** Google Colab
* **Data Core:** Pandas, NumPy
* **Data Visualization:** Matplotlib, Seaborn
* **Machine Learning Frameworks:** Scikit-Learn, XGBoost

## Pipeline Architecture

### 1. Comprehensive Exploratory Data Analysis (EDA)
* Structured ingestion of data, structural integrity inspection, and advanced handling of missing data profiles using Pandas.
* Statistical summary profiling to analyze feature ranges, variances, and targeted classification distributions.

### 2. Diagnostic Data Visualization
* **Ensemble Violin Plots:** Implemented to cross-examine target categorical metrics against numerical data properties and isolate clear feature trends.
* **Feature Correlation Analysis (Heatmaps):** Built a thorough Pearson correlation matrix mapping to evaluate feature interdependence and address multi-collinearity issues.

### 3. Advanced Model Architecture & Comparative Testing
* **Random Forest Classifier:** Deployed a bagging ensemble architecture to average multiple decision trees and mitigate overfitting risk.
* **XGBoost Classifier:** Integrated the eXtreme Gradient Boosting framework to sequentialize tree training with gradient descent optimization for maximal predictive performance.
* **Evaluation Framework:** Executed cross-comparisons using comprehensive Confusion Matrices and explicit Classification Reports (Precision, Recall, F1-Score, and overall Accuracy).

## How to Run

1. Open the `.ipynb` notebook file in Google Colab.
2. Run the first cell to initialize the environment.
3. When prompted by `files.upload()`, upload the dataset file provided in this repository.
4. Run the remaining cells sequentially to view the data analysis and model outputs.
