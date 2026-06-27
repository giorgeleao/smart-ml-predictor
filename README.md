# Smart ML Predictor

## Overview

Smart ML Predictor is an interactive Machine Learning application built with Python and Streamlit. It allows users to upload their own CSV datasets, select a target variable, train a classification model, evaluate its performance, and visualize the results.

The application was designed to simplify the Machine Learning workflow while providing an intuitive interface for users without programming experience.

---

## Features

- Upload any CSV dataset
- Dataset preview
- Target variable selection
- Automatic data preprocessing
- Random Forest model training
- Model accuracy evaluation
- Confusion matrix visualization
- Feature importance analysis
- Download prediction results as CSV

---

## Technologies

- Python
- Streamlit
- Pandas
- Scikit-Learn
- Plotly

---

## Project Structure

```text
smart-ml-predictor
│
├── app.py
├── README.md
├── requirements.txt
│
├── assets
├── data
├── models
│
└── utils
    ├── preprocessing.py
    ├── training.py
    ├── evaluation.py
    └── visualization.py
```

---

## Installation

Clone the repository:

```bash
git clone https://github.com/giorgeleao/smart-ml-predictor.git
```

Enter the project folder:

```bash
cd smart-ml-predictor
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
python -m streamlit run app.py
```

---

## How to Use

1. Start the application.
2. Upload a CSV file.
3. Select the target column.
4. Click **Train Model**.
5. View the evaluation metrics.
6. Analyze the feature importance.
7. Visualize the confusion matrix.
8. Download the prediction results.

---

## Example Dataset

An example dataset is available in:

```text
data/employees.csv
```

You can also use your own CSV datasets for classification problems.

---

## Machine Learning Workflow

```
Upload CSV
      │
      ▼
Data Preview
      │
      ▼
Target Selection
      │
      ▼
Data Preprocessing
      │
      ▼
Model Training
      │
      ▼
Model Evaluation
      │
      ▼
Feature Importance
      │
      ▼
Prediction Download
```

---

## Learning Objectives

This project demonstrates practical knowledge of:

- Data preprocessing
- Supervised Machine Learning
- Classification models
- Model evaluation
- Data visualization
- Streamlit application development
- Python programming
- Software modularization

---

## Future Improvements

- Multiple Machine Learning algorithms
- Hyperparameter tuning
- Model comparison
- Cross-validation
- Model export (.pkl)
- Automatic feature engineering
- Advanced preprocessing pipeline

---

## License

This project is available for educational and portfolio purposes.