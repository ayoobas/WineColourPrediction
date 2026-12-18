# 🍷 Machine Learning-Based Wine Quality Prediction

A Machine Learning-based Wine Quality Prediction project developed using Python to analyze the physicochemical properties of wine and predict its quality through supervised machine learning classification algorithms.

The project implements LabelEncoder for target variable encoding and Synthetic Minority Over-sampling Technique (SMOTE) to address class imbalance and reduce majority-class bias during model training.

Multiple machine learning algorithms, including LogisticRegression, DecisionTreeClassifier, RandomForestClassifier, and ExtraTreesClassifier, were trained and evaluated using accuracy, precision, recall, and F1-score.

ExtraTreesClassifier achieved the highest accuracy compared to the other classification models and was selected as the final model for wine quality prediction.

## 🚀 Features

- Wine quality prediction using machine learning
- Exploratory Data Analysis (EDA)
- Physicochemical property analysis
- Data cleaning and preprocessing
- Target variable encoding using LabelEncoder
- Class imbalance handling using SMOTE
- Multiple classification model training
- Machine learning model comparison
- Performance evaluation using accuracy, precision, recall, and F1-score
- ExtraTreesClassifier model development
- Predictive analytics for wine quality assessment

## 🎯 Project Objectives

- Develop a machine learning model for predicting wine quality.
- Analyze the relationship between physicochemical properties and wine quality.
- Identify important characteristics associated with wine quality.
- Implement LabelEncoder for target variable transformation.
- Address class imbalance using SMOTE.
- Train and evaluate multiple supervised machine learning algorithms.
- Compare classification models using performance evaluation metrics.
- Select the best-performing model based on accuracy.
- Demonstrate the practical application of machine learning in product quality assessment.

## 🏗️ Technologies Used

| Technology             | Purpose                                |
| ---------------------- | -------------------------------------- |
| Python                 | Machine learning and data analysis     |
| Pandas                 | Data manipulation and preprocessing    |
| NumPy                  | Numerical and statistical computations |
| Scikit-learn           | Machine learning model development     |
| Imbalanced-learn       | Class imbalance management             |
| LabelEncoder           | Target variable encoding               |
| SMOTE                  | Synthetic minority-class oversampling  |
| Matplotlib             | Data visualization                     |
| Seaborn                | Statistical data visualization         |
| LogisticRegression     | Classification model                   |
| DecisionTreeClassifier | Decision tree classification           |
| RandomForestClassifier | Ensemble classification                |
| ExtraTreesClassifier   | Final prediction model                 |
| GitHub                 | Source code management                 |

## 📂 Dataset Description

The wine quality dataset contains physicochemical properties that can be analyzed to determine the quality classification of wine.

A typical wine quality dataset contains the following attributes:

| Feature              | Description                             |
| -------------------- | --------------------------------------- |
| Fixed Acidity        | Concentration of non-volatile acids     |
| Volatile Acidity     | Concentration of volatile acids         |
| Citric Acid          | Citric acid concentration               |
| Residual Sugar       | Sugar remaining after fermentation      |
| Chlorides            | Salt concentration                      |
| Free Sulfur Dioxide  | Amount of free sulfur dioxide           |
| Total Sulfur Dioxide | Total sulfur dioxide concentration      |
| Density              | Density of the wine                     |
| pH                   | Acidity or alkalinity level             |
| Sulphates            | Sulphate concentration                  |
| Alcohol              | Alcohol percentage                      |
| Quality              | Wine quality rating and target variable |

### Target Variable

The quality column represents the target variable used for machine learning classification.

Wine quality ratings can be encoded into numerical class labels using LabelEncoder.

## 🔍 Exploratory Data Analysis (EDA)

Exploratory data analysis helps identify relationships, patterns, distributions, and characteristics associated with wine quality.

### Statistical Analysis

- Dataset summary statistics
- Missing value identification
- Duplicate record identification
- Feature distribution analysis
- Outlier identification
- Target variable distribution
- Class imbalance identification

### Physicochemical Analysis

- Relationship between alcohol content and wine quality
- Acidity distribution
- Residual sugar analysis
- pH level analysis
- Sulphate concentration analysis
- Wine density analysis
- Feature correlation analysis

### Example Data Analysis

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("winequality.csv")

print(df.head())
print(df.info())
print(df.describe())
print(df.isnull().sum())
print(df["quality"].value_counts())
```

### Wine Quality Distribution

```python
sns.countplot(
    data=df,
    x="quality"
)

plt.title("Wine Quality Distribution")
plt.xlabel("Wine Quality")
plt.ylabel("Frequency")

plt.show()
```

### Feature Correlation Analysis

```python
plt.figure(figsize=(12, 8))

sns.heatmap(
    df.corr(numeric_only=True),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Wine Quality Feature Correlation")

plt.show()
```

Correlation analysis helps identify statistical relationships between wine characteristics and quality ratings.

## 🧹 Data Cleaning and Preprocessing

Data preprocessing prepares the dataset for machine learning model development.

Typical preprocessing activities include:

- Handling missing values
- Identifying duplicate records
- Examining feature distributions
- Identifying outliers
- Encoding target variables
- Separating independent and dependent variables
- Splitting the dataset into training and testing sets
- Handling class imbalance using SMOTE
- Preparing data for classification model training

### Separating Features and Target Variable

```python
X = df.drop(columns=["quality"])

y = df["quality"]
```

The independent variables represent the physicochemical properties of wine, while the dependent variable represents wine quality.

## 🔢 Target Variable Encoding Using LabelEncoder

LabelEncoder is a preprocessing technique provided by Scikit-learn that converts target labels into numerical class representations suitable for machine learning classification.

### Example Implementation

```python
from sklearn.preprocessing import LabelEncoder

label_encoder = LabelEncoder()

y_encoded = label_encoder.fit_transform(y)

print(label_encoder.classes_)
print(y_encoded)
```

### Benefits of LabelEncoder

- Converts target labels into numerical representations.
- Simplifies target variable processing.
- Supports multiclass classification.
- Maintains consistent class mappings.
- Enables conversion of encoded predictions back into original quality ratings.

## 📊 Training and Testing Dataset

The dataset is divided into training and testing sets to evaluate model performance on unseen observations.

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
)
```

The training dataset is used for model development, while the testing dataset is reserved for final model evaluation.

Stratified splitting helps preserve the original class distribution across both datasets.

## ⚖️ Handling Class Imbalance Using SMOTE

Synthetic Minority Over-sampling Technique (SMOTE) is a resampling technique used to address imbalanced classification datasets.

Wine quality datasets may contain significantly more observations belonging to certain quality ratings than others. This imbalance can cause machine learning models to favor frequently occurring quality classes.

SMOTE generates synthetic minority-class observations based on neighboring samples, improving minority-class representation during model training.

### Example SMOTE Implementation

```python
from imblearn.over_sampling import SMOTE
from collections import Counter

smote = SMOTE(random_state=42)

X_resampled, y_resampled = smote.fit_resample(
    X_train,
    y_train
)

print("Before SMOTE:")
print(Counter(y_train))

print("After SMOTE:")
print(Counter(y_resampled))
```

### Benefits of SMOTE

- Balances the training dataset.
- Improves minority-class representation.
- Reduces majority-class dominance.
- Supports learning across different wine quality categories.
- May improve minority-class recall.
- Supports more comprehensive classification performance.

SMOTE should be applied exclusively to training data to prevent data leakage. Its nearest-neighbor parameter should also be adjusted when minority classes contain very few observations.

##

## 📈 Model Performance Evaluation

The machine learning models were evaluated using four major classification performance metrics.

| Metric    | Description                                                  |
| --------- | ------------------------------------------------------------ |
| Accuracy  | Proportion of correctly classified wine samples              |
| Precision | Proportion of predicted class observations that are correct  |
| Recall    | Proportion of actual class observations correctly identified |
| F1-Score  | Harmonic mean of precision and recall                        |

### Accuracy

Accuracy measures the overall proportion of correctly classified observations.

```python
from sklearn.metrics import accuracy_score

accuracy = accuracy_score(y_test, y_pred)
```

### Precision

Precision measures how many observations predicted as belonging to a particular class actually belong to that class.

```python
from sklearn.metrics import precision_score

precision = precision_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)
```

### Recall

Recall measures the ability of the model to correctly identify actual observations belonging to each class.

```python
from sklearn.metrics import recall_score

recall = recall_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)
```

### F1-Score

F1-score provides a balanced measurement of precision and recall.

```python
from sklearn.metrics import f1_score

f1 = f1_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)
```



The classification report helps evaluate model performance across individual wine quality categories rather than relying exclusively on overall accuracy.

## 📉 Confusion Matrix

The confusion matrix provides a detailed representation of correctly and incorrectly classified wine samples.

```python
from sklearn.metrics import confusion_matrix

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=range(len(label_encoder.classes_))
)

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=label_encoder.classes_,
    yticklabels=label_encoder.classes_
)

plt.title("ExtraTreesClassifier Confusion Matrix")
plt.xlabel("Predicted Wine Quality")
plt.ylabel("Actual Wine Quality")

plt.show()
```

### Benefits of Confusion Matrix Analysis

- Identifies correctly classified wine samples.
- Identifies incorrectly classified quality categories.
- Supports detailed multiclass performance evaluation.
- Helps identify minority-class prediction challenges.
- Provides insights into classification errors.

## 📊 Feature Importance Analysis

ExtraTreesClassifier provides feature importance scores that can help identify the physicochemical properties contributing most to wine quality predictions.

```python
importance = final_model.named_steps[
    "classifier"
].feature_importances_

feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": importance
}).sort_values(
    by="Importance",
    ascending=False
)

print(feature_importance)
```

### Feature Importance Visualization

```python
plt.figure(figsize=(10, 6))

sns.barplot(
    data=feature_importance,
    x="Importance",
    y="Feature"
)

plt.title("Wine Quality Feature Importance")
plt.xlabel("Importance Score")
plt.ylabel("Wine Characteristics")

plt.show()
```

Feature importance analysis provides insights into the variables influencing model predictions. However, feature importance does not establish a causal relationship between individual properties and wine quality.

## 🔮 Wine Quality Prediction

The trained ExtraTreesClassifier model can generate wine quality predictions based on physicochemical input features.

### Example Prediction

```python
sample = X_test.iloc[[0]]

prediction = final_model.predict(sample)

predicted_quality = label_encoder.inverse_transform(
    prediction
)

print("Predicted Wine Quality:", predicted_quality[0])
```

LabelEncoder's inverse transformation converts the predicted numerical class into its original wine quality rating.

## 💾 Model Serialization

The trained machine learning pipeline and LabelEncoder can be serialized using Joblib for subsequent prediction and application integration.

### Save the Model

```python
import joblib

joblib.dump(
    final_model,
    "wine_quality_model.pkl"
)

joblib.dump(
    label_encoder,
    "label_encoder.pkl"
)
```

### Load the Model

```python
loaded_model = joblib.load(
    "wine_quality_model.pkl"
)

loaded_encoder = joblib.load(
    "label_encoder.pkl"
)
```

Saving the complete machine learning pipeline preserves the preprocessing configuration and trained classification model.

Serialized model files should only be loaded from trusted sources.

## 🏛️ System Architecture

```text
              Wine Quality Dataset
                       │
                       ▼
                Data Collection
                       │
                       ▼
           Exploratory Data Analysis
                       │
                       ▼
          Data Cleaning and Preparation
                       │
                       ▼
                LabelEncoder
                       │
                       ▼
             Train-Test Splitting
                       │
             ┌─────────┴─────────┐
             ▼                   ▼
        Training Data       Testing Data
             │                   │
             ▼                   │
       Feature Scaling           │
             │                   │
             ▼                   │
       SMOTE Resampling          │
             │                   │
             ▼                   │
      Machine Learning           │
        Model Training           │
             │                   │
             ├── LogisticRegression
             ├── DecisionTreeClassifier
             ├── RandomForestClassifier
             └── ExtraTreesClassifier
             │                   │
             ▼                   ▼
       Model Performance Evaluation
                       │
                       ├── Accuracy
                       ├── Precision
                       ├── Recall
                       └── F1-Score
                       │
                       ▼
              Model Comparison
                       │
                       ▼
          ExtraTreesClassifier Selection
                       │
                       ▼
             Wine Quality Prediction
```

## 📁 Project Structure

Illustrative project structure:

```text
wine_quality_prediction/
│
├── data/
│   └── winequality.csv
│
├── notebooks/
│   └── wine_quality_prediction.ipynb
│
├── models/
│   ├── wine_quality_model.pkl
│   └── label_encoder.pkl
│
├── reports/
│   └── model_comparison.csv
│
├── visualizations/
│   ├── correlation_matrix.png
│   ├── quality_distribution.png
│   ├── model_comparison.png
│   ├── confusion_matrix.png
│   └── feature_importance.png
│
├── requirements.txt
├── README.md
└── .gitignore
```

## ⚙️ Installation and Configuration

### 1. Clone the Repository

```bash
git clone https://github.com/yourusername/wine_quality_prediction.git

cd wine_quality_prediction
```

### 2. Create a Virtual Environment

```bash
python -m venv env
```

Activate the environment on Windows:

```bash
env\Scripts\activate
```

On Linux/macOS:

```bash
source env/bin/activate
```

### 3. Install Required Dependencies

```bash
pip install -r requirements.txt
```

Alternatively:

```bash
pip install pandas numpy scikit-learn imbalanced-learn matplotlib seaborn joblib notebook
```

### 4. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open the wine quality prediction notebook and execute the cells sequentially.

## 🔄 Project Workflow

1. Collect and load the wine quality dataset.
2. Examine dataset structure and statistical properties.
3. Perform exploratory data analysis.
4. Clean and preprocess the dataset.
5. Analyze physicochemical properties.
6. Separate independent features and the target variable.
7. Encode target labels using LabelEncoder.
8. Split the dataset into training and testing sets.
9. Apply SMOTE to address training class imbalance.
10. Train LogisticRegression.
11. Train DecisionTreeClassifier.
12. Train RandomForestClassifier.
13. Train ExtraTreesClassifier.
14. Evaluate models using accuracy, precision, recall, and F1-score.
15. Compare classification model performance.
16. Select ExtraTreesClassifier as the final prediction model.
17. Generate wine quality predictions.

## 📈 Business Benefits

- Supports data-driven wine quality assessment.
- Provides insights into physicochemical properties.
- Supports automated product quality classification.
- Helps identify characteristics associated with wine quality.
- Supports quality control and production research.
- Reduces reliance on exclusively manual quality assessment.
- Demonstrates predictive analytics in food and beverage manufacturing.
- Provides a foundation for intelligent product quality management systems.

## 🏆 Project Achievements

- Developed a machine learning-based Wine Quality Prediction System.
- Conducted exploratory data analysis on wine quality characteristics.
- Implemented LabelEncoder for target variable transformation.
- Applied SMOTE to address class imbalance.
- Trained and evaluated four supervised machine learning classification algorithms.
- Evaluated model performance using accuracy, precision, recall, and F1-score.
- Identified ExtraTreesClassifier as the model with the highest accuracy.
- Applied ensemble learning techniques to wine quality classification.
- Demonstrated practical data preprocessing and predictive analytics skills.
- Established a foundation for intelligent product quality assessment using machine learning.

## 🌍 Potential Use Cases

- Wine quality assessment
- Food and beverage manufacturing
- Product quality control
- Agricultural product analysis
- Laboratory quality assessment
- Manufacturing process optimization
- Food science research
- Predictive analytics
- Machine learning research
- Intelligent quality management systems

## 👨‍💻 Author

**AI/ML Engineer & Django Developer**

Specializing in Python, Data Analysis, Machine Learning, Deep Learning, Django, Django REST Framework, FastAPI, Agentic AI, intelligent automation, Docker, and AWS cloud deployment.

**GitHub:** [https://github.com/ayoobas](https://github.com/ayoobas)

## 📌 Conclusion

The Machine Learning-Based Wine Quality Prediction project demonstrates the practical application of exploratory data analysis, LabelEncoder, SMOTE resampling, supervised machine learning, and ensemble classification in product quality assessment.

By training and evaluating LogisticRegression, DecisionTreeClassifier, RandomForestClassifier, and ExtraTreesClassifier using accuracy, precision, recall, and F1-score, the project demonstrates a comparative approach to machine learning model development.

ExtraTreesClassifier achieved the highest accuracy and was selected as the final prediction model, establishing a foundation for intelligent wine quality classification, automated quality assessment, and data-driven decision-making in the food and beverage industry.
