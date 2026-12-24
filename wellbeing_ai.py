
# ================================================================
# WELLBEING AI
# AI-POWERED PERSONAL HEALTH MONITORING AND
# LIFESTYLE RECOMMENDATION SYSTEM
#
# Developed by: Epuri Jessie Keren
# Registration No: 24BCA7896
#
# Algorithm: Random Forest Classifier
# Language: Python
# Dataset: health_dataset.xlsx
# ================================================================

# ======================== 1. IMPORT LIBRARIES ===================

import os
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score
)

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, label_binarize
from sklearn.impute import SimpleImputer

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    auc
)

from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore")

# ======================== 2. CONFIGURATION ======================

PROJECT_NAME = "WellBeing AI"

DATASET_PATH = "health_dataset.xlsx"

OUTPUT_DIR = "WellBeing_Outputs"
GRAPH_DIR = os.path.join(OUTPUT_DIR, "graphs")
MODEL_DIR = os.path.join(OUTPUT_DIR, "models")

RANDOM_STATE = 42

os.makedirs(GRAPH_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", palette="deep")

plt.rcParams["figure.figsize"] = (10, 6)
plt.rcParams["font.size"] = 11


def save_graph(filename):
    """Save graph in high resolution."""
    path = os.path.join(GRAPH_DIR, filename)
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close()


# ======================== 3. PROJECT INTRODUCTION ================

def project_intro():

    print("\n" + "=" * 65)
    print("                 WELCOME TO WELLBEING AI")
    print("=" * 65)

    print("AI-Powered Personal Health Monitoring and")
    print("Lifestyle Recommendation System")

    print("\nDeveloped by: Epuri Jessie Keren")
    print("Registration No: 24BCA7896")

    print("=" * 65)


# ======================== 4. LOAD DATASET =======================

def load_dataset():

    print("\n[1] LOADING DATASET...")

    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}. "
            "Place health_dataset.xlsx in the project folder."
        )

    df = pd.read_excel(DATASET_PATH)

    required_columns = [
        "Age", "Height", "Weight", "BMI",
        "SleepHours", "ExerciseLevel",
        "WaterIntake", "Smoking", "Alcohol",
        "HealthRisk"
    ]

    missing_columns = set(required_columns) - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    df = df[required_columns].copy()

    print("\nDataset loaded successfully!")
    print("Dataset Shape:", df.shape)

    print("\nFirst Five Records:")
    print(df.head())

    return df


# ======================== 5. DATA CLEANING =======================

def clean_dataset(df):

    print("\n[2] DATA CLEANING...")

    print("\nMissing Values Before Cleaning:")
    print(df.isnull().sum())

    print("\nDuplicate Records:", df.duplicated().sum())

    df = df.drop_duplicates().copy()

    df["HealthRisk"] = df["HealthRisk"].astype("string").str.strip()

    df = df.dropna(subset=["HealthRisk"]).copy()

    numeric_columns = [
        "Age", "Height", "Weight",
        "BMI", "SleepHours", "WaterIntake"
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    categorical_columns = [
        "ExerciseLevel", "Smoking", "Alcohol"
    ]

    for col in categorical_columns:
        df[col] = df[col].astype("string").str.strip()

    # Replace empty strings with missing values
    df = df.replace(r"^\s*$", np.nan, regex=True)

    print("\nCleaned Dataset Shape:", df.shape)

    print("\nRemaining Missing Values:")
    print(df.isnull().sum())

    print("\nHealth Risk Distribution:")
    print(df["HealthRisk"].value_counts())

    return df


# ======================== 6. DATASET EXPLORATION =================

def dataset_exploration(df):

    print("\n[3] DATASET EXPLORATION...")

    print("\nDataset Information:")
    df.info()

    print("\nStatistical Summary:")
    print(df.describe(include="all"))

    print("\nHealth Risk Percentages:")
    print(
        df["HealthRisk"].value_counts(normalize=True) * 100
    )


# ======================== 7. EXPLORATORY DATA ANALYSIS ===========

def exploratory_analysis(df):

    print("\n[4] GENERATING DATA VISUALIZATIONS...")

    # GRAPH 1: Health Risk Distribution

    plt.figure(figsize=(9, 6))

    ax = sns.countplot(
        data=df,
        x="HealthRisk",
        order=df["HealthRisk"].value_counts().index
    )

    for container in ax.containers:
        ax.bar_label(container)

    plt.title("Health Risk Category Distribution",
              fontsize=16, fontweight="bold")

    plt.xlabel("Health Risk")
    plt.ylabel("Number of Records")

    save_graph("01_health_risk_distribution.png")

    # GRAPH 2: Age Distribution

    plt.figure(figsize=(9, 6))

    sns.histplot(
        data=df,
        x="Age",
        bins=20,
        kde=True
    )

    plt.title("Age Distribution",
              fontsize=16, fontweight="bold")

    plt.xlabel("Age")
    plt.ylabel("Frequency")

    save_graph("02_age_distribution.png")

    # GRAPH 3: Lifestyle Analysis

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    sns.countplot(
        data=df,
        x="ExerciseLevel",
        hue="HealthRisk",
        ax=axes[0]
    )

    axes[0].set_title("Exercise Level vs Health Risk")

    sns.countplot(
        data=df,
        x="Smoking",
        hue="HealthRisk",
        ax=axes[1]
    )

    axes[1].set_title("Smoking vs Health Risk")

    sns.countplot(
        data=df,
        x="Alcohol",
        hue="HealthRisk",
        ax=axes[2]
    )

    axes[2].set_title("Alcohol vs Health Risk")

    for ax in axes:
        ax.tick_params(axis="x", rotation=25)

    save_graph("03_lifestyle_analysis.png")

    # GRAPH 4: Correlation Heatmap

    plt.figure(figsize=(12, 8))

    numeric_df = df.select_dtypes(include=np.number)

    correlation = numeric_df.corr()

    sns.heatmap(
        correlation,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        linewidths=0.5
    )

    plt.title("Health Parameters Correlation Heatmap",
              fontsize=16, fontweight="bold")

    save_graph("04_correlation_heatmap.png")

    # GRAPH 5: Health Parameter Analysis

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    sns.boxplot(
        data=df,
        x="HealthRisk",
        y="SleepHours",
        ax=axes[0]
    )

    axes[0].set_title("Sleep Hours Across Health Risk Categories")

    sns.boxplot(
        data=df,
        x="HealthRisk",
        y="WaterIntake",
        ax=axes[1]
    )

    axes[1].set_title("Water Intake Across Health Risk Categories")

    save_graph("05_health_parameter_analysis.png")

    print("\nExploratory Data Analysis Completed!")


# ======================== 8. FEATURE PREPROCESSING ===============

def prepare_data(df):

    print("\n[5] PREPARING DATA FOR MACHINE LEARNING...")

    X = df.drop("HealthRisk", axis=1)

    y = df["HealthRisk"].astype(str)

    numeric_features = [
        "Age", "Height", "Weight",
        "BMI", "SleepHours", "WaterIntake"
    ]

    categorical_features = [
        "ExerciseLevel", "Smoking", "Alcohol"
    ]

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median"))
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numerical", numeric_transformer, numeric_features),
            ("categorical", categorical_transformer,
             categorical_features)
        ]
    )

    return X, y, preprocessor


# ======================== 9. TRAIN TEST SPLIT ====================

def split_data(X, y):

    print("\n[6] SPLITTING DATASET...")

    if y.value_counts().min() < 2:
        raise ValueError(
            "Each HealthRisk category needs at least two records "
            "for stratified train-test splitting."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print("Training Records:", len(X_train))
    print("Testing Records:", len(X_test))

    return X_train, X_test, y_train, y_test


# ======================== 10. MODEL TRAINING =====================

def train_model(X_train, y_train, preprocessor):

    print("\n[7] TRAINING RANDOM FOREST CLASSIFIER...")

    classifier = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_split=4,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier)
        ]
    )

    model.fit(X_train, y_train)

    print("\nModel Training Completed Successfully!")

    return model


# ======================== 11. MODEL EVALUATION ==================

def evaluate_model(model, X_test, y_test):

    print("\n[8] MODEL EVALUATION...")

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test, y_pred,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_test, y_pred,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        y_test, y_pred,
        average="macro",
        zero_division=0
    )

    metrics = {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    }

    print("\n" + "=" * 60)
    print("              MODEL PERFORMANCE")
    print("=" * 60)

    for name, value in metrics.items():
        print(f"{name:15}: {value * 100:.2f}%")

    print("\nClassification Report:")

    report = classification_report(
        y_test,
        y_pred,
        zero_division=0
    )

    print(report)

    pd.DataFrame(
        classification_report(
            y_test,
            y_pred,
            output_dict=True,
            zero_division=0
        )
    ).transpose().to_csv(
        os.path.join(OUTPUT_DIR, "classification_report.csv")
    )

    pd.DataFrame(
        list(metrics.items()),
        columns=["Metric", "Score"]
    ).to_csv(
        os.path.join(OUTPUT_DIR, "model_metrics.csv"),
        index=False
    )

    pd.DataFrame({
        "Actual": y_test.values,
        "Predicted": y_pred
    }).to_csv(
        os.path.join(OUTPUT_DIR, "prediction_results.csv"),
        index=False
    )

    return y_pred, metrics


# ======================== 12. CONFUSION MATRIX ===================

def plot_confusion_matrix(model, y_test, y_pred):

    print("\n[9] GENERATING CONFUSION MATRIX...")

    labels = model.named_steps["classifier"].classes_

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=labels
    )

    plt.figure(figsize=(8, 6))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels
    )

    plt.title("WellBeing AI - Confusion Matrix",
              fontsize=16, fontweight="bold")

    plt.xlabel("Predicted Category")
    plt.ylabel("Actual Category")

    save_graph("06_confusion_matrix.png")


# ======================== 13. CROSS VALIDATION ===================

def cross_validation(model, X, y):

    print("\n[10] PERFORMING CROSS VALIDATION...")

    minimum_class_count = y.value_counts().min()

    n_splits = min(5, int(minimum_class_count))

    if n_splits < 2:
        print("Cross-validation skipped: insufficient class records.")
        return None

    cv = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    scores = cross_val_score(
        model,
        X,
        y,
        cv=cv,
        scoring="f1_macro",
        n_jobs=-1
    )

    for i, score in enumerate(scores, 1):
        print(f"Fold {i}: {score * 100:.2f}%")

    print(
        "\nMean Cross Validation Macro F1:",
        f"{scores.mean() * 100:.2f}%"
    )

    print(
        "Standard Deviation:",
        f"{scores.std() * 100:.2f}%"
    )

    pd.DataFrame({
        "Fold": range(1, len(scores) + 1),
        "Macro_F1": scores
    }).to_csv(
        os.path.join(OUTPUT_DIR, "cross_validation_results.csv"),
        index=False
    )

    return scores


# ======================== 14. FEATURE IMPORTANCE =================

def feature_importance_analysis(model, X_test, y_test):

    print("\n[11] CALCULATING FEATURE IMPORTANCE...")

    result = permutation_importance(
        model,
        X_test,
        y_test,
        n_repeats=10,
        random_state=RANDOM_STATE,
        scoring="f1_macro",
        n_jobs=-1
    )

    importance_df = pd.DataFrame({
        "Feature": X_test.columns,
        "Importance": result.importances_mean,
        "Standard_Deviation": result.importances_std
    }).sort_values(
        by="Importance",
        ascending=False
    )

    print("\nFeature Importance:")
    print(importance_df.to_string(index=False))

    importance_df.to_csv(
        os.path.join(OUTPUT_DIR, "feature_importance.csv"),
        index=False
    )

    plt.figure(figsize=(10, 7))

    sns.barplot(
        data=importance_df,
        x="Importance",
        y="Feature"
    )

    plt.title("Feature Importance - WellBeing AI",
              fontsize=16, fontweight="bold")

    plt.xlabel("Mean Decrease in Macro F1 Score")
    plt.ylabel("Input Features")

    save_graph("07_feature_importance.png")

    return importance_df


# ======================== 15. ROC CURVE ==========================

def plot_roc_curve(model, X_test, y_test):

    print("\n[12] GENERATING ROC CURVES...")

    classes = model.named_steps["classifier"].classes_

    if len(classes) < 2:
        print("ROC curve skipped: only one target class.")
        return

    y_binary = label_binarize(
        y_test,
        classes=classes
    )

    probabilities = model.predict_proba(X_test)

    plt.figure(figsize=(9, 7))

    for i, class_name in enumerate(classes):

        if len(np.unique(y_binary[:, i])) < 2:
            continue

        fpr, tpr, thresholds = roc_curve(
            y_binary[:, i],
            probabilities[:, i]
        )

        roc_auc = auc(fpr, tpr)

        plt.plot(
            fpr,
            tpr,
            linewidth=2,
            label=f"{class_name} (AUC = {roc_auc:.2f})"
        )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random Classifier"
    )

    plt.title("Multiclass ROC Curve",
              fontsize=16, fontweight="bold")

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")

    plt.legend()
    save_graph("08_roc_curve.png")


# ======================== 16. PERFORMANCE GRAPH ==================

def plot_model_performance(metrics):

    print("\n[13] GENERATING MODEL PERFORMANCE GRAPH...")

    metrics_df = pd.DataFrame({
        "Metric": list(metrics.keys()),
        "Score": list(metrics.values())
    })

    plt.figure(figsize=(10, 6))

    ax = sns.barplot(
        data=metrics_df,
        x="Metric",
        y="Score"
    )

    ax.set_ylim(0, 1.05)

    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f")

    plt.title("WellBeing AI - Model Performance",
              fontsize=16, fontweight="bold")

    plt.ylabel("Score")
    plt.xlabel("Evaluation Metric")

    save_graph("09_model_performance.png")


# ======================== 17. RECOMMENDATION ENGINE ===============

def generate_recommendations(prediction):

    recommendations = {

        "High": [
            "Consider discussing your health concerns with a qualified healthcare professional.",
            "Build a consistent sleep routine.",
            "Choose a balanced and varied diet.",
            "Include suitable physical activities in your routine.",
            "Avoid tobacco and seek support if needed.",
            "Maintain regular preventive healthcare."
        ],

        "Moderate": [
            "Develop consistent daily lifestyle habits.",
            "Maintain regular sleep schedules.",
            "Include nutritious foods in your diet.",
            "Choose enjoyable physical activities.",
            "Monitor your general wellbeing.",
            "Consider routine preventive health check-ups."
        ],

        "Low": [
            "Continue maintaining supportive lifestyle habits.",
            "Maintain a consistent sleep schedule.",
            "Stay physically active in ways you enjoy.",
            "Maintain balanced nutrition and hydration.",
            "Continue routine preventive healthcare."
        ]
    }

    print("\n" + "=" * 60)
    print("             LIFESTYLE RECOMMENDATIONS")
    print("=" * 60)

    for index, item in enumerate(
        recommendations.get(prediction, [
            "Consult a qualified healthcare professional "
            "for interpretation of this prediction."
        ]), 1
    ):

        print(f"{index}. {item}")

    print("\nNote: Recommendations are general and not medical advice.")


# ======================== 18. USER PREDICTION ====================

def predict_user_health(model, X):

    print("\n[14] USER HEALTH ASSESSMENT")

    print("\nEnter the following lifestyle information:")

    try:

        age = float(input("Age: "))
        height = float(input("Height in metres: "))
        weight = float(input("Weight in kg: "))
        sleep = float(input("Sleep hours: "))

        exercise = input(
            "Exercise Level (Low/Moderate/High): "
        ).strip()

        water = float(input("Water Intake in litres: "))

        smoking = input(
            "Smoking (Yes/No): "
        ).strip()

        alcohol = input(
            "Alcohol (No/Occasional/Frequent): "
        ).strip()

        if height <= 0 or weight <= 0:
            raise ValueError("Height and weight must be positive.")

        bmi = round(weight / (height ** 2), 1)

        user_data = {
            "Age": age,
            "Height": height,
            "Weight": weight,
            "BMI": bmi,
            "SleepHours": sleep,
            "ExerciseLevel": exercise,
            "WaterIntake": water,
            "Smoking": smoking,
            "Alcohol": alcohol
        }

        user_df = pd.DataFrame(
            [user_data],
            columns=X.columns
        )

        prediction = model.predict(user_df)[0]

        probabilities = model.predict_proba(user_df)[0]

        classes = model.named_steps["classifier"].classes_

        print("\n" + "=" * 60)
        print("              WELLBEING AI RESULT")
        print("=" * 60)

        print("Predicted Health Risk:", prediction)

        print("\nModel Estimated Class Probabilities:")

        for category, probability in zip(classes, probabilities):

            print(
                f"{category}: {probability * 100:.2f}%"
            )

        print(
            "\nThese are model probabilities, "
            "not clinically calibrated risk estimates."
        )

        generate_recommendations(prediction)

        return user_data, prediction, probabilities

    except ValueError as error:

        print("\nInvalid Input:", error)

        return None


# ======================== 19. SAVE MODEL =========================

def save_model(model):

    print("\n[15] SAVING TRAINED MODEL...")

    model_path = os.path.join(
        MODEL_DIR,
        "wellbeing_model.pkl"
    )

    joblib.dump(model, model_path)

    print("\nModel Saved Successfully!")
    print("Model Path:", model_path)


# ======================== 20. SAVE PROJECT SUMMARY ===============

def save_summary(metrics, df):

    summary = {
        "Project": PROJECT_NAME,
        "Developer": "Epuri Jessie Keren",
        "Registration_Number": "24BCA7896",
        "Dataset_Records": len(df),
        "Number_of_Features": len(df.columns) - 1,
        "Accuracy": metrics["Accuracy"],
        "Precision_Macro": metrics["Precision"],
        "Recall_Macro": metrics["Recall"],
        "F1_Macro": metrics["F1 Score"]
    }

    pd.DataFrame([summary]).to_csv(
        os.path.join(OUTPUT_DIR, "project_summary.csv"),
        index=False
    )


# ======================== 21. MAIN EXECUTION ====================

def main():

    try:

        project_intro()

        # Load dataset
        df = load_dataset()

        # Clean dataset
        df = clean_dataset(df)

        # Dataset exploration
        dataset_exploration(df)

        # Exploratory data analysis
        exploratory_analysis(df)

        # Prepare machine learning data
        X, y, preprocessor = prepare_data(df)

        # Train-test split
        X_train, X_test, y_train, y_test = split_data(X, y)

        # Train model
        model = train_model(
            X_train,
            y_train,
            preprocessor
        )

        # Model evaluation
        y_pred, metrics = evaluate_model(
            model,
            X_test,
            y_test
        )

        # Confusion matrix
        plot_confusion_matrix(
            model,
            y_test,
            y_pred
        )

        # Cross validation
        cross_validation(
            model,
            X,
            y
        )

        # Feature importance
        feature_importance_analysis(
            model,
            X_test,
            y_test
        )

        # ROC curve
        plot_roc_curve(
            model,
            X_test,
            y_test
        )

        # Performance graph
        plot_model_performance(metrics)

        # Save model
        save_model(model)

        # Save summary
        save_summary(metrics, df)

        # Interactive prediction
        predict_user_health(model, X)

        print("\n" + "=" * 65)
        print("       WELLBEING AI EXECUTION COMPLETED SUCCESSFULLY")
        print("=" * 65)

        print("\nGenerated Outputs:")
        print("1. Nine Data Visualization Graphs")
        print("2. Trained Random Forest Model")
        print("3. Classification Report")
        print("4. Model Performance Metrics")
        print("5. Cross Validation Results")
        print("6. Feature Importance")
        print("7. Prediction Results")
        print("8. Project Summary")

        print("\nOutput Folder:", OUTPUT_DIR)

    except Exception as error:

        print("\nPROJECT EXECUTION ERROR:")
        print(error)


# ======================== 22. RUN PROJECT ========================

if __name__ == "__main__":
    main()

# ================================================================
#                  END OF WELLBEING AI PROJECT
# ================================================================
