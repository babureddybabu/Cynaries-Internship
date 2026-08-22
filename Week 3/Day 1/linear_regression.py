# Week 3 - Day 1
# Linear Regression, Ridge and Lasso
# Approved AI/ML 3M Stack: Scikit-Learn + MLflow + MLOps

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


# ============================================================
# 1. LOAD DATASET
# ============================================================

print("=" * 60)
print("LOADING CALIFORNIA HOUSING DATASET")
print("=" * 60)

housing = fetch_california_housing(as_frame=True)

X = housing.data
y = housing.target

print("\nDataset shape:", X.shape)
print("\nFeatures:")
print(X.columns.tolist())


# ============================================================
# 2. TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])


# ============================================================
# 3. DEFINE MODELS
# ============================================================

models = {
    "Linear Regression": LinearRegression(),
    "Ridge": Ridge(alpha=1.0),
    "Lasso": Lasso(alpha=0.001)
}


# ============================================================
# 4. MLflow EXPERIMENT
# ============================================================

mlflow.set_experiment("Week_3_Day_1_Linear_Regression")


# Store results
results = []


# ============================================================
# 5. TRAIN AND EVALUATE MODELS
# ============================================================

for model_name, model in models.items():

    print("\n" + "=" * 60)
    print(model_name)
    print("=" * 60)

    with mlflow.start_run(run_name=model_name):

        # Train model
        model.fit(X_train, y_train)

        # Predictions
        y_pred = model.predict(X_test)

        # Metrics
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        # Print metrics
        print("\nMSE :", mse)
        print("RMSE:", rmse)
        print("MAE :", mae)
        print("R2  :", r2)

        # ----------------------------------------------------
        # Print coefficients
        # ----------------------------------------------------

        if hasattr(model, "coef_"):
            print("\nCoefficients:")

            coefficients = pd.DataFrame({
                "Feature": X.columns,
                "Coefficient": model.coef_
            })

            print(coefficients)

        # ----------------------------------------------------
        # MLflow logging
        # ----------------------------------------------------

        mlflow.log_param("model", model_name)

        if hasattr(model, "alpha"):
            mlflow.log_param("alpha", model.alpha)

        mlflow.log_metric("MSE", mse)
        mlflow.log_metric("RMSE", rmse)
        mlflow.log_metric("MAE", mae)
        mlflow.log_metric("R2", r2)

        mlflow.sklearn.log_model(
            model,
            "model"
        )

        # Save results
        results.append({
            "Model": model_name,
            "MSE": mse,
            "RMSE": rmse,
            "MAE": mae,
            "R2": r2
        })

        # ====================================================
        # PLOT 1: PREDICTED VS ACTUAL
        # ====================================================

        plt.figure(figsize=(8, 6))

        plt.scatter(
            y_test,
            y_pred,
            alpha=0.5
        )

        plt.xlabel("Actual Values")
        plt.ylabel("Predicted Values")
        plt.title(f"{model_name} - Predicted vs Actual")

        # Perfect prediction line
        min_value = min(y_test.min(), y_pred.min())
        max_value = max(y_test.max(), y_pred.max())

        plt.plot(
            [min_value, max_value],
            [min_value, max_value],
            linestyle="--"
        )

        plt.tight_layout()

        filename = (
            model_name.lower()
            .replace(" ", "_")
            + "_predicted_vs_actual.png"
        )

        plt.savefig(filename)
        plt.close()


        # ====================================================
        # PLOT 2: RESIDUALS
        # ====================================================

        residuals = y_test - y_pred

        plt.figure(figsize=(8, 6))

        plt.scatter(
            y_pred,
            residuals,
            alpha=0.5
        )

        plt.axhline(
            y=0,
            linestyle="--"
        )

        plt.xlabel("Predicted Values")
        plt.ylabel("Residuals")
        plt.title(f"{model_name} - Residual Plot")

        plt.tight_layout()

        filename = (
            model_name.lower()
            .replace(" ", "_")
            + "_residuals.png"
        )

        plt.savefig(filename)
        plt.close()


# ============================================================
# 6. RESULTS TABLE
# ============================================================

results_df = pd.DataFrame(results)

print("\n" + "=" * 60)
print("MODEL COMPARISON")
print("=" * 60)

print(
    results_df.to_string(
        index=False
    )
)


# Save results
results_df.to_csv(
    "model_comparison.csv",
    index=False
)

print("\nResults saved to model_comparison.csv")


# ============================================================
# 7. BEST MODEL
# ============================================================

best_model = results_df.loc[
    results_df["R2"].idxmax()
]

print("\n" + "=" * 60)
print("BEST MODEL")
print("=" * 60)

print(best_model)


print("\nExecution completed successfully!")