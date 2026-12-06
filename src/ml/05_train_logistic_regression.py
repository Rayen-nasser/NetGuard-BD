import csv
from pathlib import Path
import time

from pyspark.sql import SparkSession
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import (
    MulticlassClassificationEvaluator,
    BinaryClassificationEvaluator
)
from pyspark.sql import functions as F
# ==========================================
# STEP 1: INITIALIZE SPARK
# ==========================================

spark = (
    SparkSession.builder
    .appName("NetGuard-BD-Logistic-Regression")
    .master("local[2]")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

# ==========================================
# STEP 2: LOAD PREPARED DATASETS
# ==========================================

train_path = Path("data/processed/ml_train_v1").resolve()
test_path = Path("data/processed/ml_test_v1").resolve()

train_df = spark.read.parquet(str(train_path))
test_df = spark.read.parquet(str(test_path))

training_records = train_df.count()
test_records = test_df.count()
print("Training records:", training_records)
print("Testing records:", test_records)

print("Training features:", train_df.select("scaled_features").first())

# ==========================================
# STEP 3: CONFIGURE LOGISTIC REGRESSION
# ==========================================

lr = LogisticRegression(
    featuresCol="scaled_features",
    labelCol="target",
    maxIter=30,
    regParam=0.01,
    elasticNetParam=0.0
)

print("\n========== LOGISTIC REGRESSION ==========")
print("Maximum iterations:", 30)
print("Regularization parameter:", 0.01)
print("Elastic Net parameter:", 0.0)

# ==========================================
# STEP 4: TRAIN THE MODEL
# ==========================================

print("\n========== MODEL TRAINING ==========")

start_time = time.perf_counter()

lr_model = lr.fit(train_df)

training_time = time.perf_counter() - start_time

print(f"Training completed in {training_time:.2f} seconds")
print("Number of iterations:", lr_model.summary.totalIterations)
print("Model intercept:", lr_model.intercept)

# ==========================================
# STEP 5: GENERATE PREDICTIONS
# ==========================================

print("\n========== MODEL PREDICTIONS ==========")

predictions = lr_model.transform(
    test_df.select("target", "scaled_features")
).select(
    "target",
    "prediction",
    "probability",
    "rawPrediction"
)

predictions.select(
    "target",
    "prediction",
    "probability"
).show(10, truncate=False)

# ==========================================
# STEP 6: CONFUSION MATRIX
# ==========================================

print("\n========== CONFUSION MATRIX ==========")

predictions.groupBy(
    "target",
    "prediction"
).count().orderBy(
    "target",
    "prediction"
).show()

# ==========================================
# STEP 7: CLASSIFICATION METRICS
# ==========================================

results = predictions.agg(
    F.sum(
        F.when(
            (F.col("target") == 1.0) &
            (F.col("prediction") == 1.0), 1
        ).otherwise(0)
    ).alias("TP"),

    F.sum(
        F.when(
            (F.col("target") == 0.0) &
            (F.col("prediction") == 1.0), 1
        ).otherwise(0)
    ).alias("FP"),

    F.sum(
        F.when(
            (F.col("target") == 0.0) &
            (F.col("prediction") == 0.0), 1
        ).otherwise(0)
    ).alias("TN"),

    F.sum(
        F.when(
            (F.col("target") == 1.0) &
            (F.col("prediction") == 0.0), 1
        ).otherwise(0)
    ).alias("FN")
).first()

TP = results["TP"]
FP = results["FP"]
TN = results["TN"]
FN = results["FN"]

precision = TP / (TP + FP) if TP + FP else 0
recall = TP / (TP + FN) if TP + FN else 0
f1 = (
    2 * precision * recall / (precision + recall)
    if precision + recall else 0
)
accuracy = (TP + TN) / (TP + TN + FP + FN)

print("\n========== EVALUATION RESULTS ==========")
print(f"True Positives:  {TP:,}")
print(f"False Positives: {FP:,}")
print(f"True Negatives:  {TN:,}")
print(f"False Negatives: {FN:,}")

print(f"\nAccuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-score:  {f1:.4f}")

# ==========================================
# STEP 8: AUC METRICS
# ==========================================

auc_evaluator = BinaryClassificationEvaluator(
    labelCol="target",
    rawPredictionCol="rawPrediction",
    metricName="areaUnderROC"
)

pr_evaluator = BinaryClassificationEvaluator(
    labelCol="target",
    rawPredictionCol="rawPrediction",
    metricName="areaUnderPR"
)

roc_auc = auc_evaluator.evaluate(predictions)
pr_auc = pr_evaluator.evaluate(predictions)
print(f"ROC-AUC: {roc_auc:.4f}")
print(f"PR-AUC:  {pr_auc:.4f}")

metrics_path = Path(
    "reports/dashboard_data/logistic_regression_metrics.csv"
)
metrics_path.parent.mkdir(parents=True, exist_ok=True)
with metrics_path.open("w", newline="", encoding="utf-8") as metrics_file:
    writer = csv.DictWriter(
        metrics_file,
        fieldnames=[
            "Model",
            "Accuracy",
            "Precision",
            "Recall",
            "F1-score",
            "ROC-AUC",
            "PR-AUC",
            "Training records",
            "Test records",
        ],
    )
    writer.writeheader()
    writer.writerow({
        "Model": "Logistic Regression",
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1,
        "ROC-AUC": roc_auc,
        "PR-AUC": pr_auc,
        "Training records": training_records,
        "Test records": test_records,
    })

print(f"Dashboard metrics saved to {metrics_path}")

spark.stop()