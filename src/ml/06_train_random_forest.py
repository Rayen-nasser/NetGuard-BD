
import csv
from pathlib import Path
import time

from pyspark import StorageLevel
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator


# 1. Start Spark
spark = (
    SparkSession.builder
    .appName("NetGuard-BD-Random-Forest")
    .master("local[2]")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")


# 2. Load the prepared datasets
train_path = Path("data/processed/ml_train_v1").resolve()
test_path = Path("data/processed/ml_test_v1").resolve()

train_df = spark.read.parquet(str(train_path))
test_df = spark.read.parquet(str(test_path))

training_records = train_df.count()
test_records = test_df.count()
print("Training records:", training_records)
print("Testing records:", test_records)


# 3. Recover feature names from VectorAssembler metadata
metadata = train_df.schema["features"].metadata

ml_attributes = metadata.get("ml_attr", {}).get("attrs", {})

feature_attributes = [
    attribute
    for group in ml_attributes.values()
    for attribute in group
]

feature_names = [
    attribute["name"]
    for attribute in sorted(
        feature_attributes,
        key=lambda attribute: attribute["idx"]
    )
]

print("\n========== FEATURE VALIDATION ==========")
print("Number of feature names:", len(feature_names))
print("Number of features in vector:", train_df.first()["features"].size)

if len(feature_names) != train_df.first()["features"].size:
    raise ValueError("Feature names do not match vector dimensions!")


# 4. Keep only the required columns
train_df = train_df.select("features", "target")
test_df = test_df.select("features", "target")


# 5. Configure Random Forest
rf = RandomForestClassifier(
    featuresCol="features",
    labelCol="target",
    numTrees=30,
    maxDepth=8,
    maxBins=32,
    featureSubsetStrategy="sqrt",
    subsamplingRate=0.8,
    seed=42
)


# 6. Train the model
print("\n========== RANDOM FOREST TRAINING ==========")

start_time = time.perf_counter()

rf_model = rf.fit(train_df)

training_time = time.perf_counter() - start_time

print(f"Training time: {training_time:.2f} seconds")
print("Number of trees:", rf_model.getNumTrees)
print("Maximum tree depth:", rf_model.getMaxDepth())

# Save the trained Random Forest model
model_path = Path("models/random_forest_v1").resolve()

rf_model.write().overwrite().save(str(model_path))

print(f"Random Forest model saved to: {model_path}")

# 7. Extract feature importance
feature_importances = rf_model.featureImportances

if len(feature_names) != feature_importances.size:
    raise ValueError(
        "Feature names and importance scores do not match!"
    )

importance_data = list(zip(
    feature_names,
    feature_importances.toArray()
))

importance_data.sort(
    key=lambda item: item[1],
    reverse=True
)

print("\n========== TOP 10 FEATURE IMPORTANCE ==========")

for rank, (name, importance) in enumerate(
    importance_data[:10], start=1
):
    print(f"{rank:2}. {name:<35} {importance:.6f}")


# 8. Generate predictions
predictions = (
    rf_model.transform(test_df)
    .select("target", "prediction", "probability", "rawPrediction")
    .persist(StorageLevel.DISK_ONLY)
)

# Materialize predictions once
predictions.count()

print("\n========== MODEL PREDICTIONS ==========")

predictions.select(
    "target", "prediction", "probability"
).show(10, truncate=False)


# 9. Confusion matrix
print("\n========== CONFUSION MATRIX ==========")

confusion_matrix = (
    predictions
    .groupBy("target", "prediction")
    .count()
    .orderBy("target", "prediction")
)

confusion_matrix.show()


# 10. Calculate evaluation metrics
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
accuracy = (TP + TN) / (TP + TN + FP + FN)

f1 = (
    2 * precision * recall / (precision + recall)
    if precision + recall else 0
)


# 11. ROC-AUC and PR-AUC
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


# 12. Display results
print("\n========== RANDOM FOREST RESULTS ==========")

print(f"True Positives:  {TP:,}")
print(f"False Positives: {FP:,}")
print(f"True Negatives:  {TN:,}")
print(f"False Negatives: {FN:,}")

print(f"\nAccuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-score:  {f1:.4f}")
print(f"ROC-AUC:   {roc_auc:.4f}")
print(f"PR-AUC:    {pr_auc:.4f}")

metrics_path = Path("reports/dashboard_data/random_forest_metrics.csv")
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
        "Model": "Random Forest",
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


# 13. Clean up
predictions.unpersist()
spark.stop()
