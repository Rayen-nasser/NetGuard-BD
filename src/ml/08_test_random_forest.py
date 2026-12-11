
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml.classification import RandomForestClassificationModel
from pyspark.ml.functions import vector_to_array


# 1. Project paths
BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = BASE_DIR / "models/random_forest_v1"
TEST_PATH = BASE_DIR / "data/processed/ml_test_v1"


# 2. Start Spark
spark = (
    SparkSession.builder
    .appName("NetGuard-BD-Model-Testing")
    .master("local[2]")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")


# 3. Load the saved model
print("\n========== LOADING MODEL ==========")

model = RandomForestClassificationModel.load(str(MODEL_PATH))

print("Random Forest model loaded successfully!")


# 4. Load test dataset
test_df = spark.read.parquet(str(TEST_PATH))


# 5. Select 5 normal and 5 attack records
test_samples = (
    test_df.filter(F.col("target") == 0.0).limit(5)
    .unionByName(
        test_df.filter(F.col("target") == 1.0).limit(5)
    )
)


# 6. Generate predictions
print("\n========== GENERATING PREDICTIONS ==========")

predictions = model.transform(test_samples)


# 7. Interpret results
results = (
    predictions
    .withColumn(
        "actual_label",
        F.when(F.col("target") == 0.0, "Normal")
        .otherwise("Attack")
    )
    .withColumn(
        "predicted_label",
        F.when(F.col("prediction") == 0.0, "Normal")
        .otherwise("Attack")
    )
    .withColumn(
        "attack_probability",
        F.round(vector_to_array("probability")[1] * 100, 2)
    )
    .withColumn(
        "result",
        F.when(
            F.col("target") == F.col("prediction"),
            "Correct"
        ).otherwise("Incorrect")
    )
)


# 8. Display results
results.select(
    "actual_label",
    "predicted_label",
    "attack_probability",
    "result"
).show(10, truncate=False)


print("\nModel testing completed successfully!")

spark.stop()
