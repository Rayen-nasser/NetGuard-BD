
from pathlib import Path

from pyspark.sql import SparkSession


BASE_DIR = Path(__file__).resolve().parents[2]

TEST_PATH = BASE_DIR / "data/processed/ml_test_v1"
OUTPUT_PATH = BASE_DIR / "data/testing/sample_10"


# Start Spark
spark = (
    SparkSession.builder
    .appName("NetGuard-BD-Export-Test-Sample")
    .master("local[2]")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")


# Load the existing test dataset
test_df = spark.read.parquet(str(TEST_PATH))

# Select 5 normal and 5 attack records
normal_samples = (
    test_df.filter("target = 0.0")
    .limit(5)
)

attack_samples = (
    test_df.filter("target = 1.0")
    .limit(5)
)

sample_df = normal_samples.unionByName(attack_samples)

# Remove Spark ML vector columns before CSV export
sample_df = sample_df.drop(
    "features",
    "scaled_features"
)

# Export as one CSV file
(
    sample_df
    .coalesce(1)
    .write
    .mode("overwrite")
    .option("header", True)
    .option("encoding", "UTF-8")
    .csv(str(OUTPUT_PATH))
)

print("10 test records exported successfully!")
print("Output directory:", OUTPUT_PATH)

spark.stop()
