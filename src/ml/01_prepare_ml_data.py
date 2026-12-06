
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

# 1. Create Spark session
spark = (
    SparkSession.builder
    .appName("NetGuard-BD-ML-Preparation")
    .master("local[2]")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

# 2. Load the cleaned Parquet dataset
df = spark.read.parquet(
    "data/processed/cic_ids2017_cleaned_v3"
)

# 3. Create a separate binary target variable
# Use "target", not "label", to preserve the original Label column.

df_ml = df.withColumn(
    "target",
    F.when(
        F.trim(F.col("Label")) == "BENIGN",
        0.0
    ).otherwise(1.0)
)

# 4. Verify original labels and their target values
print("\nTARGET VARIABLE MAPPING")

df_ml.select("Label", "target") \
    .distinct() \
    .orderBy("target", "Label") \
    .show(30, truncate=False)

# 5. Count normal and attack records
print("\nBINARY CLASS DISTRIBUTION")

df_ml.groupBy("target") \
    .count() \
    .orderBy("target") \
    .show()

# 6. Identify numerical input features
numeric_types = ["int", "bigint", "double", "float", "smallint"]

feature_columns = [
    name
    for name, data_type in df.dtypes
    if data_type in numeric_types
]

print("\nFEATURE INFORMATION")
print("Number of numerical features:", len(feature_columns))
print("Features:", feature_columns)

print("\nTotal ML records:", f"{df_ml.count():,}")

spark.stop()
