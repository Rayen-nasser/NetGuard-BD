
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = (
    SparkSession.builder
    .appName("NetGuard-BD-ML-Data-Inspection")
    .master("local[2]")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

# Load the cleaned Parquet dataset
df = spark.read.parquet(
    "data/processed/cic_ids2017_cleaned_v3"
)

# Create binary target
df = df.withColumn(
    "target",
    F.when(F.trim(F.col("Label")) == "BENIGN", 0.0)
    .otherwise(1.0)
)

# Features used for duplicate inspection
feature_columns = [
    column for column in df.columns
    if column not in ["Label", "target", "source_file"]
]

print("\n1. DATASET OVERVIEW")
print("Total records:", f"{df.count():,}")
print("Feature columns:", len(feature_columns))

# Missing values
print("\n2. MISSING VALUES")

df.select(
    F.count(
        F.when(F.col("Flow Bytes/s").isNull(), 1)
    ).alias("missing_flow_bytes"),
    F.count(
        F.when(F.col("Flow Packets/s").isNull(), 1)
    ).alias("missing_flow_packets")
).show()

# Exact duplicate feature groups
print("\n3. DUPLICATE FEATURE GROUPS")

duplicate_groups = (
    df.groupBy(*feature_columns)
    .count()
    .filter(F.col("count") > 1)
)

print(
    "Number of repeated feature groups:",
    f"{duplicate_groups.count():,}"
)

# Groups with conflicting target values
print("\n4. CONFLICTING LABELS")

conflicting_groups = (
    df.groupBy(*feature_columns)
    .agg(F.countDistinct("target").alias("target_count"))
    .filter(F.col("target_count") > 1)
)

print(
    "Feature groups with conflicting targets:",
    f"{conflicting_groups.count():,}"
)


# 5. Measure the impact of conflicting groups

print("\n5. CONFLICTING GROUP IMPACT")

# Join conflicting feature groups back to the original data
conflicting_records = df.join(
    conflicting_groups.select(*feature_columns),
    on=feature_columns,
    how="inner"
)

print(
    "Records belonging to conflicting groups:",
    f"{conflicting_records.count():,}"
)

print("\nConflicting records by target:")

conflicting_records.groupBy("target") \
    .count() \
    .orderBy("target") \
    .show()

print("\nExample conflicting records:")

conflicting_records.select(
    "Label",
    "target",
    "Flow Duration",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Destination Port"
).show(10, truncate=False)

spark.stop()
