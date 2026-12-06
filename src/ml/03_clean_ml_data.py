
from pathlib import Path
from functools import reduce

from pyspark.sql import SparkSession
from pyspark.sql import functions as F


# 1. Initialize Spark
spark = (
    SparkSession.builder
    .appName("NetGuard-BD-ML-Cleaning")
    .master("local[2]")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")


# 2. Load the processed dataset
input_path = (
    Path("data/processed/cic_ids2017_cleaned_v3").resolve()
)

df = spark.read.parquet(str(input_path))


# 3. Create the binary target
df = df.withColumn(
    "target",
    F.when(F.trim(F.col("Label")) == "BENIGN", 0.0)
    .otherwise(1.0)
)


# 4. Identify numerical feature columns
feature_columns = [
    field.name
    for field in df.schema.fields
    if field.dataType.typeName() in [
        "integer", "long", "double", "float"
    ]
    and field.name != "target"
]


# 5. Identify conflicting feature groups
conflicting_groups = (
    df.groupBy(*feature_columns)
    .agg(
        F.countDistinct("target").alias("target_count")
    )
    .filter(F.col("target_count") > 1)
)

number_of_conflicting_groups = conflicting_groups.count()

# eqNullSafe also handles NULL feature values correctly.
conditions = [
    F.col(f"d.`{column}`").eqNullSafe(
        F.col(f"c.`{column}`")
    )
    for column in feature_columns
]

join_condition = reduce(
    lambda condition_a, condition_b:
        condition_a & condition_b,
    conditions
)

# Compare normal join with NULL-safe join

conflict_features = conflicting_groups.select(*feature_columns)

normal_matches = df.join(
    conflict_features,
    on=feature_columns,
    how="inner"
)

null_safe_matches = (
    df.alias("d")
    .join(
        conflict_features.alias("c"),
        on=join_condition,
        how="inner"
    )
)

print("\n========== JOIN COMPARISON ==========")
normal_count = normal_matches.count()
null_safe_count = null_safe_matches.count()

print("Normal join:", normal_count)
print("NULL-safe join:", null_safe_count)
print(
    "Difference:",
    null_safe_count - normal_count
)


# 6. Remove all records belonging to conflicting groups
clean_df = (
    df.alias("d")
    .join(
        conflicting_groups.select(*feature_columns).alias("c"),
        on=join_condition,
        how="left_anti"
    )
)


# 7. Display cleaning results
original_count = df.count()
clean_count = clean_df.count()

print("\n========== ML DATA CLEANING ==========")
print(f"Original records:       {original_count:,}")
print(f"Conflicting groups:     {number_of_conflicting_groups:,}")
print(f"Removed records:        {original_count - clean_count:,}")
print(f"Remaining records:      {clean_count:,}")

print("\nBinary class distribution:")
clean_df.groupBy("target").count().orderBy("target").show()


# 8. Save the cleaned dataset
output_path = (
    Path("data/processed/ml_dataset_v1").resolve()
)

clean_df.write.mode("overwrite").parquet(str(output_path))

print(f"Clean dataset saved at: {output_path}")

spark.stop()
