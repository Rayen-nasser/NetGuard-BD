
from pathlib import Path

from pyspark.ml.feature import (
    Imputer,
    VectorAssembler,
    StandardScaler
)
from pyspark.sql import SparkSession
from pyspark.sql import functions as F


# 1. Initialize Spark
spark = (
    SparkSession.builder
    .appName("NetGuard-BD-Train-Test-Split")
    .master("local[2]")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

# 2. Load the cleaned dataset
input_path = Path("data/processed/ml_dataset_v1").resolve()

df = spark.read.parquet(str(input_path))

print("\n========== DATASET INFORMATION ==========")
print(f"Dataset path: {input_path}")
print(f"Total records: {df.count():,}")

print("\nDataset schema:")
df.printSchema()

# 3. Identify feature columns
feature_columns = [
    field.name
    for field in df.schema.fields
    if field.dataType.typeName() in ["integer", "long", "double", "float"]
    and field.name != "target"
]

target_column = "target"

print("\n========== FEATURE INFORMATION ==========")
print(f"Number of features: {len(feature_columns)}")
print(f"Target column: {target_column}")

print("\nFeature columns:")
for column in feature_columns:
    print(column)


# 4. Create a unique identifier for each feature group
feature_struct = F.struct(
    *[F.col(f"`{column}`") for column in feature_columns]
)

df = df.withColumn(
    "feature_group_id",
    F.sha2(F.to_json(feature_struct), 256)
)

print("\n========== FEATURE GROUP INFORMATION ==========")

df.select(
    "feature_group_id",
    "target"
).show(10, truncate=False)

# ==========================================
# STEP 5: GROUP-AWARE TRAIN/TEST SPLIT
# ==========================================

df = df.withColumn(
    "split_bucket",
    F.pmod(
        F.xxhash64("feature_group_id"),
        F.lit(10)
    )
)

train_df = df.filter(F.col("split_bucket") < 8)
test_df = df.filter(F.col("split_bucket") >= 8)

print("\n========== TRAIN / TEST SPLIT ==========")

print(f"Training records: {train_df.count():,}")
print(f"Testing records:  {test_df.count():,}")

# ==========================================
# STEP 6: VERIFY GROUP SEPARATION
# ==========================================

train_groups = train_df.select("feature_group_id").distinct()

test_groups = test_df.select("feature_group_id").distinct()

overlap_count = (
    train_groups
    .join(test_groups, on="feature_group_id", how="inner")
    .count()
)

print("\n========== GROUP LEAKAGE VERIFICATION ==========")
print(f"Feature groups present in both datasets: {overlap_count}")

if overlap_count == 0:
    print("SUCCESS: No feature group leakage detected.")
else:
    print("WARNING: Some feature groups exist in both datasets!")

# ==========================================
# STEP 7: HANDLE MISSING VALUES
# ==========================================

missing_columns = [
    "Flow Bytes/s",
    "Flow Packets/s"
]

imputer = Imputer(
    inputCols=missing_columns,
    outputCols=[
        "Flow Bytes/s_imputed",
        "Flow Packets/s_imputed"
    ],
    strategy="mean"
)

imputer_model = imputer.fit(train_df)

train_df = imputer_model.transform(train_df)
test_df = imputer_model.transform(test_df)

print("\n========== MISSING VALUE IMPUTATION ==========")

print("Learned imputation values:")
for column, value in zip(
    missing_columns,
    imputer_model.surrogateDF.collect()[0]
):
    print(f"{column}: {value}")

# ==========================================
# STEP 8: VERIFY IMPUTATION
# ==========================================

imputed_columns = [
    "Flow Bytes/s_imputed",
    "Flow Packets/s_imputed"
]

print("\n========== IMPUTATION VERIFICATION ==========")

for column in imputed_columns:
    missing_count = train_df.filter(
        F.col(f"`{column}`").isNull()
    ).count()

    print(f"{column}: {missing_count} missing values in training")
# ==========================================
# STEP 9: PREPARE FEATURE COLUMNS
# ==========================================

feature_columns = [
    column for column in feature_columns
    if column not in missing_columns
]

feature_columns.extend([
    "Flow Bytes/s_imputed",
    "Flow Packets/s_imputed"
])

print("\n========== FINAL FEATURE INFORMATION ==========")
print(f"Number of features: {len(feature_columns)}")

# ==========================================
# STEP 10: VECTOR ASSEMBLER
# ==========================================

assembler = VectorAssembler(
    inputCols=feature_columns,
    outputCol="features"
)

train_df = assembler.transform(train_df)
test_df = assembler.transform(test_df)

print("\n========== FEATURE VECTOR ==========")

train_df.select("features", "target").show(5, truncate=False)

# ==========================================
# STEP 6: FEATURE STANDARDIZATION
# ==========================================

scaler = StandardScaler(
    inputCol="features",
    outputCol="scaled_features",
    withStd=True,
    withMean=False
)

# Learn scaling statistics from training data ONLY
scaler_model = scaler.fit(train_df)

# Apply the same scaler to both datasets
train_df = scaler_model.transform(train_df)
test_df = scaler_model.transform(test_df)

print("\n========== FEATURE STANDARDIZATION ==========")

print("Original features:")
train_df.select("features").show(2, truncate=False)

print("Scaled features:")
train_df.select("scaled_features").show(2, truncate=False)

print("Number of features:", len(feature_columns))
# ==========================================
# STEP 7: SAVE PREPARED DATASETS
# ==========================================

train_output = Path("data/processed/ml_train_v1").resolve()
test_output = Path("data/processed/ml_test_v1").resolve()

train_df.write.mode("overwrite").parquet(str(train_output))
test_df.write.mode("overwrite").parquet(str(test_output))

print("\n========== SAVED DATASETS ==========")
print(f"Training data: {train_output}")
print(f"Testing data:  {test_output}")

# Verify class distribution
for name, dataset in [
    ("TRAINING", train_df),
    ("TESTING", test_df)
]:
    total = dataset.count()

    print(f"\n{name} CLASS DISTRIBUTION")

    (
        dataset.groupBy("target")
        .count()
        .withColumn(
            "percentage",
            F.round(F.col("count") / total * 100, 2)
        )
        .orderBy("target")
        .show()
    )