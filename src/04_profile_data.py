
import csv
from pathlib import Path

from pyspark.sql import SparkSession, functions as F
from pyspark.sql.types import DoubleType, IntegerType, LongType


# Workflow: locate the CSVs, normalize their shared schema, load them into
# Spark, then inspect and clean the duplicated feature before optional reports.

# --------------------------------------------------
# 1. Dataset location
# --------------------------------------------------

DATA_DIR = Path.home() / "datasets" / "MachineLearningCVE"

csv_files = sorted(DATA_DIR.glob("*.csv"))

if not csv_files:
    raise FileNotFoundError("No CSV files found!")


# --------------------------------------------------
# 2. Read and normalize the column names
# --------------------------------------------------

# Read the header directly so Spark's schema uses the dataset's real names.
with open(csv_files[0], "r", encoding="utf-8-sig", newline="") as file:
    original_header = next(csv.reader(file))

cleaned_header = [name.strip() for name in original_header]

# Spark requires unique field names; suffix repeated names so they can be
# referenced individually and compared after the data is loaded.
unique_header = []
used_names = set()

for name in cleaned_header:
    unique_name = name
    suffix = 2

    while unique_name in used_names:
        unique_name = f"{name}_{suffix}"
        suffix += 1

    unique_header.append(unique_name)
    used_names.add(unique_name)


# --------------------------------------------------
# 3. Start Spark
# --------------------------------------------------

spark = (
    SparkSession.builder
    .appName("NetGuard-Data-Quality")
    .master("local[2]")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")


# --------------------------------------------------
# 4. Load and identify the source of each row
# --------------------------------------------------

# Keep values as strings during profiling to avoid schema-inference surprises.
df = (
    spark.read
    .option("header", "true")
    .option("inferSchema", "false")
    .option("mode", "PERMISSIVE")
    .csv([str(file) for file in csv_files])
)

# Retain the originating file as provenance for later duplicate investigations.
df = df.withColumn(
    "source_file",
    F.regexp_extract(F.input_file_name(), r"([^/\\]+)$", 1)
)

# Apply the normalized header from step 2 to the loaded columns.
df = df.toDF(*(unique_header + ["source_file"]))


# Optional diagnostic: compare the duplicated columns before removing one.
# This report is commented out to keep the current run focused on type conversion.
# header_comparison = df.agg(
#     F.count("*").alias("total_records"),
#     F.sum(
#         F.when(
#             F.col("`Fwd Header Length`") != F.col("Fwd Header Length_2"),
#             1
#         ).otherwise(0)
#     ).alias("different_values")
# )
# header_comparison.show()


# --------------------------------------------------
# 6. Remove the redundant feature column
# --------------------------------------------------

# Keep one copy of the feature; enable the comparison above if you need to
# verify the duplicate columns before removing the suffixed copy.
df = df.drop("Fwd Header Length_2")

# Optional diagnostic:
# print("Columns after removing redundant feature:", len(df.columns))


# --------------------------------------------------
# 7. Optional invalid-value investigation
# --------------------------------------------------

# Enable these reports when investigating malformed feature values.
# They are omitted from the active run to focus on type conversion.
# numeric_columns = [
#     column for column in df.columns
#     if column not in ["Label", "source_file"]
# ]
#
# for column in numeric_columns:
#     invalid_count = df.filter(
#         F.col(f"`{column}`").isNotNull() &
#         (
#             F.col(f"`{column}`").isin("Infinity", "-Infinity", "NaN")
#             | ~F.col(f"`{column}`").rlike(
#                 r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$"
#             )
#         )
#     ).count()
#
#     if invalid_count > 0:
#         print(f"{column}: {invalid_count} invalid values")
#
# for column in ["Flow Bytes/s", "Flow Packets/s"]:
#     print(f"\n========== {column} ==========")
#     invalid_values = (
#         df.filter(
#             ~F.col(f"`{column}`").rlike(
#                 r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$"
#             )
#         )
#         .groupBy(column)
#         .count()
#         .orderBy(F.desc("count"))
#     )
#     invalid_values.show(20, truncate=False)

# --------------------------------------------------
# 8. Replace Infinity and NaN with NULL
# --------------------------------------------------

# Replace special values with NULL so they are handled as missing values.
for column in ["Flow Bytes/s", "Flow Packets/s"]:
    df = df.withColumn(
        column,
        F.when(
            F.col(f"`{column}`").isin("Infinity", "-Infinity", "NaN"),
            None
        ).otherwise(F.col(f"`{column}`"))
    )

# Optional verification report for the cleaning step above.
# df.select(
#     F.count("*").alias("total_records"),
#     F.sum(
#         F.when(F.col("`Flow Bytes/s`").isNull(), 1).otherwise(0)
#     ).alias("null_flow_bytes"),
#     F.sum(
#         F.when(F.col("`Flow Packets/s`").isNull(), 1).otherwise(0)
#     ).alias("null_flow_packets"),
#     F.sum(
#         F.when(
#             F.col("`Flow Bytes/s`").isNull() &
#             F.col("`Flow Packets/s`").isNull(),
#             1
#         ).otherwise(0)
#     ).alias("both_null")
# ).show()


# --------------------------------------------------
# 9. Convert feature columns to numerical types
# --------------------------------------------------

# Whole-number features
integer_columns = [
    "Destination Port",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Fwd Packet Length Max",
    "Fwd Packet Length Min",
    "Bwd Packet Length Max",
    "Bwd Packet Length Min",
    "Fwd PSH Flags",
    "Bwd PSH Flags",
    "Fwd URG Flags",
    "Bwd URG Flags",
    "Min Packet Length",
    "Max Packet Length",
    "FIN Flag Count",
    "SYN Flag Count",
    "RST Flag Count",
    "PSH Flag Count",
    "ACK Flag Count",
    "URG Flag Count",
    "CWE Flag Count",
    "ECE Flag Count",
    "Subflow Fwd Packets",
    "Subflow Bwd Packets",
    "Init_Win_bytes_forward",
    "Init_Win_bytes_backward",
    "act_data_pkt_fwd",
    "min_seg_size_forward",
]

# Large whole-number features
long_columns = [
    "Flow Duration",
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    "Fwd Header Length",
    "Bwd Header Length",
    "Fwd IAT Total",
    "Fwd IAT Max",
    "Fwd IAT Min",
    "Bwd IAT Total",
    "Bwd IAT Max",
    "Bwd IAT Min",
    "Subflow Fwd Bytes",
    "Subflow Bwd Bytes",
]

# Convert IntegerType columns
for column in integer_columns:
    df = df.withColumn(
        column,
        F.col(f"`{column}`").cast(IntegerType())
    )

# Convert LongType columns
for column in long_columns:
    df = df.withColumn(
        column,
        F.col(f"`{column}`").cast(LongType())
    )

# Convert all remaining numerical features to DoubleType
excluded_columns = (
    integer_columns + long_columns + ["Label", "source_file"]
)

for column in df.columns:
    if column not in excluded_columns:
        df = df.withColumn(
            column,
            F.col(f"`{column}`").cast(DoubleType())
        )

print("\n========== FINAL DATA SCHEMA ==========")
df.printSchema()

# Identify all numerical columns from the converted schema.
numeric_columns = [
    field.name
    for field in df.schema.fields
    if isinstance(field.dataType, (IntegerType, LongType, DoubleType))
]

# Calculate NULL counts in one Spark aggregation.
null_summary = df.agg(
    *[
        F.sum(
            F.when(F.col(f"`{column}`").isNull(), 1).otherwise(0)
        ).alias(f"n{i}")
        for i, column in enumerate(numeric_columns)
    ]
).first()

print("\n========== NUMERIC NULL VALIDATION ==========")

for i, column in enumerate(numeric_columns):
    null_count = null_summary[f"n{i}"]

    if null_count > 0:
        print(f"{column}: {null_count} NULL values")

print(f"\nTotal records: {df.count():,}")
print(f"Numerical columns checked: {len(numeric_columns)}")


# --------------------------------------------------
# The reports below use the cleaned df. Sections 11 and 12 depend on total_rows
# from section 10, so keep the summary before those reports.
# The additional label-level breakdowns in section 13 can be enabled as needed.
# --------------------------------------------------

# --------------------------------------------------
# 10. Dataset summary
# --------------------------------------------------

# # Get row and column counts as a baseline for the quality reports below.
# print("\n========== DATASET INFORMATION ==========")
# total_rows = df.count()

# print("Number of files:", len(csv_files))
# print("Number of records:", total_rows)
# print("Number of columns:", len(df.columns))
# print("Last column:", df.columns[-1])

# assert len(df.columns) == 80
# assert df.columns[-1] == "source_file"


# # --------------------------------------------------
# # 11. Count missing values
# # --------------------------------------------------

# # Find null or blank cells in each column to assess data completeness.
# missing_expressions = []

# for column in df.columns:

#     missing_condition = (
#         F.col(f"`{column}`").isNull()
#         | (F.trim(F.col(f"`{column}`")) == "")
#     )

#     missing_expressions.append(
#         F.sum(
#             F.when(missing_condition, 1).otherwise(0)
#         ).alias(column)
#     )

# missing_results = df.agg(*missing_expressions).first().asDict()

# # print("\n========== MISSING VALUES REPORT ==========")

# found_missing = False

# for column, count in missing_results.items():

#     if count > 0:
#         found_missing = True
#         percentage = (count / total_rows) * 100

#         print(
#             f"{column}: {count} missing "
#             f"({percentage:.2f}%)"
#         )

# if not found_missing:
#     print("No NULL or empty values detected.")


# # --------------------------------------------------
# # 12. Count exact duplicate records
# # --------------------------------------------------

# # Measure repeated full rows and their proportion of the dataset.
# print("\n========== DUPLICATE RECORDS REPORT ==========")

# unique_rows = df.dropDuplicates().count()

# duplicate_rows = total_rows - unique_rows

# duplicate_percentage = (
#     duplicate_rows / total_rows
# ) * 100

# print("Total records:", total_rows)
# print("Unique records:", unique_rows)
# print("Duplicate records:", duplicate_rows)
# print(f"Duplicate percentage: {duplicate_percentage:.4f}%")


# # --------------------------------------------------
# # 13. Investigate duplicate groups and labels
# # --------------------------------------------------

# # Explore duplicate copies by label and detect identical features assigned
# # conflicting labels, which can affect downstream model training.
# print("\n========== DUPLICATE GROUP INVESTIGATION ==========")

# # Exclude source_file because identical records from different files are still
# # duplicates based on their dataset content.
# original_columns = [
#     c for c in df.columns if c != "source_file"
# ]

# label_column = "Label"

# # A. Group identical records to measure repeated copies.
# duplicate_groups = (
#     df.select(*original_columns)
#     .groupBy(*original_columns)
#     .count()
#     .filter(F.col("count") > 1)
# )

# duplicate_summary = duplicate_groups.agg(
#     F.count("*").alias("duplicate_groups"),
#     F.sum(F.col("count") - 1).alias("duplicate_copies"),
#     F.sum("count").alias("records_in_duplicate_groups")
# ).first()

# print("\nA. Exact duplicate groups")
# print("Number of duplicate groups:", duplicate_summary["duplicate_groups"])
# print("Duplicate copies:", duplicate_summary["duplicate_copies"])
# print("Records belonging to duplicate groups:",
#       duplicate_summary["records_in_duplicate_groups"])


# B. Attribute duplicate copies to their label.
# print("\nB. Duplicate copies by label")

# duplicates_by_label = (
#     duplicate_groups
#     .groupBy(label_column)
#     .agg(
#         F.sum(F.col("count") - 1).alias("duplicate_copies")
#     )
#     .orderBy(F.desc("duplicate_copies"))
# )

# duplicates_by_label.show(20, truncate=False)


# C. Identify feature-identical records that have conflicting labels.
# print("\nC. Identical features with conflicting labels")

# feature_columns = [
#     c for c in original_columns if c != label_column
# ]

# conflicting_groups = (
#     df.groupBy(*feature_columns)
#     .agg(
#         F.countDistinct(label_column).alias("number_of_labels"),
#         F.collect_set(label_column).alias("labels"),
#         F.count("*").alias("record_count")
#     )
#     .filter(F.col("number_of_labels") > 1)
# )

# conflict_summary = conflicting_groups.agg(
#     F.count("*").alias("conflicting_groups"),
#     F.sum("record_count").alias("records_in_conflicting_groups")
# ).first()

# print("Conflicting feature groups:",
#       conflict_summary["conflicting_groups"])

# print("Records in conflicting groups:",
#       conflict_summary["records_in_conflicting_groups"])

# print("\nExamples of conflicting labels:")
# conflicting_groups.show(10, truncate=False)

# Optionally check whether conflicting labels occur within one file or across
# different files; Label and source_file are excluded from the feature key.
# feature_columns = [
#     c for c in df.columns
#     if c not in ["Label", "source_file"]
# ]

# conflicting_groups = (
#     df.groupBy(*feature_columns)
#     .agg(
#         F.countDistinct("Label").alias("number_of_labels"),
#         F.collect_set("Label").alias("labels"),
#         F.count("*").alias("record_count"),
#         F.countDistinct("source_file").alias("number_of_files"),
#         F.collect_set("source_file").alias("source_files")
#     )
#     .filter(F.col("number_of_labels") > 1)
# )

# Classify each conflicting group by whether it spans multiple source files.
# conflict_origins = (
#     conflicting_groups
#     .withColumn(
#         "origin",
#         F.when(
#             F.col("number_of_files") == 1,
#             "Same CSV file"
#         ).otherwise("Different CSV files")
#     )
#     .groupBy("origin")
#     .agg(
#         F.count("*").alias("conflicting_groups"),
#         F.sum("record_count").alias("records")
#     )
# )

# conflict_origins.show(truncate=False)

# print("\n========== ANALYSIS COMPLETED ==========")

# ==========================================
# SAVE CLEANED DATASET AS PARQUET
# ==========================================

print("\n========== SAVING CLEANED DATASET ==========")

# Workaround for Windows Hadoop file-commit issue
hadoop_conf = spark.sparkContext._jsc.hadoopConfiguration()

hadoop_conf.set(
    "mapreduce.fileoutputcommitter.algorithm.version",
    "2"
)

# Save the cleaned dataset inside the Linux filesystem
output_path = str(
    Path("data/processed/cic_ids2017_cleaned_v3").resolve()
)

df.write \
    .mode("overwrite") \
    .parquet(output_path)

print(f"Dataset saved successfully: {output_path}")

# ==========================================
# VERIFY SAVED DATASET
# ==========================================

print("\n========== VERIFYING PARQUET DATASET ==========")

df_parquet = spark.read.parquet(output_path)

print(f"Original records: {df.count():,}")
print(f"Saved records:    {df_parquet.count():,}")

print("\nSaved schema:")
df_parquet.printSchema()

spark.stop()
