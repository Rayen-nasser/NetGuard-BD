
import csv
from pathlib import Path
from collections import Counter

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

# 1. Dataset location
DATA_FOLDER = Path(
    r"C:\Users\rayen\Downloads\Compressed\MachineLearningCVE"
)

# 2. Find all CSV files
files = sorted(DATA_FOLDER.glob("*.csv"))

if len(files) != 8:
    raise ValueError(
        f"Expected 8 CSV files, found {len(files)}"
    )

print(f"Found {len(files)} CSV files.")

# 3. Read the reference header
with files[0].open(
    "r", encoding="utf-8-sig", newline=""
) as f:
    original_header = next(csv.reader(f))

# Remove surrounding spaces
clean_header = [name.strip() for name in original_header]

# Make duplicate names unique while preserving column order
counts = Counter()
unique_header = []

for name in clean_header:
    counts[name] += 1

    if counts[name] == 1:
        unique_header.append(name)
    else:
        unique_header.append(f"{name}_{counts[name]}")

print(f"Original columns: {len(original_header)}")
print(f"Unique column names: {len(set(unique_header))}")

# 4. Create Spark session
spark = (
    SparkSession.builder
    .master("local[2]")
    .appName("NetGuard-BD-Full-Ingestion")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

# 5. Load all CSV files
file_paths = [str(file) for file in files]

df = (
    spark.read
    .option("header", "true")
    .option("inferSchema", "false")
    .option("mode", "PERMISSIVE")
    .csv(file_paths)
)

# 6. Rename columns by their position
df = df.toDF(*unique_header)

# 7. Add source filename
df = df.withColumn(
    "source_file",
    F.regexp_extract(
        F.input_file_name(),
        r"([^/]+)$",
        1
    )
)

# 8. Clean label whitespace
df = df.withColumn(
    "Label",
    F.trim(F.col("Label"))
)

# 9. Inspect the unified dataset
print("\n========== UNIFIED DATASET ==========")

print("Number of columns:", len(df.columns))
print("Number of records:", df.count())

print("\n========== SCHEMA ==========")
df.printSchema()

print("\n========== LABEL DISTRIBUTION ==========")
(
    df.groupBy("Label")
    .count()
    .orderBy(F.desc("count"))
    .show(50, truncate=False)
)

print("\n========== RECORDS BY SOURCE FILE ==========")
(
    df.groupBy("source_file")
    .count()
    .orderBy("source_file")
    .show(20, truncate=False)
)

print("\n========== SAMPLE RECORDS ==========")
df.select(
    "Destination Port",
    "Flow Duration",
    "Total Fwd Packets",
    "Label",
    "source_file"
).show(5, truncate=False)

spark.stop()
