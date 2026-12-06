
from pyspark.sql import SparkSession
from collections import Counter

# 1. Create Spark session
spark = (
    SparkSession.builder
    .master("local[2]")
    .appName("NetGuard-BD-Dataset-Inspection")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

# 2. Dataset location
file_path = (
    r"C:\Users\rayen\Downloads\Compressed"
    r"\MachineLearningCVE\Friday-WorkingHours-Morning.pcap_ISCX.csv"
)

# 3. Read CSV with Spark
df = (
    spark.read
    .option("header", "true")
    .option("inferSchema", "false")
    .option("ignoreLeadingWhiteSpace", "true")
    .option("ignoreTrailingWhiteSpace", "true")
    .csv(file_path)
)

# 4. Display dataset structure
print("\n========== DATASET SCHEMA ==========")
df.printSchema()

# 5. Inspect column names
print("\n========== COLUMN INSPECTION ==========")
print("Number of columns:", len(df.columns))

duplicates = [
    name for name, count in Counter(df.columns).items()
    if count > 1
]
print("Duplicate column names:", duplicates)

# 6. Display sample records
print("\n========== FIRST 5 RECORDS ==========")
df.show(5, truncate=False)

# 7. Analyze traffic labels
print("\n========== LABEL DISTRIBUTION ==========")
df.groupBy("Label").count().orderBy(
    "count", ascending=False
).show(30, truncate=False)

# 8. Stop Spark
spark.stop()
