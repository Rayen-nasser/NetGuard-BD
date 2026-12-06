
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

# =====================================
# SPARK INITIALIZATION
# =====================================

spark = (
    SparkSession.builder
    .appName("NetGuard-BD-Dashboard-Export")
    .master("local[2]")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

# Load cleaned dataset
input_path = Path(
    "data/processed/cic_ids2017_cleaned_v3"
).resolve()

df = spark.read.parquet(str(input_path))

# Output directory
output_dir = Path("reports/dashboard_data")
output_dir.mkdir(parents=True, exist_ok=True)


# =====================================
# 1. TRAFFIC DISTRIBUTION
# =====================================

traffic_distribution = (
    df.withColumn(
        "Traffic Type",
        F.when(
            F.trim(F.col("Label")) == "BENIGN",
            "Normal"
        ).otherwise("Attack")
    )
    .groupBy("Traffic Type")
    .count()
    .withColumnRenamed("count", "Number of Flows")
)

traffic_distribution.toPandas().to_csv(
    output_dir / "traffic_distribution.csv",
    index=False
)


# =====================================
# 2. ATTACK CATEGORIES
# =====================================

attack_categories = (
    df.filter(F.trim(F.col("Label")) != "BENIGN")
    .groupBy("Label")
    .count()
    .withColumnRenamed("Label", "Attack Type")
    .withColumnRenamed("count", "Number of Flows")
    .orderBy(F.desc("Number of Flows"))
)

attack_categories.toPandas().to_csv(
    output_dir / "attack_categories.csv",
    index=False
)


# =====================================
# VERIFICATION
# =====================================

print("\nDashboard data exported successfully!")

print("\nTraffic distribution:")
traffic_distribution.show()

print("\nAttack categories:")
attack_categories.show(20, truncate=False)

print(f"\nOutput directory: {output_dir.resolve()}")

spark.stop()
