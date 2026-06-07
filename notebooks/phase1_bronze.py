from pyspark.sql import SparkSession
from pyspark.sql.functions import current_timestamp
import os

# ─── Spark Session with Delta Lake ───────────────────────────────────────────
spark = SparkSession.builder \
    .appName("RetailPricing_Bronze") \
    .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension") \
    .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog") \
    .config("spark.jars.packages", "io.delta:delta-spark_2.12:3.2.0") \
    .config("spark.driver.memory", "2g") \
    .master("local[*]") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")
print("✅ Spark Session started!")

# ─── Paths ───────────────────────────────────────────────────────────────────
RAW_PATH    = "data/raw/retail_transactions.csv"
BRONZE_PATH = "data/bronze/retail_transactions"

# ─── Step 1: Read CSV ─────────────────────────────────────────────────────────
print("\n📥 Reading raw CSV...")
df_raw = spark.read \
    .option("header", "true") \
    .option("inferSchema", "true") \
    .csv(RAW_PATH)

print(f"✅ Total rows loaded: {df_raw.count():,}")

# ─── Step 2: Explore Data ────────────────────────────────────────────────────
print("\n📊 Schema:")
df_raw.printSchema()

print("\n📊 Sample rows:")
df_raw.show(5, truncate=False)

print("\n📊 Basic stats:")
df_raw.select("price", "quantity", "age").describe().show()

# ─── Step 3: Add ingestion timestamp ─────────────────────────────────────────
print("\n⚙️  Adding ingestion timestamp...")
df_bronze = df_raw.withColumn("ingested_at", current_timestamp())

# ─── Step 4: Write to Bronze Delta Table ─────────────────────────────────────
print(f"\n💾 Writing Bronze Delta table to: {BRONZE_PATH}")
df_bronze.write \
    .format("delta") \
    .mode("overwrite") \
    .save(BRONZE_PATH)

print("✅ Bronze Delta table written successfully!")

# ─── Step 5: Verify ──────────────────────────────────────────────────────────
print("\n🔍 Verifying Bronze table...")
df_verify = spark.read.format("delta").load(BRONZE_PATH)
print(f"✅ Bronze table row count: {df_verify.count():,}")
print("\n📊 Bronze table schema:")
df_verify.printSchema()

print("\n🎉 Phase 1 Complete — Bronze layer ready!")
spark.stop()