import os
import sys
import ctypes
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, avg, sum, desc

def get_short_path_name(long_name):
    try:
        buffer = ctypes.create_unicode_buffer(256)
        ctypes.windll.kernel32.GetShortPathNameW(long_name, buffer, 256)
        return buffer.value
    except:
        return long_name

short_python_path = get_short_path_name(sys.executable)
os.environ["PYSPARK_PYTHON"] = short_python_path
os.environ["PYSPARK_DRIVER_PYTHON"] = short_python_path

java_home = os.environ.get("JAVA_HOME")
if java_home:
    os.environ["JAVA_HOME"] = get_short_path_name(java_home)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Set HADOOP_HOME for Windows to resolve winutils.exe error
hadoop_home = os.path.join(SCRIPT_DIR, 'hadoop')
os.environ["HADOOP_HOME"] = hadoop_home
os.environ["PATH"] += os.pathsep + os.path.join(hadoop_home, 'bin')

# ==========================================
# Configuration Definitions
# ==========================================
DATASET_PATH = os.path.join(SCRIPT_DIR, "titanic.csv") # Adjusted to match the dataset from image
OUTPUT_FOLDER = os.path.join(SCRIPT_DIR, "output_results")
SPARK_APP_NAME = "BigDataAnalyticsProject"
SPARK_PARTITIONS = "200"
REPARTITION_COUNT = 10

# ==========================================
# Utility Functions
# ==========================================
def basic_info(df):
    print("Total Rows:", df.count())
    print("Total Columns:", len(df.columns))
    print("Columns:", df.columns)
    df.printSchema()

def clean_dataset(df):
    before = df.count()
    df_clean = df.dropna().dropDuplicates()
    after = df_clean.count()
    print("Rows before cleaning:", before)
    print("Rows after cleaning:", after)
    print("Removed rows:", before - after)
    return df_clean

def get_numeric_columns(df):
    numeric_types = ["int", "double", "float", "bigint", "smallint"]
    return [c for c, t in df.dtypes if t in numeric_types]

def get_categorical_columns(df):
    return [c for c, t in df.dtypes if t == "string"]

# ==========================================
# Analysis Job Functions
# ==========================================
def show_statistics(df):
    df.describe().show()

def top_frequent_values(df, column_name, limit=10):
    df.groupBy(column_name).count().orderBy(desc("count")).show(limit)

def correlation_analysis(df, numeric_cols):
    if len(numeric_cols) < 2:
        print("Not enough numeric columns for correlation analysis.")
        return
    col1 = numeric_cols[0]
    col2 = numeric_cols[1]
    corr_val = df.stat.corr(col1, col2)
    print(f"Correlation between {col1} and {col2}: {corr_val}")

def groupby_analysis(df, categorical_cols):
    if len(categorical_cols) == 0:
        print("No categorical columns found.")
        return
    for c in categorical_cols[:3]:
        df.groupBy(c).count().orderBy(desc("count")).show(10)

def numeric_aggregation(df, numeric_cols):
    if len(numeric_cols) == 0:
        print("No numeric columns found.")
        return
    for c in numeric_cols[:3]:
        df.select(
            avg(col(c)).alias(f"avg_{c}"),
            sum(col(c)).alias(f"sum_{c}")
        ).show()

def scalability_test(df, repartition_count=10):
    df_repartitioned = df.repartition(repartition_count)
    print("Original partitions:", df.rdd.getNumPartitions())
    print("New partitions:", df_repartitioned.rdd.getNumPartitions())
    print("Row count:", df_repartitioned.count())

# ==========================================
# Main Application Flow
# ==========================================
def main():
    # -----------------------------
    # Create Spark Session
    # -----------------------------
    spark = SparkSession.builder \
        .appName(SPARK_APP_NAME) \
        .config("spark.sql.shuffle.partitions", SPARK_PARTITIONS) \
        .getOrCreate()

    print("\n====================================")
    print(" BIG DATA ANALYTICS USING PYSPARK")
    print("====================================\n")
    print("Spark Version:", spark.version)

    # -----------------------------
    # Load Dataset
    # -----------------------------
    print("\n========== LOADING DATASET ==========")
    
    # Optional logic to check if multiple CSV files exist and load them instead
    # e.g., if you want to load train/test splits. We focus on one primary dataset for now.
    target_csv = DATASET_PATH
    fallback_csv = os.path.join(SCRIPT_DIR, "dataset.csv")
    if not os.path.exists(target_csv) and os.path.exists(fallback_csv):
       target_csv = fallback_csv
       
    df = spark.read.csv(target_csv, header=True, inferSchema=True)

    # -----------------------------
    # Basic Info
    # -----------------------------
    basic_info(df)

    # -----------------------------
    # Cleaning
    # -----------------------------
    df_clean = clean_dataset(df)

    # -----------------------------
    # Get column types
    # -----------------------------
    numeric_cols = get_numeric_columns(df_clean)
    categorical_cols = get_categorical_columns(df_clean)

    print("\nNumeric Columns:", numeric_cols)
    print("Categorical Columns:", categorical_cols)

    # -----------------------------
    # Analytics
    # -----------------------------
    show_statistics(df_clean)

    if len(df_clean.columns) > 0:
        top_frequent_values(df_clean, df_clean.columns[0])

    correlation_analysis(df_clean, numeric_cols)
    groupby_analysis(df_clean, categorical_cols)
    numeric_aggregation(df_clean, numeric_cols)
    scalability_test(df_clean, REPARTITION_COUNT)

    # -----------------------------
    # Save Output
    # -----------------------------
    print("\n========== SAVING OUTPUT ==========")
    df_clean.write.mode("overwrite").parquet(OUTPUT_FOLDER)
    print("Processed dataset saved successfully in:", OUTPUT_FOLDER)

    spark.stop()
    print("\nSpark session stopped successfully.")

if __name__ == "__main__":
    main()