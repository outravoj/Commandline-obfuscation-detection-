# Databricks notebook source
import json
import pyspark.sql.functions as F
from datetime import datetime, timedelta


# COMMAND ----------

# get the ingest parameters from json file
with open("ingest_parameters.json", "r") as fp:
    ingest_parameters = json.load(fp)

regexes_to_replace = ingest_parameters["regexes_to_apply"]
lolbins = ingest_parameters["lolbins"]

# COMMAND ----------

date = dbutils.widgets.get("date")
if not date:
    date = (datetime.today()-timedelta(days=1)).strftime('%Y%m%d')

df = spark.read.format("json").load(f"DATABASE_PATH/{date}-*/").dropna(subset=["cmdline", "path"])
df = df.withColumn("date", F.lit(date))  # so the data can be partitioned

# filter LOLbin data
df = df.withColumn("split_path", F.split(F.lower("path"), "/"))
df = df.withColumn("executed_binary", F.element_at("split_path", -1))

# remove the trailing ".exe" where present and filter lolbins
df = df.withColumn("executed_binary", F.regexp_replace("executed_binary", replacement="", pattern="\\.exe$"))
df = df.filter(F.col("executed_binary").isin(lolbins))

df = df.withColumn("argv", F.col("cmdline"))
df = df.withColumn("argv_cleaned", F.col("argv"))
for (regex, replacement) in regexes_to_replace:
    df = df.withColumn("argv_cleaned", F.regexp_replace("argv_cleaned", replacement=replacement, pattern=regex))

# gather for further reporting of hits
df = df.withColumn("occurrence", F.struct("bg", "uu", "ts", "custom_id"))

# deduplicate columns
df_grouped = df.groupby("date", "executed_binary", "argv", "argv_cleaned").agg(F.count(F.lit(1)).alias("occurrence_count"),
                                                                F.collect_set("occurrence").alias("occurrences"))
df_grouped.select("date", "executed_binary", "argv", "argv_cleaned", "occurrences", "occurrence_count").write.mode("append").format("delta").partitionBy('date').saveAsTable("LOLBIN_DATA_TABLE")
