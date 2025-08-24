# Databricks notebook source
import pandas as pd, pyspark.sql.functions as F

# COMMAND ----------

# prepare dataset from telemetry, artifically obfuscated commands, and TPs
df_telemetry = spark.table("LOLBIN_DATE").select("date", "executed_binary", "command")
df_telemetry = df_telemetry.filter(F.col("date") == "DATE").drop_duplicates()
df_telemetry = df_telemetry.withColumn("label", F.lit(0))

# get the artifically obfuscated
df_artificially_obfuscated = spark.table("ARTIFICIALLy_OBFUSCATED_COMMANDS_TABLE").select("command", "technique", "executed_binary").drop_duplicates()
df_artificially_obfuscated = df_artificially_obfuscated.withColumn("label", F.lit(1)).toPandas()

# get TPs
df_tps = spark.table("REAL_TELEMETRY_SAMPLES").select("command", "technique").drop_duplicates()
df_tps = df_tps.withColumn("label", F.lit(1)).toPandas()
df_tps["executed_binary"] = "unkown"

df_obfuscated = pd.concat([df_artificially_obfuscated, df_tps], axis=0)[["command", "label", "executed_binary", "technique"]]

# COMMAND ----------

# define constants for creating the dataset
CLASS_IMBALANCE = 10

# get counts of commands at hand
artifically_obfuscated_interpreters_counts = df_artificially_obfuscated.groupby("executed_binary").size()

# sample CLASS_IMBALANCE commands for each obfuscated one per interpreter type (powershell and cmd) 
df_benign_powershell = df_telemetry.filter(F.col("executed_binary") == "powershell").toPandas().sample(n=CLASS_IMBALANCE*artifically_obfuscated_interpreters_counts["powershell"])
df_benign_cmd = df_telemetry.filter(F.col("executed_binary") == "cmd").toPandas().sample(n=CLASS_IMBALANCE*artifically_obfuscated_interpreters_counts["cmd"])

# sample CLASS_IMBALANCE/2 command from rundll/msiexec/explorer for each TP (approximation)
df_benign_other_all = df_telemetry.filter(F.col("executed_binary").isin([ "msiexec", "rundll", "rundll32", "explorer"])).toPandas()
other_telemetries_binaries_count = df_benign_other_all.groupby("executed_binary").size()

# sample according to distributions
df_benign_msiexec = df_benign_other_all[df_benign_other_all["executed_binary"]=="msiexec"].sample(n=CLASS_IMBALANCE*len(df_tps))
df_benign_rundll = df_benign_other_all[df_benign_other_all["executed_binary"].isin(["rundll", "rundll32"])].sample(n=CLASS_IMBALANCE*len(df_tps))
df_benign_explorer = df_benign_other_all[df_benign_other_all["executed_binary"]=="explorer"].sample(n=min(CLASS_IMBALANCE*len(df_tps), other_telemetries_binaries_count["explorer"]))

df_benign = pd.concat([df_benign_powershell, df_benign_cmd, df_benign_msiexec, df_benign_rundll, df_benign_explorer], axis=0)[["command", "label", "executed_binary"]]
df_benign["technique"] = "benign_command"


# COMMAND ----------

# construct the final dataset and save it to catalog
df = pd.concat([df_benign, df_obfuscated], axis=0)
spark.createDataFrame(df).write.format("delta").mode("overwrite").saveAsTable("FINETUNING_DATASET_TABLE")
