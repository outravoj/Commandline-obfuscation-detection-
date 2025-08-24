# Databricks notebook source
# MAGIC %md
# MAGIC ## Export commands for artificial obfuscation
# MAGIC Very commonly, the first part of the logged query is the interepreter or path to the interepreter, e.g. powershell/cmd/C:....\powershell.exe. This part is usually not obfuscated, therefore I extract it into seperate column before obfuscation for both cmd and powershell.

# COMMAND ----------
import pyspark.sql.functions as F

df = spark.table("LOLBIN_DATA_TABLE").filter(F.col("date") ==  "")

# COMMAND ----------

command_interpreter = "cmd"

df_filtered  = df.filter(F.col("executed_binary") == command_interpreter)
df_reduced = df_filtered.groupby("argv_cleaned").agg(F.first("argv").alias("argv")).select("argv")

# extract the interpreter cmd/powershell from the start before obfuscating the actual command
df_reduced = df_reduced.withColumn("split_argv", F.split(F.col("argv"), " "))
df_reduced = df_reduced.withColumn("interpreter", F.lower(F.element_at(F.col("split_argv"), 1)))
df_reduced = df_reduced.withColumn("interpreter", F.element_at(F.split(F.col("interpreter"), "[\\\\/]"), -1))
df_reduced = df_reduced.withColumn("interpreter", F.regexp_replace("interpreter", replacement="", pattern="\\.exe$"))

# the actual command is taken from the second element in argvs if the first element is the interpreter
df_reduced = df_reduced.withColumn("command", F.when(F.col("interpreter") == command_interpreter, F.concat_ws(" ", F.slice(F.col("split_argv"), 2, 50000))).otherwise(F.col("argv")))
df_reduced = df_reduced.withColumn("interpreter_argv_part", F.when(F.col("interpreter") == command_interpreter, F.element_at(F.col("split_argv"), 1)).otherwise(F.lit("")))

# COMMAND ----------

df_pandas = df_reduced.select("interpreter_argv_part", "command").toPandas()
for i in range(5):
    df_pandas.sample(10_000).to_csv(f"{command_interpreter}_commands_{i}.csv")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Upload artifically obfuscated commands into the data catalog

# COMMAND ----------

import pandas as pd
import pyspark.pandas as ps
import pyspark.sql.functions as F

# COMMAND ----------

cmd_obfuscated = ["obfuscated_commands/cmd_commands_obfuscated_part1.parquet",
                    "obfuscated_commands/cmd_commands_obfuscated_part2.parquet"]
powershell_obfuscated = ["obfuscated_commands/powershell_commands_obfuscated_part1.parquet",
                         "obfuscated_commands/powershell_commands_obfuscated_part2.parquet"]
df_cmd = pd.read_parquet(cmd_obfuscated)
df_cmd["executed_binary"] = "cmd"

df_powershell = pd.read_parquet(powershell_obfuscated)
df_powershell["executed_binary"] = "powershell"

df = pd.concat([df_cmd, df_powershell], axis=0)
df["Command_interpreter_path"] = df["Command_interpreter_path"].fillna("")
df["argv"] = df["Command_interpreter_path"] + " " + df["Obfuscated_command"]

# COMMAND ----------

# convert to pypsark, perform obfuscated command line cleaning with regexes
df_spark = spark.createDataFrame(df)


df_spark = df_spark.withColumn("argv_cleaned", F.col("argv"))
for (regex, replacement) in regexes_to_replace:
    df_spark = df_spark.withColumn("argv_cleaned", F.regexp_replace("argv_cleaned", replacement=replacement, pattern=regex))

df_spark.write.mode("append").format("delta").saveAsTable("ARTIFICIALLY_OBFUSCATED_COMMANDS_TABLE")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Upload TPs from telemetry

# COMMAND ----------

import pandas as pd

df = pd.read_csv("obfuscated_commands/TPs_all.csv")
df["argv"] = df["argv_cleaned"]  # original argv not avilable for all commands, double regexes shouldnt harm
df["technique"] = "True Positives"

spark.createDataFrame(df[["argv", "argv_cleaned", "technique"]]).write.format("delta").saveAsTable("REAL_TELEMETRY_SAMPLES_TABLE")
