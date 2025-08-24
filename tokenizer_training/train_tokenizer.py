# Databricks notebook source
import mlflow
import pyspark.sql.functions as F

from tokenizers import Tokenizer, Regex
from tokenizers.models import WordPiece
from tokenizers import normalizers
from tokenizers.normalizers import NFD
from tokenizers.pre_tokenizers import Split
from tokenizers.processors import TemplateProcessing
from tokenizers.trainers import WordPieceTrainer
from transformers import PreTrainedTokenizerFast

# COMMAND ----------

# MAGIC %md
# MAGIC # Load the dataset

# COMMAND ----------

dates = [""]  # define telemetry dates to load, should be at least dozens millions commands
argvs = spark.table("LOLBIN_DATA_TABLE").select("date", "argv_cleaned").filter(F.col("ud").isin(dates)).select("argv_cleaned").dropDuplicates().toPandas()["argv_cleaned"].to_list()

# COMMAND ----------

assert len(argvs) >= 40_000_000, f"Tokenizer should learn on massive amount of data!, There is only {len(argvs)} unique commands"

# COMMAND ----------

# MAGIC %md
# MAGIC # Train tokenizer on the dataset

# COMMAND ----------

# set up the command line tokenizer
normalizer = normalizers.Sequence([NFD()])

tokenizer = Tokenizer(WordPiece())
tokenizer.normalizer = normalizer

tokenizer.pre_tokenizer = Split(pattern=Regex("\\s+"), behavior="isolated")

tokenizer.post_processor = TemplateProcessing(
    single="[CLS] $A [SEP]",
    special_tokens=[
        ("[CLS]", 1),
        ("[SEP]", 2),
    ])

# load special tokens such as [GUID], [DATE], ...
with open("special_tokens.txt","r") as handle:
    special_tokens = handle.read().splitlines()

# COMMAND ----------

mlflow.set_experiment("/EXPERIMENTS_PATH/tokenizer-training")

# COMMAND ----------

# we need to define our own tokenizer mlflow class since it does not support natively
# the tokenizer model then can be accessed through this class when loading the pyfunc class with "unwrap_python_model"

class MlFlow_tokenizer(mlflow.pyfunc.PythonModel):
    def __init__(self, tokenizer: PreTrainedTokenizerFast):
        self.tokenizer = tokenizer
    
    def predict(self, text):
        return self.tokenizer(text, padding=True, truncation=True)

# COMMAND ----------

MAX_ALPHABET_SIZE, VOCABULARY_SIZE, MAX_NUMBER_OF_TOKENS, MAX_TOKEN_LENGTH = 256, 20_000, 1000, 100

with mlflow.start_run() as run:

    # Log the hyperparameters
    mlflow.log_params({"VOCABULARY_SIZE":VOCABULARY_SIZE,
         "MAX_ALPHABET_SIZE": MAX_ALPHABET_SIZE,
         "NUMBER_OF_UNIQUE_COMMANDS": len(set(argvs)),
         })
    
    # train the tokenizer model    
    trainer = WordPieceTrainer(vocab_size=VOCABULARY_SIZE, 
                               special_tokens=["[UNK]", "[CLS]", "[SEP]", "[PAD]", "[MASK]"]+special_tokens, 
                               show_progress=True, 
                               limit_alphabet=MAX_ALPHABET_SIZE,
                               max_token_length=MAX_TOKEN_LENGTH)
    tokenizer.train_from_iterator(argvs, trainer)

    tokenizer_transformed = PreTrainedTokenizerFast(tokenizer_object=tokenizer, pad_token="[PAD]", mask_token="[MASK]", model_max_length=MAX_NUMBER_OF_TOKENS)

    mlflow.pyfunc.log_model(
        python_model=MlFlow_tokenizer(tokenizer_transformed),
        artifact_path="tokenizer",
        registered_model_name=f"command_line_tokenizer_{VOCABULARY_SIZE}",
        input_example=["explorer Kingston"]
    )
