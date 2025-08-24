# Databricks notebook source
import torch, tqdm, mlflow
import pyspark.sql.functions as F

from datetime import datetime, timedelta
from transformers import DataCollatorForLanguageModeling

from torch.utils.data import DataLoader
from torch.optim import Adam

from pretraining_dataset import PretrainingDataset
from electra_model import ElectraModel
from model_configs import MODEL_CONFIGS

# COMMAND ----------

# get pretraining data (around 30m should be sufficient)
df = spark.table("LOLBIN_DATE_TABLE").select("date", "commands").filter(F.col("date").isin(DATES_LIST)).dropDuplicates().dropna().toPandas()

# COMMAND ----------

# intialize the data loader
BATCH_SIZE = 32
data_loader = DataLoader(PretrainingDataset(df), batch_size=BATCH_SIZE, shuffle=True, num_workers=4)

# COMMAND ----------

MODEL_SIZE, TOKENIZER_SIZE = "small", 20_000

# set device
assert torch.cuda.is_available(), "The model training should only run on a GPU"
device = torch.device('cuda:0')

# COMMAND ----------

# get the tokenizer
client = mlflow.MlflowClient()

# get the lastest version of the model
model_name = f"command_line_tokenizer_{TOKENIZER_SIZE}"
latest_model_version = client.get_latest_versions(model_name, stages=["None"])[0].version
tokenizer = mlflow.pyfunc.load_model(model_uri=f"models:/{model_name}/{latest_model_version}").unwrap_python_model().tokenizer
masked_language_modelling = DataCollatorForLanguageModeling(tokenizer)

# COMMAND ----------

# intialize the model and training parameters
electra_model = ElectraModel(MODEL_CONFIGS[MODEL_SIZE], vocab_size=len(tokenizer.get_vocab())).to(device)
electra_model = torch.nn.DataParallel(electra_model, device_ids = [0]) # [0] if only one GPU, otherwise [0,1,2,3]

# prepare training configs
lr = 5e-4
weight_decay = 0.01
num_epochs = 2
optimizer = Adam(electra_model.parameters(), lr=lr, weight_decay=weight_decay, eps=1e-6)

# COMMAND ----------

def tokenize_batch(batch: list, tokenizer, mlm):
    encoded_batch = tokenizer(batch, padding=True, truncation=True)
    masks = torch.tensor(encoded_batch["attention_mask"])

    encoded_mlm = mlm(encoded_batch["input_ids"])
    ids = encoded_mlm["input_ids"]

    generator_labels = encoded_mlm["labels"]
    discriminator_labels = (encoded_mlm["labels"] != -100)
    return ids, masks, generator_labels, discriminator_labels

# COMMAND ----------

# set mlflow experiment
mlflow.set_experiment("MLFLOW_EXPERIMENT_PATH")


with mlflow.start_run() as run:
    # Log the hyperparameters
    mlflow.log_params({"TOKENIZER_SIZE":TOKENIZER_SIZE,
         "MODEL_SIZE": MODEL_SIZE,
         "BATCH_SIZE": BATCH_SIZE,
         "NUM_EPOCHS": num_epochs,
         "WEIGHT_DECAY": weight_decay,
         "LEARNING RATE": lr,
         "COMMAND_LINES_COUNT": len(df)
         })

    for epoch in range(num_epochs):
        pbar = tqdm.tqdm(data_loader,  bar_format='{l_bar}{bar:20}{r_bar}{bar:-10b}')
        pbar.set_description("Training batches")
        for batch_number, batch in enumerate(pbar):
            ids, masks, generator_labels, discriminator_labels = tokenize_batch(batch, tokenizer, masked_language_modelling)
            attention_masks = masks.to(device)
            ids = ids.to(device)
            generator_labels = generator_labels.to(device)
            discriminator_labels = discriminator_labels.to(device)

            total_loss, generator_loss, discriminator_loss,generator_accuracy, discriminator_unpad_accuracy = electra_model(ids, attention_masks, generator_labels, discriminator_labels)
                
            #  update parameters
            total_loss.mean().backward()
            optimizer.step()
            optimizer.zero_grad()
            
            # log mlflow metrics every 5 batches
            if batch_number%5 == 0:
                mlflow.log_metrics({
                    "generator_loss": generator_loss.mean().item(),
                    "generator_accuracy": generator_accuracy.mean().item(),
                    "discriminator_loss": discriminator_loss.mean().item(),
                    "discriminator_accuracy": discriminator_unpad_accuracy.mean().item(),
                },
                                step=epoch*len(pbar)+batch_number,
                                synchronous=False)

    mlflow.transformers.log_model(
        transformers_model={"model": electra_model.module.electra_discriminator,
                            "tokenizer": tokenizer},
        artifact_path="tokenizer_electra_model",
        input_example="explorer Kingston",
        task="token-classification",
        registered_model_name=f"pretrained_electra_{MODEL_SIZE}"
    )

