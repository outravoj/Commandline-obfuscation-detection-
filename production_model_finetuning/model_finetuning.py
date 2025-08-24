# Databricks notebook source
import tqdm, torch, mlflow, json
import pandas as pd, pyspark.sql.functions as F

from io import BytesIO

from torch.optim import Adam
from torch.utils.data import DataLoader

from obfuscation.focal_loss import BinaryFocalLoss
from obfuscation.model_utils import batch_evaluation
from torch.nn import MSELoss

from sklearn.metrics import roc_auc_score, classification_report

# COMMAND ----------

# set global device
assert torch.cuda.is_available(), "The model training should only run on a GPU"
device = torch.device('cuda:0')

# COMMAND ----------

# MAGIC %md
# MAGIC ## Load base model for production along with dataset it was adapted to production on

# COMMAND ----------

# get the base model for production model from unity catalog
mlflow.set_registry_uri("databricks-uc")

# Initialize MLflow client
client = mlflow.MlflowClient()

alias = "production"
model_name = f"MLFLOW_MODEL_NAME"

source_run_id = client.get_model_version_by_alias(model_name, alias).run_id
source_run = client.get_run(source_run_id)

# extract the dataset that was used for model adpatation
local_path = mlflow.artifacts.download_artifacts(artifact_uri=f"runs:/{source_run_id}/adaptation_dataset.parquet")
df_adaptation = pd.read_parquet(local_path) 


# the base models are not in UC
mlflow.set_registry_uri("databricks")

# load the base model
mlflow_model = mlflow.transformers.load_model(model_uri=f"models:/{source_run.data.params.get('adapted_model')}", return_type="components")
tokenizer, old_model = mlflow_model["tokenizer"], mlflow_model["model"].to(device)

# load the current state of the base model again the have reference for L2-SP loss
mlflow_model_new = mlflow.transformers.load_model(model_uri=f"models:/{source_run.data.params.get('adapted_model')}", return_type="components")
new_model = mlflow_model_new["model"].to(device)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Prepare adaptation dataset
# MAGIC The dataset is prepared from production samples and initial finetuning dataset

# COMMAND ----------

from torch.utils.data import Dataset

class CmdDataset(Dataset):
    def __init__(self, df):
        self.df = df

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        return self.df.iloc[i]["command"], self.df.iloc[i]["label"]

# COMMAND ----------

# load manually labelled samples from production and unify them with the previous dataset
labelled_csvs, columns = ["model_evaluation.csv", "additional_evaluation.csv"], ["command", "label"]
df_inference = pd.concat([pd.read_csv(csv_file, usecols=columns) for csv_file in labelled_csvs], axis=0)

assert len(df_inference) >= 200, "The model should be updated with more data!"

# add the new samples to the loaded adaptation dataset
df_inference = pd.concat([df_inference, df_adaptation], axis=0)[columns]

# COMMAND ----------

CLASS_IMBALANCE, MIN_SAMPLES = 10, 10

# compute label count and how many positive samples should be acquired from finetuning
label_count = df_inference["label"].value_counts()
missing_positive_samples = label_count[0]//CLASS_IMBALANCE - label_count[1]

if missing_positive_samples > 0:  # might not be necessary if we utilize the adaptation dataset
    
    # load positive samples from finetuning dataset and sample from each of the class
    df_finetuning_positives = spark.table('FINETUNING_DATASET_TABLE').filter(F.col("technique") != "benign_command").toPandas()
    df_technique_counts = df_finetuning_positives.groupby("technique").size()
    df_technique_ratios = df_technique_counts/sum(df_technique_counts.values)

    # sample from each technique by the prevalence ratio in the finetuning dataset
    for technique, technique_ratio in df_technique_ratios.items():
        # compute how many samples with this technique to sample
        n_samples = max(MIN_SAMPLES, int(technique_ratio*missing_positive_samples) +1)

        df_samples = df_finetuning_positives[df_finetuning_positives["technique"] == technique].sample(n_samples)
        df_samples["label"] = 1

        # add new df to the inference df
        df_inference = pd.concat([df_inference, df_samples[["command", "label"]]], axis=0)

# COMMAND ----------

BATCH_SIZE = 32
train_data_loader = DataLoader(CmdDataset(df_inference), batch_size=BATCH_SIZE, shuffle=True)

# COMMAND ----------

# setup training parameters
lr = 5e-4
n_epochs = 3
weight_decay = 0
optimizer = Adam(new_model.parameters(), lr=lr, weight_decay=weight_decay)

focal_loss_gama = 0.7
loss_fn = BinaryFocalLoss(gamma=focal_loss_gama)

# preapre MSE loss
mse_loss = MSELoss()
l2_sp_lambda = 8  # regularizing parameter

# COMMAND ----------

def get_l2_sp_loss(new_model, old_model):
    mse_loss_total = 0
    for new_parameter, old_parameter in zip(new_model.parameters(), old_model.parameters()):
        mse_loss_total += mse_loss(new_parameter,old_parameter)
    return mse_loss_total

assert get_l2_sp_loss(new_model, old_model).item() == 0  # this has to be zero since the model as not changed yet 

# COMMAND ----------

mlflow.set_experiment("EXPERIMENT_PATH/production-model-finetuning")

with mlflow.start_run() as run:
    mlflow.log_params({"adapted_model":model_name,
         "BATCH_SIZE": BATCH_SIZE,
         "NUM_EPOCHS": n_epochs,
         "lambda": l2_sp_lambda,
         "LEARNING RATE": lr,
         "training_samples": len(df_inference),
         "loss_function": f"focal_loss + {l2_sp_lambda}*L2-SP loss"
         })    
    # log the input
    mlflow.log_input(mlflow.data.from_pandas(df_inference), context="adaptation_to_production")

    for epoch in range(n_epochs):
        pbar = tqdm.tqdm(train_data_loader,  bar_format='{l_bar}{bar:20}{r_bar}{bar:-10b}')
        new_model.train()
        old_model.eval()

        for batch_number, batch in enumerate(pbar):
            pbar.set_description("Training batches")
        
            #get the batch data
            commands, labels = batch
            output = batch_evaluation(tokenizer, new_model, commands, device)
        
            loss = loss_fn(output.logits, labels.to(device))
            L2_SP_loss = get_l2_sp_loss(new_model, old_model)

            # compute the regularized loss function
            loss += l2_sp_lambda*L2_SP_loss

            mlflow.log_metrics({
                "loss_function_samples": loss.item(),
                "L2-SP_loss": L2_SP_loss.item(),
                },
                           step=batch_number,
                           synchronous=False)

            #propagate the loss function
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

        
    # log the adapted model and the dataset
    mlflow.log_table(df_inference, artifact_file=f"adaptation_dataset.parquet")
    
    mlflow.transformers.log_model(
        transformers_model={"model": new_model,
                            "tokenizer": tokenizer},
        artifact_path="classification_model",
        input_example="explorer Kingston",
        task="text-classification",
)
