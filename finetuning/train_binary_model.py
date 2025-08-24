# Databricks notebook source
import tqdm, torch, mlflow
import pandas as pd

from transformers import ElectraForSequenceClassification


from torch.optim import Adam
from torch.utils.data import DataLoader

from dataset_utils import CmdDataset, tokenize_batch
from obfuscation.focal_loss import BinaryFocalLoss

from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

# COMMAND ----------

# set global device
assert torch.cuda.is_available(), "The model training should only run on a GPU"
device = torch.device('cuda:0')

# COMMAND ----------

# get the dataset and split into train/test
df = spark.table("FINETUNING_DATASET_TABLE").toPandas().sample(frac=1).dropna()
df_train, df_test = train_test_split(df, test_size=0.25) 

BATCH_SIZE = 64
train_data_loader = DataLoader(CmdDataset(df_train), batch_size=BATCH_SIZE, shuffle=True)
test_data_loader = DataLoader(CmdDataset(df_test), batch_size=BATCH_SIZE, shuffle=True)

# COMMAND ----------

# get latest version of tokenizer and model
client = mlflow.MlflowClient()

model_name = f"pretrained_electra"
latest_model_version = client.get_latest_versions(model_name, stages=["None"])[0].version
mlflow_model = mlflow.transformers.load_model(model_uri=f"models:/{model_name}/{latest_model_version}", return_type="components")
tokenizer, pretrained_model = mlflow_model["tokenizer"], mlflow_model["model"].to(device)

# save to local file and instantiate the model as a classification one (model cannot be passed from memory for some reason)
pretrained_model.save_pretrained("downloaded_model")

# COMMAND ----------

# load the model
classification_model = ElectraForSequenceClassification.from_pretrained("downloaded_model").to(device)

# setup training parameters
lr = 5e-4
n_epochs = 1
weight_decay = 0
optimizer = Adam(classification_model.parameters(), lr=lr, weight_decay=weight_decay)

focal_loss_gama = 1
loss_fn = BinaryFocalLoss(gamma=focal_loss_gama)

# COMMAND ----------

def test_dataset_evaluation(test_dataset_loader, model, tokenizer):
    probs, predictions, labels, techniques = [], [], [], []
    with torch.no_grad():
        pbar = tqdm.tqdm(test_dataset_loader, bar_format='{l_bar}{bar:20}{r_bar}{bar:-10b}')
        model.eval()
        for batch_number, batch in enumerate(pbar):

            # get the batch data
            commands, labels_batch, techniques_batch, executed_binaries = batch
            ids, masks = tokenize_batch(commands, tokenizer)
            ids = torch.tensor(ids, device=device)
            attention_masks = torch.tensor(masks, device=device)

            # pass through the model
            output = model(input_ids=ids, attention_mask=attention_masks)
            logits = output.logits

            # compute the batch accuracy
            class_predictions = torch.argmax(logits, dim=-1).detach().cpu().tolist()
            class_probabilities = torch.nn.functional.softmax(logits, dim=-1)[:, 1].tolist()

            probs += class_probabilities
            predictions += class_predictions
            labels += [int(label) for label in labels_batch]
            techniques += techniques_batch
    
    # compute recalls for each technique in the test dataset
    techniques_all = list(set(techniques)-{"benign_command"})
    techniques_present = []
    for technique_s in techniques_all:
        all_t, predicted = 0, 0
        for prediction, label, technique in zip(predictions, labels, techniques):
            if technique == technique_s:
                all_t += 1
                if prediction == 1:
                    predicted += 1
        if all_t > 0:
            techniques_present.append([technique_s, predicted/all_t])

    return {
        "classification_report": classification_report(labels, predictions, digits=7, output_dict=True),
        "techniques_recall": techniques_present
    }

# COMMAND ----------

mlflow.set_experiment("EXPERIMENT_PATH/obfuscation-detection-training")

with mlflow.start_run() as run:
    mlflow.log_params({"pretrained_model":f"{model_name}/{latest_model_version}",
         "BATCH_SIZE": BATCH_SIZE,
         "NUM_EPOCHS": n_epochs,
         "WEIGHT_DECAY": weight_decay,
         "LEARNING RATE": lr,
         "dataset": "FINETUNING_DATASET_TABLE",
         "training_samples": len(df),
         "loss_function": f"focal_gamma_{focal_loss_gama}"
         })
    
    training_peaks = []
    pbar = tqdm.tqdm(train_data_loader, bar_format='{l_bar}{bar:20}{r_bar}{bar:-10b}')
    classification_model.train()
    for batch_number, batch in enumerate(pbar):
        pbar.set_description("Training batches")

        # get the batch data
        commands, labels, techniques, executed_binaries = batch
        ids, masks = tokenize_batch(commands, tokenizer)
        ids = torch.tensor(ids, device=device)
        attention_masks = torch.tensor(masks, device=device)

        # pass through the model
        output = classification_model(input_ids=ids, attention_mask=attention_masks)
        logits = output.logits

        loss = loss_fn(logits, labels.to(device))

        # compute the batch accuracy
        class_predictions = torch.argmax(logits, dim=-1).detach().cpu()
        class_probabilities = torch.nn.functional.softmax(logits, dim=-1)[:, 1].tolist()

        # propagate the loss function
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        mlflow.log_metrics({
            "train_batch_average_loss": loss.item(),
            "train_batch_accuracy": float(torch.sum(torch.eq(class_predictions, labels).long()).item() / len(labels)),
        },
                           step=batch_number,
                           synchronous=False)
        
        # record peaks of train loss function when they occur
        if loss.item() >= 0.04 and batch_number >= 200:
            training_peaks.append(pd.DataFrame({"commands": commands,
                                                   "assigned_probability": class_probabilities,
                                                   "label": [int(label) for label in labels],
                                                   "step": [batch_number for label in labels],
                                                   "technique": techniques,
                                                   "executed_binaries": executed_binaries},
                                                  ))
    # log the table as artifact
    mlflow.log_table(pd.concat(training_peaks, axis=0), artifact_file=f"training_peaks.parquet")

    # log the test dataset and test metrics as an artifact
    mlflow.log_table(df_test, artifact_file=f"test_dataset.parquet")
    mlflow.log_dict(test_dataset_evaluation(test_data_loader, classification_model, tokenizer), "test_metrics.json")

    # log the model
    mlflow.transformers.log_model(
        transformers_model={"model": classification_model,
                            "tokenizer": tokenizer},
        artifact_path="classification_model",
        input_example="explorer Kingston",
        task="text-classification",
        registered_model_name=f"MODEL_NAME"
)
