# Obfuscation detection model training and inference
This repository contains code for obfuscation detection model training and inference in databricks environment.
The code can be segmented into two parts:
* [**model training**](#model-training)
* [**utilities**](#utilities)

The code operates with multiple [tables **present in the databricks catalog**](#data-and-tables)


## Model training
The model training consists of the following sequential phases:
1) Ingest
   * [**data_ingest.py**](data_ingest.py) - notebook responsible for data ingest, and preprocessing the data with regexes defined in **ingest_parameters.json** 
2) Tokenizer training - folder [**tokenizer_training**](tokenizer_training)
   * [special_tokens.txt](tokenizer_training/special_tokens.txt) - defines special tokens tokenizer should be aware of (e.g. [IP], [GUID], ...)
   * [train_tokenizer.py](tokenizer_training/train_tokenizer.py) - trains the tokenizer and saves it to databricks model registry
3) ELECTRA model pre-training - folder [**pretraining**](pretraining)
   * [electra_model.py](pretraining/electra_model.py) - defines the ELECTRA pretraining process
   * [model_configs.py](pretraining/model_configs.py) - contains various configs for generator and discriminator models
   * [pretraining_dataset.py](pretraining/pretraining_dataset.py) - utility for model training
   * [electra_pretraining.py](pretraining/electra_pretraining.py) - notebook for actually training and saving the model
4) Model fine-tuning - folder [**finetuning**](finetuning)
   * [data_utils.py](finetuning/dataset_utils.py) - model training utils
   * [prepare_training_dataset.py](finetuning/prepare_training_dataset.py) - **script for crafting the fine-tuning dataset from artificial samples and real-world samples**
   * [train_binary_model.py](finetuning/train_binary_model.py) - script for training and saving the binary classification model on the fine-tuning dataset
5) Production model fine-tuning [**production_model_finetuning**](production_model_finetuning)
   * This part of training is responsible for improving the current production model from manually labelled production data.
   * [model_finetuning.py](production_model_finetuning/model_finetuning.py) - loads the production model and fine-tunes the model on mix of fine-tuning dataset and **manually labelled data from production**

## Utilities

The rest are utilities files that are used throughout all the other code:

* [**artificial_obfuscation**](artificial_obfuscation) - contains powershell script for obfuscating commands sampled from the telemetry for both powershell and cmd
  * these commands have to sampled and downloaded through the **data_upload.py** file - the file separates the interpreter part of the logs (cmd, powershell) and 
  the actual command for obfuscation with the tool
* [**focal_loss.py**](focal_loss.py) - contains implementation of Focal loss for training the classification model

# Data and tables

The data for training and inference on obfuscation are contained in the **databricks catalog**:
* **LOLBIN_DATA_TABLE** - preprocessed and filtered (for LOLBins) command lines
* **ARTIFICIALLY_OBFUSCATED_COMMANDS_TABLE** - powershell and cmd commands obfuscated by Invoke-Obfuscation/DOSfuscation used for model training
* **REAL_TELEMETRY_SAMPLES_TABLE** - real-world gathered obfuscated samples used for model training
* **FINETUNING_DATASET_TABLE** - fine-tuning dataset composed of obfuscated samples, both artificial and real-world, and benign samples, **all preprocessed** 
