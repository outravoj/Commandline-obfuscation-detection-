from torch.utils.data import Dataset

class CmdDataset(Dataset):
    def __init__(self, df):
        self.df = df

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        return self.df.iloc[i]["argv_cleaned"], self.df.iloc[i]["label"], self.df.iloc[i]["technique"], self.df.iloc[i]["executed_binary"]


# define function for tokenizing on the fly (otherwise pod runs out of memory)

def tokenize_batch(batch: list, tokenizer):
    encoded_batch = tokenizer(batch, padding=True, truncation=True)
    masks = encoded_batch["attention_mask"]
    ids = encoded_batch["input_ids"]
    return ids, masks