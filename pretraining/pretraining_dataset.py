from torch.utils.data import Dataset

class PretrainingDataset(Dataset):
    def __init__(self, df):
        self.lines = df["argv_cleaned"].to_list()

    def __len__(self):
        return len(self.lines)

    def __getitem__(self, i):
        return self.lines[i]