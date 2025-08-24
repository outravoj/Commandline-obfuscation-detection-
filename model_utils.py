import torch



def batch_evaluation(tokenizer, model, batch, device):
    encoded_batch = tokenizer(batch, padding=True, truncation=True)
    return model(input_ids=torch.tensor(encoded_batch["input_ids"], device=device), attention_mask=torch.tensor(encoded_batch["attention_mask"], device=device))