import torch
from torch.utils.data import Dataset, DataLoader

from datasets import load_dataset

class MergenDataset(Dataset):
    def __init__(self, data_path, tokenizer, seq_len=2048):
        self.data_path = data_path
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.lines = open(data_path, "r", encoding="utf-8").readlines()

    def __len__(self):
        return len(self.lines)

    def __getitem__(self, idx):
        text = self.lines[idx]
        tokens = self.tokenizer.encode(text)
        
        if len(tokens) > self.seq_len + 1:
            tokens = tokens[:self.seq_len + 1]
        else:
            tokens = tokens + [0] * (self.seq_len + 1 - len(tokens))
            
        x = torch.tensor(tokens[:-1], dtype=torch.long)
        y = torch.tensor(tokens[1:], dtype=torch.long)
        return x, y

def get_dataloader(data_path, tokenizer, batch_size=8, seq_len=2048):
    dataset = MergenDataset(data_path, tokenizer, seq_len)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)

def stream_wikipedia_dataset(tokenizer, batch_size=8, seq_len=2048):
    """
    Gercek Wikipedia Veri Seti (Maksimum RAM Dostu).
    Diskinde 600MB sinirini asmamak icin internetten canli (stream) okur.
    Tüm Türkce ansiklopedi bilgilerini icerir.
    """
    dataset = load_dataset("wikimedia/wikipedia", "20231101.tr", split="train", streaming=True)
    
    def data_generator():
        for item in dataset:
            text = item['text']
            tokens = tokenizer.encode(text)
            # Sadece yeterince uzun metinleri al
            if len(tokens) > seq_len:
                tokens = tokens[:seq_len + 1]
                x = torch.tensor(tokens[:-1], dtype=torch.long)
                y = torch.tensor(tokens[1:], dtype=torch.long)
                yield x, y
                
    return data_generator()
