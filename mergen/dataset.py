import torch
from torch.utils.data import Dataset, IterableDataset, DataLoader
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
            # Pad with 0 (pad token)
            tokens = tokens + [0] * (self.seq_len + 1 - len(tokens))

        x = torch.tensor(tokens[:-1], dtype=torch.long)
        y = torch.tensor(tokens[1:], dtype=torch.long)
        return x, y

class MergenIterableDataset(IterableDataset):
    def __init__(self, tokenizer, seq_len=2048):
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.dataset = load_dataset("wikimedia/wikipedia", "20231101.tr", split="train", streaming=True)

    def __iter__(self):
        for item in self.dataset:
            text = item['text']
            tokens = self.tokenizer.encode(text)
            if len(tokens) > self.seq_len:
                # Chunk tokens into seq_len segments
                for idx in range(0, len(tokens) - self.seq_len, self.seq_len):
                    segment = tokens[idx:idx + self.seq_len + 1]
                    x = torch.tensor(segment[:-1], dtype=torch.long)
                    y = torch.tensor(segment[1:], dtype=torch.long)
                    yield x, y

class MergenDataCollator:
    def __init__(self, pad_token_id=0):
        self.pad_token_id = pad_token_id

    def __call__(self, batch):
        # batch is a list of tuples (x, y)
        # Find maximum length in batch
        max_len = max(len(item[0]) for item in batch)
        
        xs = []
        ys = []
        for x, y in batch:
            pad_len = max_len - len(x)
            if pad_len > 0:
                x = torch.cat([x, torch.full((pad_len,), self.pad_token_id, dtype=torch.long)])
                y = torch.cat([y, torch.full((pad_len,), self.pad_token_id, dtype=torch.long)])
            xs.append(x)
            ys.append(y)
            
        return torch.stack(xs), torch.stack(ys)

def get_dataloader(data_path, tokenizer, batch_size=8, seq_len=2048):
    dataset = MergenDataset(data_path, tokenizer, seq_len)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)

def stream_wikipedia_dataset(tokenizer, batch_size=8, seq_len=2048):
    dataset = MergenIterableDataset(tokenizer, seq_len)
    return DataLoader(dataset, batch_size=batch_size, collate_fn=MergenDataCollator())
