from tokenizers import Tokenizer, decoders
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel

class MergenTokenizer:
    def __init__(self, vocab_size=128000):
        self.vocab_size = vocab_size
        self.tokenizer = Tokenizer(BPE(unk_token="<|unk|>"))
        self.tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
        self.tokenizer.decoder = decoders.ByteLevel()
        self.special_tokens = [
            "<|endoftext|>", "<|unk|>", "<|pad|>", 
            "<|user|>", "<|assistant|>", "<|system|>"
        ]

    def train_from_iterator(self, text_iterator):
        trainer = BpeTrainer(
            vocab_size=self.vocab_size, 
            special_tokens=self.special_tokens,
            initial_alphabet=ByteLevel.alphabet(),
            show_progress=False
        )
        self.tokenizer.train_from_iterator(text_iterator, trainer)

    def save(self, path):
        self.tokenizer.save(path)

    def load(self, path):
        self.tokenizer = Tokenizer.from_file(path)

    def encode(self, text):
        return self.tokenizer.encode(text).ids

    def decode(self, ids):
        return self.tokenizer.decode(ids)

    def get_vocab_size(self):
        return self.tokenizer.get_vocab_size()
