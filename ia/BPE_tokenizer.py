from pathlib import Path

from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers


PROJECT_DIR = Path(__file__).resolve().parent


def train_tokenizer():
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=8192,
        min_frequency=2,
        special_tokens=["<unk>", "<pad>", "<user>", "<bot>", "<end>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )

    tokenizer.train([str(PROJECT_DIR / "conv.txt")], trainer)
    tokenizer.save(str(PROJECT_DIR / "bpe_tokenizer.json"))
    print(f"Tokenizer saved! Vocab size: {tokenizer.get_vocab_size()}")


if __name__ == "__main__":
    train_tokenizer()