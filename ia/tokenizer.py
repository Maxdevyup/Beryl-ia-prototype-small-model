from pathlib import Path

from tokenizers import Tokenizer

_TOKENIZER_PATH = Path(__file__).resolve().with_name("bpe_tokenizer.json")
_tokenizer = Tokenizer.from_file(str(_TOKENIZER_PATH))

def get_vocab_size():
    return _tokenizer.get_vocab_size()

def tokenizerequest(text):
    ids = _tokenizer.encode(text).ids
    unknown_id = _tokenizer.token_to_id("<unk>")
    if unknown_id is not None and unknown_id in ids:
        raise ValueError(
            "Text contains characters missing from the tokenizer vocabulary. "
            "Rebuild the tokenizer with the ByteLevel alphabet and retrain the model."
        )
    return ids

def tokentoword(ids):
    if isinstance(ids, int):
        ids = [ids]
    # skip_special_tokens=False keeps <user>, <bot>, and <end> visible for your stop check
    return _tokenizer.decode(ids, skip_special_tokens=False)
