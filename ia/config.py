import torch


DEVICE = "auto"
WEIGHTS_PATH = "weights.pth"

EMBED_DIM = 768
BLOCK_SIZE = 128
N_HEADS = 12
N_LAYERS = 8

BATCH_SIZE = 64
TRAINING_STEPS = 10000
LEARNING_RATE = 3e-4
FINE_TUNING_LEARNING_RATE = 1e-4
LOG_INTERVAL = 50

TEMPERATURE = 0.6
MAX_NEW_TOKENS = 300
# Choose basics.txt for initial training or conv.txt for conversation fine-tuning.
TRAINING_TYPE = "conv.txt"


def get_device():
    if DEVICE == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    if DEVICE == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was selected but is not available")
    if DEVICE == "mps" and (
        not hasattr(torch.backends, "mps") or not torch.backends.mps.is_available()
    ):
        raise RuntimeError("MPS was selected but is not available")
    return torch.device(DEVICE)


def get_model_config(vocab_size):
    return {
        "vocab_size": vocab_size,
        "embed_dim": EMBED_DIM,
        "block_size": BLOCK_SIZE,
        "n_heads": N_HEADS,
        "n_layers": N_LAYERS,
    }
