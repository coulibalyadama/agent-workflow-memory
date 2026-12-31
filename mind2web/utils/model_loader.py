"""Load the local Qwen model used in the offline experiments."""

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForImageTextToText,
    BitsAndBytesConfig,
)
from utils import qwen_backend


MODEL_ID = "Qwen/Qwen3.5-9B"
MODEL_REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"


def load_qwen_model(cache_dir=None):
    """Load and initialize Qwen with 4-bit NF4 quantization."""

    if not torch.cuda.is_available():
        raise RuntimeError(
            "A CUDA-compatible GPU is required for inference."
        )

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        cache_dir=cache_dir,
    )

    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        cache_dir=cache_dir,
        quantization_config=quantization_config,
        device_map={"": 0},
        dtype=torch.float16,
    )

    model.eval()
    qwen_backend.initialize(model, tokenizer)

    return model, tokenizer
