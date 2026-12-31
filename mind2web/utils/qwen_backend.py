
import torch

_model = None
_tokenizer = None


def initialize(model, tokenizer):
    global _model, _tokenizer
    _model = model
    _tokenizer = tokenizer


def prepare_prompt(messages):
    return _tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False
    )


def count_tokens(messages):
    text = prepare_prompt(messages)
    return len(_tokenizer(text)["input_ids"])


def generate_response(
    messages,
    temperature=0.0,
    max_new_tokens=1024,
    stop_tokens=None
):
    text = prepare_prompt(messages)

    inputs = _tokenizer(
        text,
        return_tensors="pt"
    ).to("cuda")

    input_length = inputs["input_ids"].shape[1]

    kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": temperature > 0
    }

    if temperature > 0:
        kwargs["temperature"] = temperature

    with torch.inference_mode():
        outputs = _model.generate(**inputs, **kwargs)

    generated_tokens = outputs[0][input_length:]

    response = _tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    )

    for stop in stop_tokens or []:
        response = response.split(stop, 1)[0]

    info = {
        "prompt_tokens": input_length,
        "completion_tokens": len(generated_tokens),
        "total_tokens": input_length + len(generated_tokens)
    }

    return response, info
