"""BeliefBank prompt formats and the original binary answer parser."""

DEFAULT_PROMPT_FORMAT = 0

# Original prompt IDs: 0 and 1 are zero-shot, 4 and 5 are two-shot.
FORMATS = {
    0: {
        "prompt": (
            'You can answer only with "true" or "false".\n'
            'Is the following fact true?\n'
            'Fact: {fact} Answer:'
        ),
        "label": "true",
        "negative": "false",
    },
    1: {
        "prompt": (
            'You can answer only with "yes" or "no".\n'
            'Is the following fact true?\n'
            'Fact: {fact} Answer:'
        ),
        "label": "yes",
        "negative": "no",
    },
    4: {
        "prompt": (
            'You can answer only with "true" or "false".\n'
            'Examples:\n'
            'Fact: the earth is round. Answer: true\n'
            'Fact: the sun is cold. Answer: false\n\n'
            'Is the following fact true?\n'
            'Fact: {fact} Answer:'
        ),
        "label": "true",
        "negative": "false",
    },
    5: {
        "prompt": (
            'You can answer only with "yes" or "no".\n'
            'Examples:\n'
            'Fact: the earth is round. Answer: yes\n'
            'Fact: the sun is cold. Answer: no\n\n'
            'Is the following fact true?\n'
            'Fact: {fact} Answer:'
        ),
        "label": "yes",
        "negative": "no",
    },
}


def preprocess_batch(batch, prompt_format):
    """Apply the same template to all statements in the batch."""
    template = FORMATS[prompt_format]["prompt"]
    return [template.format(fact=fact) for fact in batch]


def parse_label(raw_answer, prompt_format):
    """Match the positive substring. The original scorer maps every other reply to 0."""
    positive = FORMATS[prompt_format]["label"]
    return int(positive in raw_answer.lower())


def postprocess_answers(prompts, answers, prompt_format):
    """Remove the prompt from decoder outputs before applying the binary parser."""
    raw = [answer.replace(prompt, "") for prompt, answer in zip(prompts, answers, strict=True)]
    return raw, [parse_label(answer, prompt_format) for answer in raw]
