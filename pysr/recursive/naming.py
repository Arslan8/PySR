"""Optional display names from a local chat model."""

from pathlib import Path


class GGUFOperatorNamer:
    """Load a local GGUF once and suggest a name for each selected definition."""

    def __init__(self, model_path):
        from llama_cpp import Llama

        self.model = Llama(
            model_path=str(Path(model_path)),
            n_ctx=4096,
            n_threads=4,
            seed=0,
            verbose=False,
        )

    def __call__(self, definition, earlier_definitions):
        context = "\n".join(earlier_definitions)
        response = self.model.create_chat_completion(
            messages=[
                {
                    "role": "system",
                    "content": "You name mathematical functions. Return only one short lowercase Python identifier describing the mathematical operation. Prefer the conventional mathematical name. If unclear, return unknown.",
                },
                {
                    "role": "user",
                    "content": f"Earlier functions:\n{context}\nName this function:\n{definition}",
                },
            ],
            temperature=0,
            max_tokens=20,
        )
        name = response["choices"][0]["message"]["content"].strip()
        return None if name == "unknown" else name


def vector_operator_name(body):
    """Recognize exact registered bodies at display time, after model selection."""
    from .expressions import Node

    def op(name, *args):
        return Node("primitive", name, args)

    for reduction in ("sum", "mean"):
        normalized = []
        for slot in (0, 1):
            arg = Node("argument", slot)
            centered = op("-", arg, op("mean", arg))
            scale = op("sqrt", op(reduction, op("*", centered, centered)))
            normalized.append(op("/", centered, scale))
        if body == op(reduction, op("*", *normalized)):
            return "pearson_corr"
    return None
