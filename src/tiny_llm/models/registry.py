"""Model name shortcut registry."""

MODEL_SHORTCUTS: dict[str, str] = {
    "qwen3-0.6b": "Qwen/Qwen3-0.6B-MLX-4bit",
    "qwen3-1.7b": "Qwen/Qwen3-1.7B-MLX-4bit",
    "qwen3-4b": "Qwen/Qwen3-4B-MLX-4bit",
    "qwen3-8b": "Qwen/Qwen3-8B-MLX-4bit",
    "qwen3-30b-a3b": "Qwen/Qwen3-30B-A3B-MLX-4bit",
    "qwen3-moe-30b-a3b": "Qwen/Qwen3-30B-A3B-MLX-4bit",
}


def shortcut_name_to_full_name(model_name: str) -> str:
    """
    Resolves a short model alias to its full Hugging Face repository name.

    Args:
        model_name: Case-insensitive shortcut alias (e.g. "qwen3-4b") or a full
            model identifier.

    Returns:
        The mapped full model name if model_name matches a known shortcut;
        otherwise model_name unchanged.
    """
    return MODEL_SHORTCUTS.get(model_name.lower(), model_name)
