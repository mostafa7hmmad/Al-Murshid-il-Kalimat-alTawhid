"""Centralized, working-directory-independent prompt file loader with mtime caching."""

from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROMPTS_DIR = PROJECT_ROOT / "prompts"


class PromptLoadError(RuntimeError):
    """Raised when an external prompt file is missing or empty."""


class PromptLoader:
    """Loads prompt text files from `prompts/` with automatic mtime-based reload."""

    def __init__(self, prompts_dir: Path | None = None) -> None:
        self.prompts_dir = Path(prompts_dir) if prompts_dir is not None else PROMPTS_DIR
        self._cache: dict[str, tuple[int, str]] = {}

    def resolve_prompt_path(self, filename: str) -> Path:
        """Resolve a prompt filename relative to the centralized prompts directory."""
        candidate = Path(filename)
        if candidate.is_absolute():
            return candidate
        return (self.prompts_dir / candidate).resolve()

    def load(self, filename: str) -> str:
        """Load and validate non-empty UTF-8 prompt content, reloading automatically on edit."""
        path = self.resolve_prompt_path(filename)
        if not path.exists() or not path.is_file():
            raise PromptLoadError(f"Required prompt file not found: {path}")

        mtime_ns = path.stat().st_mtime_ns
        cached = self._cache.get(str(path))
        if cached is not None and cached[0] == mtime_ns:
            return cached[1]

        text = path.read_text(encoding="utf-8").strip()
        if not text:
            raise PromptLoadError(f"Prompt file is empty: {path}")

        self._cache[str(path)] = (mtime_ns, text)
        return text


_DEFAULT_LOADER = PromptLoader()


def load_prompt_text(filename: str, prompts_dir: Path | None = None) -> str:
    """Convenience function to load a prompt from `prompts/` regardless of CWD."""
    if prompts_dir is not None:
        return PromptLoader(prompts_dir=prompts_dir).load(filename)
    return _DEFAULT_LOADER.load(filename)
