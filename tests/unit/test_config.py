"""Phase 1 smoke tests: the package imports and settings load correctly."""

import rag_platform
from rag_platform.config import Settings


def test_package_has_version():
    assert rag_platform.__version__ == "0.1.0"


def test_default_settings_are_sane():
    s = Settings(_env_file=None)
    assert s.chunk_overlap < s.chunk_size
    assert ".pdf" in s.allowed_extensions and ".txt" in s.allowed_extensions
    assert s.llm_api_key is None  # no key unless the user provides one


def test_env_vars_override_defaults(monkeypatch):
    monkeypatch.setenv("RAG_CHUNK_SIZE", "500")
    monkeypatch.setenv("RAG_LLM_API_KEY", "secret-value")
    s = Settings(_env_file=None)
    assert s.chunk_size == 500
    # SecretStr hides the key when printed or logged
    assert "secret-value" not in repr(s)
    assert s.llm_api_key.get_secret_value() == "secret-value"
