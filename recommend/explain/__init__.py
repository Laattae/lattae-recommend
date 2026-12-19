"""Explanation generation (P3-b): the human-readable "왜 추천" for each item.

TemplatedExplainer is deterministic and infra-free. OllamaExplainer is the production shape
(LLM-written, more natural) and falls back to templates when no Ollama client is wired.
"""
