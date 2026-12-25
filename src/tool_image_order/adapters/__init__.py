"""Adapters for synthetic controls, downstream callbacks, Jinja templates, and HTTP servers."""

from .callback import CallbackAdapter, assert_tool_image_order
from .http_openai import OpenAIHttpAdapter, build_chat_completions_payload
from .synthetic import (
    SYNTHETIC_ADAPTERS,
    SyntheticAdapter,
    get_synthetic_adapter,
)
from .template_jinja import JinjaTemplateAdapter

__all__ = [
    "CallbackAdapter",
    "JinjaTemplateAdapter",
    "OpenAIHttpAdapter",
    "SYNTHETIC_ADAPTERS",
    "SyntheticAdapter",
    "assert_tool_image_order",
    "build_chat_completions_payload",
    "get_synthetic_adapter",
]
