"""Explicit registration on framework import. Hardware imports stay in workers."""

from ...task_registry import GrpoAdapter, TransformersAdapter, YoloAdapter, register_adapter
from .open_eval import SFT, Food, Retrieval, Serving
from .whisper_asr import WhisperAdapter

for adapter in (GrpoAdapter, TransformersAdapter, YoloAdapter, WhisperAdapter, SFT, Retrieval, Food, Serving):
    register_adapter(adapter.name, adapter)
