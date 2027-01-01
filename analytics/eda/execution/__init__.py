"""Phase 3.1 EDA execution foundation exports."""

from .analysis_dispatcher import AnalysisDispatcher, HandlerResult, SUPPORTED_FUTURE_FAMILIES
from .eda_executor import EDAExecutor
from .execution_context import EDAExecutionContext
from .execution_status import (
    EDAExecutionConfig,
    EDAFailureError,
    build_execution_record,
    build_task_id,
    make_json_safe,
    sanitize_error_message,
)

__all__ = [
    "AnalysisDispatcher",
    "EDAExecutionConfig",
    "EDAExecutionContext",
    "EDAExecutor",
    "EDAFailureError",
    "HandlerResult",
    "SUPPORTED_FUTURE_FAMILIES",
    "build_execution_record",
    "build_task_id",
    "make_json_safe",
    "sanitize_error_message",
]
