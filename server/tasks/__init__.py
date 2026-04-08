"""Auto-registers all tasks by importing them."""
from .easy import SimpleFilterTask
from .medium import JoinAggregationTask
from .hard import AnalyticsWindowTask
from .base import get_task, all_task_names, BaseTask

__all__ = [
    "SimpleFilterTask",
    "JoinAggregationTask",
    "AnalyticsWindowTask",
    "get_task",
    "all_task_names",
    "BaseTask",
]
