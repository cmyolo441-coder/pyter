"""Pyter: a fully Python terminal AI agent CLI."""

from .agent import Agent, AgentError
from .render import VERSION

__all__ = ["Agent", "AgentError", "VERSION"]
__version__ = VERSION
