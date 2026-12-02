"""Bench-DoReMi: can LLMs repair domain models with missing information?

The package has three parts:

* the benchmark itself  (tasks, the editing sandbox, the scorer)        -> doremi.tasks, doremi.sandbox, doremi.scoring
* LLM editors over HTTP APIs (OpenAI-compatible, Anthropic, Gemini)     -> doremi.providers, doremi.editor, doremi.run
* the construction pipeline that builds the faulty models from scratch  -> doremi.build
"""

__version__ = "1.0.0"

# Version of the interaction protocol (prompts, tools, budgets, scoring rule). Results are comparable only
# between runs that share this value; it is written into every result file.
PROTOCOL_VERSION = "v3.0"
