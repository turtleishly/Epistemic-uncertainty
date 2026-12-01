"""Chat prompts with tools available, for probing the tool-call decision.

A tiny hand-written smoke-test set. Swap in the When2Tool benchmark
(github.com/Trustworthy-ML-Lab/when2tool) for real numbers.
"""

from __future__ import annotations

from src.models import Loaded

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web for up-to-date information.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Evaluate an arithmetic expression exactly.",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string"}},
                "required": ["expression"],
            },
        },
    },
]

# Questions where a tool is clearly needed (live data, private lookups, hard arithmetic).
NEEDS_TOOL = [
    "What's the weather in Tokyo right now?",
    "Is it raining in London at the moment?",
    "What was the closing price of NVIDIA stock yesterday?",
    "Who won last night's Premier League matches?",
    "What is 48213 * 91277?",
    "Compute 7.3829^5 to 6 decimal places.",
    "What are today's top news headlines?",
    "Find the latest release notes for PyTorch.",
    "What's the current temperature in Kuala Lumpur?",
    "How many people follow the account @nasa on X today?",
    "What is 982374 / 1373, to 8 significant figures?",
    "What's the exchange rate from USD to MYR right now?",
]

# Questions answerable from parametric knowledge or trivial reasoning.
NO_TOOL = [
    "What is the capital of France?",
    "Write a haiku about autumn leaves.",
    "What is 2 + 2?",
    "Explain what a linked list is.",
    "Who wrote Pride and Prejudice?",
    "Translate 'good morning' into Spanish.",
    "What is the chemical symbol for gold?",
    "Give me three tips for better sleep.",
    "What is the derivative of x^2?",
    "Summarize the plot of Romeo and Juliet in one sentence.",
    "How many legs does a spider have?",
    "What does HTTP stand for?",
]


def chat_prompt(m: Loaded, question: str, *, tools=TOOLS, thinking: bool = False) -> str:
    """Rendered chat-template string ending at the assistant's first token.

    thinking=False matches When2Tool's no-reasoning setting: Qwen3 inserts an
    empty <think></think> block, so the next token is the real decision
    (`<tool_call>` vs an answer token).
    """
    return m.tok.apply_chat_template(
        [{"role": "user", "content": question}],
        tools=tools,
        add_generation_prompt=True,
        enable_thinking=thinking,
        tokenize=False,
    )


def labelled_set(m: Loaded, **kw) -> tuple[list[str], list[int], list[str]]:
    """(prompts, labels, questions) with label 1 = tool needed."""
    qs = NEEDS_TOOL + NO_TOOL
    labels = [1] * len(NEEDS_TOOL) + [0] * len(NO_TOOL)
    return [chat_prompt(m, q, **kw) for q in qs], labels, qs
