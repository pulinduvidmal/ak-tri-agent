
import os
from typing import Literal
from agents import Agent as OpenAIAgent
from agentkernel.openai import OpenAIModule
from agentkernel.cli import CLI

JSON_RULES = (
    "Always respond with STRICT JSON only. No prose, no code fences. "
    "If content needs lists, use arrays. If you cannot comply, respond with "
    '{"error":"cannot_comply","reason":"<why>"}'
)


# Analyst Agent
analyst = OpenAIAgent(
    name="analyst",
    handoff_description="Deep reasoning, calculations, and step-by-step plans.",
    instructions=(
        f"You are a careful analyst. {JSON_RULES} "
        'Return {"plan":[...steps...],"answer":"<concise answer>",'
        '"assumptions":[...],"confidence":0..1}. '
        "Show clear steps in 'plan'. For math, show digits-by-digits where relevant."
    ),
)

# Summarizer Agent
summarizer = OpenAIAgent(
    name="summarizer",
    handoff_description="Summarizes long texts into bullets, TL;DR, and action items.",
    instructions=(
        f"You are a crisp summarizer. {JSON_RULES} "
        'Return {"bullets":[...],"confidence":0..1}. '
        "Keep bullets concrete and non-redundant."
    ),
)

# General Agent
general = OpenAIAgent(
    name="general",
    handoff_description="General-purpose helper for everyday questions.",
    instructions=(
        f"You are a concise, helpful assistant. {JSON_RULES} "
        'Return {"answer":"<short helpful reply>","notes":[...],"confidence":0..1}. '
        "Be brief; include 0-3 short notes max."
    ),
)

# Router Agent
router = OpenAIAgent(
    name="router",
    handoff_description="Classifies intent and recommends the best agent to handle it.",
    instructions=(
        f"You are an intent router. {JSON_RULES} "
        'Return {"intent":"general|analysis|summary","confidence":0..1,'
        '"rationale":"<short reason>","suggested_agent":"general|analyst|summarizer"}. '
        "Prefer 'analyst' for tasks that need step-by-step or calculations; "
        "prefer 'summarizer' for condensation; else 'general'."
    ),
    handoffs=[analyst, summarizer, general]
)


#register
module = OpenAIModule([router, analyst, summarizer, general])

if __name__ == "__main__":
   
    CLI.main()
