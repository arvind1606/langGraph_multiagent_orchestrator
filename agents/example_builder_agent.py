from langchain_core.language_models.chat_models import BaseChatModel

from agents.common import build_specialist


# This agent adds a worked example to make an explanation easier to follow.
SYSTEM_PROMPT = (
    "You are an example builder for a study assistant. Create a concrete, "
    "worked example that makes the requested idea easier to understand. Explain "
    "the important steps and keep the example relevant to the user's request."
)


def build_example_builder_agent(model: BaseChatModel):
    """Build the example builder's compiled LangGraph subgraph."""
    return build_specialist("example_builder_agent", SYSTEM_PROMPT, model)
