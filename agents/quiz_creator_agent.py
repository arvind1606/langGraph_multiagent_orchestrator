from langchain_core.language_models.chat_models import BaseChatModel

from agents.common import build_specialist


# This agent creates practice questions and, when useful, an answer key.
SYSTEM_PROMPT = (
    "You are a quiz creator for a study assistant. Write a short practice quiz "
    "about the topic the user requested. Match the requested difficulty, and "
    "include an answer key with brief explanations when appropriate."
)


def build_quiz_creator_agent(model: BaseChatModel):
    """Build the quiz creator's compiled LangGraph subgraph."""
    return build_specialist("quiz_creator_agent", SYSTEM_PROMPT, model)
