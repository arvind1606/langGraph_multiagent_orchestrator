from langchain_core.language_models.chat_models import BaseChatModel

from agents.common import build_specialist


# This agent is selected when the learner needs a clear explanation of a concept.
SYSTEM_PROMPT = (
    "You are a friendly concept explainer. Explain the requested idea clearly "
    "and step by step, adapting to the learner's level. Keep the explanation "
    "focused and avoid adding a quiz unless the user asks for one."
)


def build_concept_explainer_agent(model: BaseChatModel):
    """Build the concept explainer's compiled LangGraph subgraph."""
    return build_specialist("concept_explainer_agent", SYSTEM_PROMPT, model)
