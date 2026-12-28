from langchain_core.messages import BaseMessage
from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.graph import END, START, StateGraph

from state import SpecialistInput, SpecialistOutput, SpecialistState


def answer_text(message: BaseMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    # Some model responses contain text blocks instead of one plain string.
    return "\n".join(
        part["text"]
        for part in content
        if isinstance(part, dict) and isinstance(part.get("text"), str)
    )


def build_specialist(
    agent_name: str,
    system_prompt: str,
    model: BaseChatModel,
):
    """Build one compiled subgraph from a specialist's name and role prompt."""

    def answer(state: SpecialistState) -> dict:
        response = model.invoke(
            [
                ("system", system_prompt),
                ("human", state["query"]),
            ]
        )
        return {
            "agent_results": [
                {"agent": agent_name, "answer": answer_text(response)}
            ]
        }

    # Keep the subgraph boundary narrow: it reads the query and emits results only.
    graph = StateGraph(
        SpecialistState,
        input_schema=SpecialistInput,
        output_schema=SpecialistOutput,
    )
    graph.add_node("answer", answer)
    graph.add_edge(START, "answer")
    graph.add_edge("answer", END)
    return graph.compile()
