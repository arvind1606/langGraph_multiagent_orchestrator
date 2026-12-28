import operator
from typing import Annotated, Literal, TypedDict

from pydantic import BaseModel, Field


class AgentResult(TypedDict):
    agent: str
    answer: str


class OrchestratorState(TypedDict):
    query: str
    # LangGraph's reducer appends results, so parallel agents don't overwrite each other.
    agent_results: Annotated[list[AgentResult], operator.add]
    router_iterations: int
    agents_to_run: list[str]
    done: bool
    final_answer: str


class SpecialistInput(TypedDict):
    query: str


class SpecialistOutput(TypedDict):
    agent_results: Annotated[list[AgentResult], operator.add]


# A specialist sees only the query and returns only its result. This keeps
# parallel specialist subgraphs from writing over the router's other state.
class SpecialistState(SpecialistInput, SpecialistOutput):
    pass


class RouteDecision(BaseModel):
    # Structured output restricts the router to these graph node names.
    agents: list[
        Literal[
            "concept_explainer_agent",
            "example_builder_agent",
            "quiz_creator_agent",
        ]
    ] = Field(
        description="Only the specialists needed for the request in this round."
    )
    done: bool = Field(
        description="True when the available information is enough to answer."
    )
    final_answer: str = Field(
        description="A coherent answer for the user when done; otherwise an empty string."
    )
