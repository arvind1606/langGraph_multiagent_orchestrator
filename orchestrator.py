from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.graph import END, START, StateGraph

from agents.common import answer_text
from agents.concept_explainer_agent import build_concept_explainer_agent
from agents.example_builder_agent import build_example_builder_agent
from agents.quiz_creator_agent import build_quiz_creator_agent
from state import OrchestratorState, RouteDecision


MAX_ROUTER_ITERATIONS = 3
AGENT_NAMES = (
    "concept_explainer_agent",
    "example_builder_agent",
    "quiz_creator_agent",
)


def build_orchestrator(model: BaseChatModel):
    # Typed output lets the router return valid agent names and a finish decision.
    structured_model = model.with_structured_output(RouteDecision)

    def router(state: OrchestratorState) -> dict:
        completed_agents = {item["agent"] for item in state["agent_results"]}
        previous_answers = "\n\n".join(
            f"{item['agent']}: {item['answer']}" for item in state["agent_results"]
        )
        # The supervisor uses earlier results to choose another agent or answer.
        decision = structured_model.invoke(
            [
                (
                    "system",
                    "You supervise a study assistant. Choose only the specialist "
                    "agents needed for the user's learning request: use the "
                    "concept explainer for explanations, the example builder for "
                    "worked examples, and the quiz creator for practice questions. "
                    "Different specialists can run in parallel. Never select an "
                    "agent that already has a result. After reviewing results, "
                    "either request a new specialist or mark the task done and "
                    "write one coherent final answer. If no specialist is needed, "
                    "answer directly.",
                ),
                (
                    "human",
                    f"User request:\n{state['query']}\n\n"
                    f"Specialists already consulted: {sorted(completed_agents)}\n"
                    f"Specialist results:\n{previous_answers or '(none yet)'}\n\n"
                    f"Router round: {state['router_iterations'] + 1} of "
                    f"{MAX_ROUTER_ITERATIONS}",
                ),
            ]
        )

        # Do not rerun an agent whose result is already in the shared state.
        agents_to_run = [
            name for name in decision.agents if name not in completed_agents
        ]
        iterations = state["router_iterations"] + 1
        # The iteration cap guarantees the supervisor loop always terminates.
        done = decision.done or not agents_to_run or iterations >= MAX_ROUTER_ITERATIONS
        final_answer = decision.final_answer.strip() if done else ""

        # If the router only signals completion, ask the model to synthesize results.
        if done and not final_answer:
            response = model.invoke(
                [
                    (
                        "system",
                        "Answer the user's request directly and accurately using "
                        "the specialist results below. If they do not contain "
                        "enough information, say so rather than inventing details.",
                    ),
                    (
                        "human",
                        f"User request:\n{state['query']}\n\n"
                        f"Specialist results:\n{previous_answers or '(none)'}",
                    ),
                ]
            )
            final_answer = answer_text(response).strip()

        return {
            "router_iterations": iterations,
            "agents_to_run": agents_to_run if not done else [],
            "done": done,
            "final_answer": final_answer,
        }

    def dispatch(state: OrchestratorState) -> str | list[str]:
        if state["done"]:
            return END
        # A list of destinations fans out to those specialist nodes in parallel.
        return state["agents_to_run"]

    graph = StateGraph(OrchestratorState)
    graph.add_node("router", router)
    # Each specialist is its own compiled subgraph, mounted as a parent-graph node.
    graph.add_node(
        "concept_explainer_agent",
        build_concept_explainer_agent(model),
    )
    graph.add_node(
        "example_builder_agent",
        build_example_builder_agent(model),
    )
    graph.add_node("quiz_creator_agent", build_quiz_creator_agent(model))

    graph.add_edge(START, "router")
    graph.add_conditional_edges("router", dispatch)
    # Once specialists finish, their results are available to the router again.
    for agent_name in AGENT_NAMES:
        graph.add_edge(agent_name, "router")

    return graph.compile()
