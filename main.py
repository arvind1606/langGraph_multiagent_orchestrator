import os

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

from orchestrator import AGENT_NAMES, MAX_ROUTER_ITERATIONS, build_orchestrator
from state import OrchestratorState

AGENT_LABELS = {
    "concept_explainer_agent": "Concept Explainer",
    "example_builder_agent": "Example Builder",
    "quiz_creator_agent": "Quiz Creator",
}


def preview(text: str, max_length: int = 220) -> str:
    """Keep trace output readable; the complete content appears in the final answer."""
    one_line = " ".join(text.split())
    if len(one_line) <= max_length:
        return one_line
    return one_line[: max_length - 3].rstrip() + "..."


def stream_with_trace(graph, initial_state: OrchestratorState) -> str:
    """Run the graph and print a readable summary of each node update."""
    final_answer = ""
    print("\nExecution trace")
    print("-" * 60)

    for update in graph.stream(initial_state, stream_mode="updates"):
        for node_name, changes in update.items():
            if node_name == "router":
                round_number = changes["router_iterations"]
                print(
                    f"\n[Round {round_number}/{MAX_ROUTER_ITERATIONS}] "
                    "Orchestrator"
                )
                agents_to_run = changes["agents_to_run"]
                if changes["done"]:
                    print("  Decision: routing complete; preparing final answer.")
                    final_answer = changes["final_answer"]
                else:
                    labels = [AGENT_LABELS[name] for name in agents_to_run]
                    print(
                        f"  Dispatching {len(labels)} agent(s) in parallel: "
                        + ", ".join(labels)
                    )
            elif node_name in AGENT_NAMES:
                for result in changes.get("agent_results", []):
                    label = AGENT_LABELS[node_name]
                    print(f"\n  [Agent complete] {label}")
                    print(f"    Preview: {preview(result['answer'])}")

    return final_answer


def main() -> None:
    load_dotenv()
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GOOGLE_API_KEY is missing. Copy .env.example to .env and add your Gemini API key."
        )

    # The router and every specialist share this model configuration.
    model = ChatGoogleGenerativeAI(
        model=os.getenv("GEMINI_MODEL", "gemini-4-neon"),
        google_api_key=api_key,
    )
    graph = build_orchestrator(model)
    query = input("What can I help you with? ").strip()
    if not query:
        raise ValueError("Please enter a question.")

    # LangGraph passes this state from the router to agents and back.
    initial_state: OrchestratorState = {
        "query": query,
        "agent_results": [],
        "router_iterations": 0,
        "agents_to_run": [],
        "done": False,
        "final_answer": "",
    }

    final_answer = stream_with_trace(graph, initial_state)

    print("\n" + "=" * 60)
    print("FINAL ANSWER")
    print("=" * 60)
    print(final_answer)


if __name__ == "__main__":
    main()
