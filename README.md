# Simple LangGraph study assistant

This small example follows the orchestration pattern in the
[referenced video](https://www.youtube.com/watch?v=AIMVbkxz7QI&t=609s): one
study-assistant supervisor chooses which learning specialists a request needs.
The concept explainer, example builder, and quiz creator can run in parallel;
their results return to the supervisor for another round or a final answer. The
graph limits routing to three rounds.

## How it works

```text
START -> router -> [concept, example, quiz] -> router -> ... -> END
```

- The router chooses agents at runtime; this is not a fixed sequence.
- Selecting multiple agents dispatches them in parallel.
- Each specialist is a small compiled LangGraph subgraph used as a node in the
  parent graph.
- `agent_results` uses `operator.add` because parallel agents can update it in
  the same graph step.
- The router can ask for another specialist round, but the three-round limit
  prevents an endless loop.
- The console trace shows each routing round, which agents run in parallel,
  and a short preview of each result. The full response appears once at the end.
- For example, ask: "Explain fractions with a pizza example and give me a
  3-question quiz."

## Project files

- `main.py` loads settings, creates the model, and starts the graph.
- `orchestrator.py` routes requests, dispatches selected agents, and combines
  their results into the final answer.
- `state.py` defines the state shared between the orchestrator and agents.
- `agents/concept_explainer_agent.py`, `agents/example_builder_agent.py`, and
  `agents/quiz_creator_agent.py` define each specialist's role.
- `agents/common.py` contains the small shared helper used to build specialist
  subgraphs.

## Run it

Requires Python 3.10 or newer and the `env_gemini` Conda environment.

```powershell
conda activate env_gemini
pip install -r requirements.txt
Copy-Item .env.example .env
```

Add your Gemini API key to `GOOGLE_API_KEY` in `.env`, then run:

```powershell
python main.py
```

The model defaults to `gemini-2.5-flash`; change `GEMINI_MODEL` in `.env` to use
another model available through the Gemini API.
