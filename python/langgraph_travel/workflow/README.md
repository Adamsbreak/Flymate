# LangGraph travel workflow framework

This package is the rebuild scaffold for the travel-planning agent. It runs beside the
legacy `langgraph_travel.graph` entry point until the real business agents are migrated.

## State boundaries

- `TravelGraphState` is the checkpointed root contract.
- `OrchestrationState` is the private state contract used by the orchestration subgraph.
- Flight, hotel, and itinerary each own a separate top-level state key, so parallel
  writes cannot overwrite another domain.
- Long-term preferences and raw provider results do not belong in the root state;
  the state keeps only normalized snapshots or references.

## Root graph

```text
START
  -> orchestration subgraph
  -> prepare_execution
  -> query_answer | clarification | poi_first | flight_first | targeted_revision
  -> assemble_plan
  -> critic subgraph
  -> targeted_revision | clarification | final_response
  -> END
```

The orchestration subgraph performs intent parsing, requirement extraction and merge,
hard-conflict validation, execution-plan construction, and a deterministic route guard.

The two planning strategies are native subgraphs:

- `poi_first`: itinerary draft -> hotel -> flight -> itinerary finalize
- `flight_first`: flight -> itinerary draft -> hotel -> itinerary finalize

The critic subgraph separates evaluation from revision routing. Repeated violation
signatures and the configured revision limit stop infinite repair loops.

## Business-agent migration

`AgentRunners` is the temporary port boundary. The default runners return explicit
placeholder results so graph behavior can be tested without network providers. Replace
the four callables with adapters around the existing flight, hotel, itinerary, and critic
agents one at a time. When all production entry points use this graph, remove the legacy
graph and any old state-management code that has no remaining imports.

## Persistence

Pass a LangGraph checkpointer to `build_travel_graph(checkpointer=...)`. Child subgraphs
are compiled without their own saver so the parent checkpointer propagates into them.
Tests use `InMemorySaver`; the Redis saver can be injected through the same parameter.
