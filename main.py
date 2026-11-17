import asyncio
import sys
import time
from typing import Literal

from dotenv import load_dotenv

# Must run before the nodes imports: nodes.router reads D3_* env vars at import time.
load_dotenv()

from langgraph.graph import END, START, StateGraph

from nodes.mcp_client import mcp_client
from nodes.router import router
from nodes.synthesis import synthesis
from state import State


def choose_next(state: State) -> Literal["mcp_client", "synthesis"]:
    # Not a node. Runs after router and returns the name of the next node.
    if state["route"] == "READ_FILE":
        return "mcp_client"
    return "synthesis"


def main() -> None:
    # StateGraph is the builder. State names the shared dict the nodes update.
    graph = StateGraph(State)

    # add_node registers a function under a name. Edges refer to that name.
    graph.add_node("router", router)
    graph.add_node("mcp_client", mcp_client)
    graph.add_node("synthesis", synthesis)

    # START is a virtual entry point, not a function. This edge always runs router first.
    graph.add_edge(START, "router")

    # add_conditional_edges calls choose_next with the latest state and jumps to the node it names.
    graph.add_conditional_edges("router", choose_next)

    # add_edge is a fixed hop: mcp_client always continues to synthesis.
    graph.add_edge("mcp_client", "synthesis")

    # END is a virtual exit. Reaching it stops the run.
    graph.add_edge("synthesis", END)

    # compile() freezes the builder into a runnable graph.
    app = graph.compile()

    # One quoted argument is the user text. With no argument, use a file question.
    user_input = (
        " ".join(sys.argv[1:])
        if len(sys.argv) > 1
        else "What does sandbox/hello.txt say?"
    )

    # mcp_client is async, so the graph must run inside an event loop; asyncio.run() starts one.
    asyncio.run(run_graph(app, user_input))


async def run_graph(app, user_input: str) -> None:
    print("=" * 70)
    print(f"[INPUT] {user_input}")
    print("-" * 70)

    start = previous = time.perf_counter()
    answer = None
    # stream_mode="updates" yields {node_name: partial_update} as soon as each node finishes,
    # instead of ainvoke() returning only the final state at the end.
    async for chunk in app.astream({"user_input": user_input}, stream_mode="updates"):
        for node_name, update in chunk.items():
            now = time.perf_counter()
            print(f"[STEP] {node_name} wrote {list(update)} (+{now - previous:.2f}s)")
            previous = now
            answer = update.get("answer", answer)

    print("-" * 70)
    print(f"[ANSWER] {answer}")
    print(f"[TOTAL] {time.perf_counter() - start:.2f}s")


if __name__ == "__main__":
    main()
