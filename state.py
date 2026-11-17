from typing import Literal, TypedDict


class State(TypedDict):
    """Shared data bag passed through the graph.

    Each field is one channel. A node returns only the fields it wants to
    change; LangGraph merges that partial dict into this state.
    """

    user_input: str
    route: Literal["READ_FILE", "GENERAL_CHAT"]
    file_path: str | None
    context: str
    answer: str
