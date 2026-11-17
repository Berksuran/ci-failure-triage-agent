import time

from dotenv import load_dotenv

load_dotenv()

from nodes.router import _TXT_PATH, ask_d3_route, classify_keyword

INPUTS = [
    "What does sandbox/hello.txt say?",
    "Please open sandbox/hello.txt",
    "How does a conditional edge work?",
    "Can you read my mind?",
    "Open the file called notes.txt and summarize it",
]

for text in INPUTS:
    start = time.perf_counter()
    keyword = classify_keyword(text)
    keyword_ms = (time.perf_counter() - start) * 1000

    start = time.perf_counter()
    d3 = ask_d3_route(text)
    d3_ms = (time.perf_counter() - start) * 1000
    path_match = _TXT_PATH.search(text) if d3["choice"] == "READ_FILE" else None

    probs = d3["probabilities"]
    print(text)
    print(f"  keyword: {keyword.route:<12} path={keyword.file_path}  {keyword_ms:.3f} ms")
    print(
        f"  d3:      {d3['choice']:<12} path={path_match.group(0) if path_match else None}  "
        f"{d3_ms:.0f} ms  confidence={d3['confidence']:.4f}  "
        f"READ_FILE={probs['READ_FILE']:.4f}  GENERAL_CHAT={probs['GENERAL_CHAT']:.4f}"
    )
    print()
