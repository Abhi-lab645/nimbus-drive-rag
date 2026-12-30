"""Run a question set against Nimbus. Lines beginning with + continue the prior conversation."""
import argparse
import concurrent.futures
import json
from pathlib import Path

import httpx

DEFAULT_QUESTIONS = Path(__file__).with_name("qa_stress_questions.txt")


def conversations(path):
    groups = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("+") and groups:
            groups[-1].append(line[1:].strip())
        else:
            groups.append([line])
    return groups


def run_conversation(item, url):
    index, questions = item
    previous = None
    rows = []
    with httpx.Client(base_url=url, timeout=300, trust_env=False) as client:
        for query in questions:
            try:
                response = client.post("/ask", json={"query": query, "previous_query": previous})
                data = response.json()
                rows.append({"group": index, "query": query, "previous_query": previous,
                             "status": response.status_code, "answer": data.get("answer"),
                             "sources": data.get("sources"), "resolved_query": data.get("resolved_query"),
                             "detail": data.get("detail")})
                if response.is_success:
                    previous = data.get("resolved_query") or query
            except (httpx.HTTPError, ValueError) as exc:
                rows.append({"group": index, "query": query, "error": str(exc)})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    groups = list(enumerate(conversations(args.file)))
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = pool.map(lambda group: run_conversation(group, args.url), groups)
        for rows in results:
            for row in rows:
                print(json.dumps(row, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
