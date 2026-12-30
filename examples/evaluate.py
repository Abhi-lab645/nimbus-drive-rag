"""Exercise the running sample API and print answers with correctness checks."""
import argparse
import json
import re

import httpx

CASES = [
    ("What is our refund policy?", ["14 days"], "Refund_Policy.pdf"),
    ("What are our company policies on compliance?", ["2,?000", "8 years", "30 days", "June"], "Compliance_Policy.docx"),
    ("How many earned leaves does an intern get?", [r"\b6\b|six"], "Leave_Policy.docx"),
    ("What is the hotel limit for grade G7 in a Tier 2 city?", ["6,?400"], "Travel_Expense_Policy.pdf"),
    ("What should I do if I lose my laptop?", ["2 hours|two hours"], "IT_Security_SOP.txt"),
    ("What does SOP-SEC-014 cover?", ["laptop"], "IT_Security_SOP.txt"),
    ("What is the annual learning budget?", ["25,?000"], "Employee_Handbook.pdf"),
    ("What are the payment terms with Kaveri Logistics?", ["45 days"], "Vendor_Agreement_Scanned.pdf"),
    ("When are supplier deliveries?", ["Tuesday", "Friday"], "Supplier_Email.txt"),
    ("What is the CEO's salary?", [], None),
    ("What is our stock option policy?", [], None),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    args = parser.parse_args()
    results = []
    with httpx.Client(base_url=args.url, timeout=300, trust_env=False) as client:
        for query, patterns, source in CASES:
            response = client.post("/ask", json={"query": query})
            response.raise_for_status()
            body = response.json()
            covered = all(re.search(p, body["answer"], re.I) for p in patterns)
            cited = source in body["sources"] if source else not body["sources"]
            item = {"query": query, "answer": body["answer"], "sources": body["sources"],
                    "passed": bool(covered and cited)}
            results.append(item)
            print(json.dumps(item, ensure_ascii=False), flush=True)
    return 0 if all(item["passed"] for item in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
