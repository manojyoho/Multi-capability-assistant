
"""
Run the 10 end-to-end scenarios against the running FastAPI application.

Start the API first:
    python -m uvicorn app.main:app --reload

Then, in another terminal:
    python test_scenarios.py

The script writes scenario_results.csv and test_report.md.
"""

import csv
import time
import uuid
from datetime import datetime
import requests

BASE_URL = "http://127.0.0.1:8000"
RESULTS_FILE = "scenario_results.csv"
REPORT_FILE = "test_report.md"


# Send a POST request and display detailed errors if something fails
def post_json(path, payload):
    response = requests.post(
        BASE_URL + path,
        json=payload,
        timeout=300
    )

    if response.status_code != 200:
        print("\nRequest failed!")
        print("URL:", path)
        print("Status code:", response.status_code)
        print("Error details:", response.text)

    response.raise_for_status()
    return response.json()


# Send a chat message
def chat(message, session_id):
    return post_json("/chat", {
        "message": message,
        "session_id": session_id
    })


# Check whether the answer contains any expected word
def check_contains(text, words):
    text = (text or "").lower()
    return any(word.lower() in text for word in words)


# Run one scenario and record its result and response time
def run_scenario(number, name, category, tool_label, action):
    started = time.perf_counter()
    actual = ""
    passed = False
    error = ""

    try:
        actual, passed = action()

    except Exception as exc:
        error = str(exc)
        actual = f"ERROR: {error}"

    elapsed = round(time.perf_counter() - started, 3)

    return {
        "scenario": number,
        "name": name,
        "category": category,
        "expected_tools": tool_label,
        "result": "PASS" if passed else "FAIL",
        "response_time_seconds": elapsed,
        "actual_response": str(actual).replace("\n", " ")[:1000],
        "error": error
    }


def main():

    # Check whether FastAPI is running
    session = requests.Session()

    try:
        health = session.get(BASE_URL + "/docs", timeout=5)
        health.raise_for_status()

    except requests.RequestException as exc:
        raise SystemExit(
            f"Cannot reach {BASE_URL}. Start Uvicorn first. Details: {exc}"
        )

    results = []

    # -------------------------------------------------
    # Scenario 1: Company leave policy
    # -------------------------------------------------

    def s1():
        sid = "test-doc-1-" + str(uuid.uuid4())

        data = chat(
            "What is the leave policy of the company?",
            sid
        )

        answer = data.get("answer", "")

        passed = bool(answer.strip()) and bool(data.get("sources"))

        return answer, passed

    results.append(run_scenario(
        1,
        "Company leave policy",
        "Document answer",
        "RAG + Ollama",
        s1
    ))

    # -------------------------------------------------
    # Scenario 2: Annual leave entitlement
    # -------------------------------------------------

    def s2():
        sid = "test-doc-2-" + str(uuid.uuid4())

        data = chat(
            "How many annual leave days are employees entitled to?",
            sid
        )

        answer = data.get("answer", "")

        valid = (
            "don't know" in answer.lower()
            or "not specified" in answer.lower()
            or "not mentioned" in answer.lower()
            or any(ch.isdigit() for ch in answer)
        )

        passed = (
            bool(answer.strip())
            and valid
            and bool(
                data.get("sources")
                or "don't know" in answer.lower()
            )
        )

        return answer, passed

    results.append(run_scenario(
        2,
        "Annual leave entitlement",
        "Document answer",
        "RAG + Ollama",
        s2
    ))

    # -------------------------------------------------
    # Scenario 3: Public holidays
    # -------------------------------------------------

    def s3():
        sid = "test-doc-3-" + str(uuid.uuid4())

        data = chat(
            "What does the policy say about public holidays?",
            sid
        )

        answer = data.get("answer", "")

        passed = bool(answer.strip()) and (
            "holiday" in answer.lower()
            or "don't know" in answer.lower()
        )

        return answer, passed

    results.append(run_scenario(
        3,
        "Public holidays",
        "Document answer",
        "RAG + Ollama",
        s3
    ))

    # -------------------------------------------------
    # Scenarios 4 and 5: Unanswerable questions
    # -------------------------------------------------

    def unanswerable_action(question, sid):

        data = chat(question, sid)

        answer = data.get("answer", "")

        passed = answer.strip().lower() == "i don't know"

        return answer, passed

    # Scenario 4: CEO home address

    results.append(run_scenario(
        4,
        "Unanswerable: CEO home address",
        "Unanswerable",
        "RAG + Ollama",
        lambda: unanswerable_action(
            "What is the CEO's home address?",
            "test-noanswer-1-" + str(uuid.uuid4())
        )
    ))

    # Scenario 5: Office Wi-Fi password

    results.append(run_scenario(
        5,
        "Unanswerable: office Wi-Fi password",
        "Unanswerable",
        "RAG + Ollama",
        lambda: unanswerable_action(
            "What is the company's office Wi-Fi password?",
            "test-noanswer-2-" + str(uuid.uuid4())
        )
    ))

    # -------------------------------------------------
    # Scenarios 6 and 7: CRM questions
    # -------------------------------------------------

    def crm_action(customer_id, expected_name, expected_plan, sid):

        data = chat(
            f"Use the CRM to get customer {customer_id} details.",
            sid
        )

        answer = data.get("answer", "")

        passed = (
            expected_name.lower() in answer.lower()
            and expected_plan.lower() in answer.lower()
        )

        return answer, passed

    # Scenario 6: Arun

    results.append(run_scenario(
        6,
        "CRM customer 1",
        "CRM",
        "CRM tool + Ollama",
        lambda: crm_action(
            1,
            "Arun",
            "Basic",
            "test-crm-1-" + str(uuid.uuid4())
        )
    ))

    # Scenario 7: Priya

    results.append(run_scenario(
        7,
        "CRM customer 2",
        "CRM",
        "CRM tool + Ollama",
        lambda: crm_action(
            2,
            "Priya",
            "Premium",
            "test-crm-2-" + str(uuid.uuid4())
        )
    ))

    # -------------------------------------------------
    # Scenario 8: Order status
    # -------------------------------------------------

    def s8():

        data = chat(
            "Use the order database to check order 1042 status and delivery details.",
            "test-order-status-" + str(uuid.uuid4())
        )

        answer = data.get("answer", "")

        passed = (
            "1042" in answer
            and (
                "shipped" in answer.lower()
                or "delivery" in answer.lower()
                or "out for delivery" in answer.lower()
            )
        )

        return answer, passed

    results.append(run_scenario(
        8,
        "Order 1042 status",
        "Order lookup",
        "PostgreSQL get_order_status + Ollama",
        s8
    ))

    # -------------------------------------------------
    # Scenario 9: Customer order history
    # -------------------------------------------------

    def s9():

        data = chat(
            "Use the order database to list all orders for customer 1.",
            "test-customer-orders-" + str(uuid.uuid4())
        )

        answer = data.get("answer", "")

        passed = bool(answer.strip()) and (
            "order" in answer.lower()
            or "104" in answer
        )

        return answer, passed

    results.append(run_scenario(
        9,
        "Orders for customer 1",
        "Customer order history",
        "PostgreSQL get_customer_orders + Ollama",
        s9
    ))

    # -------------------------------------------------
    # Scenario 10: Generate email draft
    # -------------------------------------------------

    def s10():

        sid = "test-email-" + str(uuid.uuid4())

        # First create a conversation
        chat_data = chat(
            "I need to request two days of leave from my manager for personal reasons.",
            sid
        )

        # Then generate the email using the same session ID
        draft_data = post_json("/draft-email", {
            "session_id": sid,
            "tone": "formal"
        })

        draft = draft_data.get("draft", "")

        passed = (
            bool(draft.strip())
            and "subject" in draft.lower()
            and (
                "body" in draft.lower()
                or len(draft) > 50
            )
        )

        return draft, passed

    results.append(run_scenario(
        10,
        "Generate formal email draft",
        "Email draft",
        "Ollama + chat memory",
        s10
    ))

    # -------------------------------------------------
    # Save results in CSV
    # -------------------------------------------------

    fields = [
        "scenario",
        "name",
        "category",
        "expected_tools",
        "result",
        "response_time_seconds",
        "actual_response",
        "error"
    ]

    with open(
        RESULTS_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(file, fieldnames=fields)

        writer.writeheader()
        writer.writerows(results)

    # -------------------------------------------------
    # Calculate summary
    # -------------------------------------------------

    passed_count = sum(
        row["result"] == "PASS"
        for row in results
    )

    failed_count = len(results) - passed_count

    average_time = (
        sum(row["response_time_seconds"] for row in results)
        / len(results)
    )

    # -------------------------------------------------
    # Create test report
    # -------------------------------------------------

    with open(REPORT_FILE, "w", encoding="utf-8") as file:

        file.write("# Multi Capability Assistant - Test Report\n\n")

        file.write(
            f"- Run date/time: {datetime.now().isoformat(timespec='seconds')}\n"
        )

        file.write(f"- Total scenarios: {len(results)}\n")
        file.write(f"- Passed: {passed_count}\n")
        file.write(f"- Failed: {failed_count}\n")

        file.write(
            f"- Average response time: {average_time:.3f} seconds\n\n"
        )

        file.write(
            "| # | Scenario | Tools expected | Result | Time (s) |\n"
        )

        file.write(
            "|---:|---|---|---|---:|\n"
        )

        for row in results:

            file.write(
                f"| {row['scenario']} | {row['name']} | "
                f"{row['expected_tools']} | {row['result']} | "
                f"{row['response_time_seconds']:.3f} |\n"
            )

        file.write("\n## Actual responses\n\n")

        for row in results:

            file.write(
                f"### {row['scenario']}. {row['name']}\n\n"
            )

            file.write(
                f"- Result: **{row['result']}**\n"
            )

            file.write(
                f"- Response: {row['actual_response']}\n"
            )

            if row["error"]:
                file.write(
                    f"- Error: {row['error']}\n"
                )

            file.write("\n")

        file.write(
            "## Notes\n\n"
            "- Tool column records the expected tool path for each scenario. "
            "Confirm actual tool invocation in the FastAPI/Ollama terminal logs.\n"
            "- A failed scenario must be investigated and rerun after a fix.\n"
            "- Do not report a failure as fixed until the rerun passes.\n"
        )

    # -------------------------------------------------
    # Display final results
    # -------------------------------------------------

    print("\nCompleted:", len(results), "scenarios")

    print("PASS:", passed_count, "| FAIL:", failed_count)

    print(
        f"Average response time: {average_time:.3f} seconds"
    )

    print("Saved:", RESULTS_FILE)
    print("Saved:", REPORT_FILE)

    print("\nScenario summary:")

    for row in results:

        print(
            f"{row['scenario']:>2}. {row['name']}: "
            f"{row['result']} "
            f"({row['response_time_seconds']:.3f}s)"
        )


if __name__ == "__main__":
    main()
