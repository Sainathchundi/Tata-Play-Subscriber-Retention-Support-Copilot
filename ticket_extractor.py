
import os
import json
import pandas as pd
import mock_llm
import llm_client
from typing import Optional, Literal
from pydantic import BaseModel, Field, ValidationError
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage, HumanMessage

class TicketRecord(BaseModel):
    subscriber_id: Optional[str] = None

    category: Literal[
        "billing",
        "signal",
        "plan_change",
        "cancellation",
        "other"
    ]

    urgency: int = Field(ge=1, le=5)

    wants_refund: bool
print("\n--- PYDANTIC VALIDATION DEMONSTRATION ---")
valid_record = TicketRecord(
    subscriber_id="TP00010",
    category="billing",
    urgency="3",
    wants_refund=True
)

print("String urgency converted:", valid_record.urgency)
print("Converted type:", type(valid_record.urgency).__name__)

try:
    TicketRecord(
        subscriber_id="TP00010",
        category="billing",
        urgency=9,
        wants_refund=False
    )
except ValidationError as error:
    print("\nInvalid urgency:")
    for item in error.errors():
        print("Field:", item["loc"][0])
        print("Error type:", item["type"])
try:
    TicketRecord(
        subscriber_id="TP00010",
        category="refund",
        urgency=3,
        wants_refund=True
    )
except ValidationError as error:
    print("\nInvalid category:")
    for item in error.errors():
        print("Field:", item["loc"][0])
        print("Error type:", item["type"])

def build_extraction_chain():

    parser = PydanticOutputParser(
        pydantic_object=TicketRecord
    )

    system_message = """
TICKET EXTRACTOR

Extract the required fields from the customer ticket.
Return only a JSON object that follows the required schema.

{format_instructions}
"""

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_message),

        ("human", "{ticket}"),
        MessagesPlaceholder(
            variable_name="retry_messages",
            optional=True
        )
    ])
    prompt = prompt.partial(
        format_instructions=parser.get_format_instructions()
    )
    def your_function(prompt_value):

        messages = []

        for message in prompt_value.to_messages():

            if message.type == "system":
                role = "system"

            elif message.type == "human":
                role = "user"

            elif message.type == "ai":
                role = "assistant"

            else:
                continue

            messages.append({
                "role": role,
                "content": message.content
            })

        return llm_client.call_llm(
            messages,
            temperature=0.0,
            max_tokens=300
        )

    chain = prompt | your_function | parser

    return chain

def extract_one_ticket(chain, ticket_text):

    retry_messages = []

    first_failure_type = None

    for attempt in range(1, 4):

        try:
            record = chain.invoke({
                "ticket": ticket_text,
                "retry_messages": retry_messages
            })

            return {
                "status": "valid",
                "attempts": attempt,
                "record": record,
                "first_failure_type": first_failure_type
            }

        except OutputParserException as error:

            raw_reply = error.llm_output or ""

            if attempt == 1:

                try:
                    json.loads(raw_reply)

                    first_failure_type = "schema_validation"

                except (json.JSONDecodeError, TypeError):

                    first_failure_type = "invalid_json"

        
            if attempt == 3:

                return {
                    "status": "manual_review",
                    "attempts": attempt,
                    "record": None,
                    "first_failure_type": first_failure_type
                }
            retry_messages.append(
                AIMessage(content=raw_reply)
            )

            retry_messages.append(
                HumanMessage(
                    content=f"VALIDATION ERROR: {error}"
                )
            )
    return {
        "status": "manual_review",
        "attempts": 3,
        "record": None,
        "first_failure_type": first_failure_type
    }
def run_all_tickets():

    tickets = pd.read_csv("/workspaces/Tata-Play-Subscriber-Retention-Support-Copilot/data/raw/tickets.csv")

    print("\nTicket file columns:", tickets.columns.tolist())
    print("Total tickets:", len(tickets))
    if "ticket_id" not in tickets.columns:
        raise ValueError("tickets.csv must contain ticket_id")

    if "ticket_text" in tickets.columns:
        text_column = "ticket_text"
    elif "ticket" in tickets.columns:
        text_column = "ticket"
    elif "text" in tickets.columns:
        text_column = "text"
    else:
        raise ValueError(
            "Could not find ticket text column. "
            "Check the printed CSV columns."
        )
    mock_llm.reset()
    rate_limit_count = {"recovered": 0}

    original_post = mock_llm.post

    def counted_post(*args, **kwargs):

        response = original_post(*args, **kwargs)

        if response.status_code == 429:
            rate_limit_count["recovered"] += 1

        return response

    mock_llm.post = counted_post

    results = []

    try:

        chain = build_extraction_chain()
        for _, row in tickets.iterrows():

            ticket_id = row["ticket_id"]
            ticket_text = str(row[text_column])

            result = extract_one_ticket(
                chain,
                ticket_text
            )
            results.append({
                "ticket_id": ticket_id,
                "status": result["status"],
                "attempts": result["attempts"],
                "record": result["record"],
                "first_failure_type": result["first_failure_type"]
            })

    finally:
        mock_llm.post = original_post

    os.makedirs("outputs", exist_ok=True)

    output_path = "outputs/ticket_extractions.jsonl"

    with open(output_path, "w", encoding="utf-8") as file:

        for item in results:

            record = item["record"]

            output_item = {
                "ticket_id": item["ticket_id"],
                "status": item["status"],
                "attempts": item["attempts"],
                "record": (
                    json.loads(record.model_dump_json())
                    if record is not None
                    else None
                )
            }

            file.write(
                json.dumps(output_item) + "\n"
            )

    print("\nSaved:", output_path)

    return results, rate_limit_count["recovered"]

def report_results(results, recovered_429):

    total = len(results)

    first_attempt_valid = sum(
        1 for item in results
        if item["status"] == "valid"
        and item["attempts"] == 1
    )

    valid_after_retry = sum(
        1 for item in results
        if item["status"] == "valid"
        and item["attempts"] > 1
    )

    manual_review = sum(
        1 for item in results
        if item["status"] == "manual_review"
    )
    invalid_json = sum(
        1 for item in results
        if item.get("first_failure_type") == "invalid_json"
    )

    schema_errors = sum(
        1 for item in results
        if item.get("first_failure_type") == "schema_validation"
    )
    valid_records = [
        item["record"]
        for item in results
        if item["record"] is not None
    ]

    refund_true = sum(
        1 for record in valid_records
        if record.wants_refund is True
    )

    null_subscriber = sum(
        1 for record in valid_records
        if record.subscriber_id is None
    )

    print("\n--- EXTRACTION RESULTS ---")

    print("Total tickets:", total)
    print("Valid on first attempt:", first_attempt_valid)
    print("Valid after retry:", valid_after_retry)
    print("Manual review:", manual_review)

    print("\n--- FIRST ATTEMPT FAILURES ---")

    print("Total first-attempt failures:", invalid_json + schema_errors)
    print("Invalid JSON:", invalid_json)
    print("Schema validation errors:", schema_errors)

    print("\n--- ADDITIONAL RESULTS ---")

    print("Recovered 429 responses:", recovered_429)
    print("Valid records:", len(valid_records))
    print("Wants refund = True:", refund_true)
    print("Null subscriber_id:", null_subscriber)
if __name__ == "__main__":

    results, recovered_429 = run_all_tickets()

    report_results(
        results,
        recovered_429
    )
