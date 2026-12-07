
"""Compare weak, zero-shot and few-shot ticket classification."""

from pathlib import Path

import pandas as pd
import mock_llm

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from llm_client import call_llm


VALID_LABELS = [
    "billing",
    "signal",
    "plan_change",
    "cancellation"
]

TICKETS_FILE = "data/raw/tickets.csv"
EXAMPLES_FILE = "data/raw/few_shot_examples.csv"
OUTPUT_FILE = "outputs/ticket_classification.csv"


def your_function(prompt_value):
    """Convert LangChain messages to API messages and call the LLM."""
    role_mapping = {
        "system": "system",
        "human": "user",
        "ai": "assistant"
    }

    messages = []

    for message in prompt_value.to_messages():
        messages.append({
            "role": role_mapping[message.type],
            "content": message.content
        })

    return call_llm(messages)


def make_chain(system_prompt):
    """Build the required LangChain prompt and output pipeline."""
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "Ticket: {ticket}")
    ])

    return prompt | your_function | StrOutputParser()


def build_few_shot_prompt(examples):
    """Add the 13 supplied examples to the strong system prompt."""
    strong_prompt = """TICKET CLASSIFIER

Role: You are a customer support ticket classification assistant.

Task: Classify the customer's ticket into exactly one of these four allowed labels:
billing
signal
plan_change
cancellation

Respond with only the label.
Do not create new labels."""

    example_text = []

    for _, example in examples.iterrows():
        example_text.append(
            f"Ticket: {example['text']}\nLabel: {example['label']}"
        )

    return strong_prompt + "\n\n" + "\n\n".join(example_text)


def run_classifier(chain, tickets):
    """Reset the mock, run all tickets and count recovered HTTP 429 responses."""
    original_post = mock_llm.post
    recovered_429 = 0
    predictions = []

    mock_llm.reset()

    def counted_post(*args, **kwargs):
        """Count rate-limited responses returned by the mock."""
        nonlocal recovered_429

        response = original_post(*args, **kwargs)

        if response.status_code == 429:
            recovered_429 += 1

        return response

    mock_llm.post = counted_post

    try:
        for ticket in tickets:
            predictions.append(
                chain.invoke({"ticket": ticket}).strip()
            )
    finally:
        mock_llm.post = original_post

    return predictions, recovered_429


def report(name, predictions, actual):
    """Print valid-label count, correct count and accuracy."""
    valid_count = sum(p in VALID_LABELS for p in predictions)
    correct_count = sum(
        p == a for p, a in zip(predictions, actual)
    )
    accuracy = correct_count / len(actual) * 100

    print(f"\n{name}")
    print("Valid labels:", valid_count, "/", len(actual))
    print("Correct:", correct_count, "/", len(actual))
    print(f"Accuracy: {accuracy:.2f}%")

    return valid_count, correct_count, accuracy


def main():
    """Load ticket data, run three prompt strategies and save predictions."""
    tickets_df = pd.read_csv(TICKETS_FILE)
    examples_df = pd.read_csv(EXAMPLES_FILE)

    tickets_df = tickets_df[
        tickets_df["text"].astype(str).str.strip() != "..."
    ].copy().reset_index(drop=True)

    print("Readable tickets:", len(tickets_df))
    print("Few-shot examples:", len(examples_df))

    weak_prompt = "TICKET CLASSIFIER. Classify the ticket."

    strong_prompt = """TICKET CLASSIFIER

Role: You are a customer support ticket classification assistant.

Task: Classify the customer's ticket into exactly one of these four allowed labels:
billing
signal
plan_change
cancellation

Respond with only the label.
Do not create new labels."""

    few_shot_prompt = build_few_shot_prompt(examples_df)

    weak_chain = make_chain(weak_prompt)
    zero_chain = make_chain(strong_prompt)
    few_chain = make_chain(few_shot_prompt)

    weak_predictions, weak_429 = run_classifier(
        weak_chain, tickets_df["text"].tolist()
    )

    zero_predictions, zero_429 = run_classifier(
        zero_chain, tickets_df["text"].tolist()
    )

    few_predictions, few_429 = run_classifier(
        few_chain, tickets_df["text"].tolist()
    )

    actual = tickets_df["true_category"].tolist()

    report("WEAK", weak_predictions, actual)
    report("ZERO-SHOT", zero_predictions, actual)
    report("FEW-SHOT", few_predictions, actual)

    print("\nRecovered rate limits:")
    print("Weak:", weak_429)
    print("Zero-shot:", zero_429)
    print("Few-shot:", few_429)

    output = pd.DataFrame({
        "ticket_id": tickets_df["ticket_id"],
        "true_category": tickets_df["true_category"],
        "zero_shot": zero_predictions,
        "few_shot": few_predictions
    })

    Path("outputs").mkdir(exist_ok=True)
    output.to_csv(OUTPUT_FILE, index=False)

    print("\nSaved:", OUTPUT_FILE)

    wrong = output[
        output["few_shot"] != output["true_category"]
    ]

    print("\nFew-shot errors:")
    print(wrong.to_string(index=False))


if __name__ == "__main__":
    main()
