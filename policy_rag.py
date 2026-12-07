
import os
import re
import glob
import pandas as pd
import chromadb
from chromadb.utils import embedding_functions

import mock_llm


# =====================================================
# PART A: CHUNKING
# =====================================================

def chunk_text(text, size=400, overlap=60):

    chunks = []

    step = size - overlap

    for start in range(0, len(text), step):

        if start + overlap >= len(text):
            break

        chunk = text[start:start + size]

        chunks.append(chunk)

    return chunks


def load_policies(size=400, overlap=60):

    documents = []
    metadatas = []
    ids = []

    files = sorted(glob.glob("data/policies/*.txt"))

    for file in files:

        with open(file, "r", encoding="utf-8") as f:
            text = f.read()

        source = os.path.basename(file)

        chunks = chunk_text(text, size, overlap)

        print(source, ":", len(chunks), "chunks")

        for i, chunk in enumerate(chunks):

            documents.append(chunk)

            metadatas.append({
                "source": source,
                "chunk": i
            })

            ids.append(f"{source}_{i}")

    return documents, metadatas, ids

client = chromadb.Client()

def build_collection(size=400, overlap=60):

    # Create a different name for each chunk configuration
    collection_name = f"policy_{size}_{overlap}"

    # Delete only the previous collection with this same name
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass

    ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )

    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
        embedding_function=ef
    )

    documents, metadatas, ids = load_policies(
        size=size,
        overlap=overlap
    )

    collection.add(
        documents=documents,
        metadatas=metadatas,
        ids=ids
    )

    print("Collection created successfully!")
    print("Total chunks:", collection.count())

    return collection



def retrieve(query, collection, k=3):

    results = collection.query(
        query_texts=[query],
        n_results=k
    )

    output = []

    for i in range(len(results["documents"][0])):

        distance = results["distances"][0][i]

        similarity = 1 - distance

        output.append({
            "source": results["metadatas"][0][i]["source"],
            "similarity": round(similarity, 4),
            "text": results["documents"][0][i]
        })

    return output
def keyword_baseline(question, policy_files):

    stop_words = mock_llm.STOP

    question_words = set(
        re.findall(r"[a-z]+", question.lower())
    ) - stop_words

    scores = {}

    for file in policy_files:

        with open(file, "r", encoding="utf-8") as f:
            text = f.read().lower()

        file_words = set(
            re.findall(r"[a-z]+", text)
        ) - stop_words

        scores[os.path.basename(file)] = len(
            question_words & file_words
        )
    best_file = sorted(
        scores,
        key=lambda x: (-scores[x], x)
    )[0]

    return best_file, scores[best_file]

FALLBACK = "I don't have enough information to answer that."


def call_mock(messages):

    response = mock_llm.post(
        mock_llm.URL,
        headers={
            "Authorization": "Bearer test-key",
            "Content-Type": "application/json"
        },
        json={
            "model": "openai/gpt-4o-mini",
            "messages": messages,
            "temperature": 0,
            "max_tokens": 300
        },
        timeout=30
    )
    if response.status_code == 429:

        response = mock_llm.post(
            mock_llm.URL,
            headers={
                "Authorization": "Bearer test-key",
                "Content-Type": "application/json"
            },
            json={
                "model": "openai/gpt-4o-mini",
                "messages": messages,
                "temperature": 0,
                "max_tokens": 300
            },
            timeout=30
        )

    if response.status_code != 200:
     raise RuntimeError(
        f"Mock API error: {response.status_code} - {response.text}"
    )

    return response.json()["choices"][0]["message"]["content"]


def answer(question, collection, threshold=0.32):

    results = retrieve(question, collection, k=3)

    if not results or results[0]["similarity"] < threshold:

        return FALLBACK, []

    context = "\n\n".join(
        f'[{item["source"]}]\n{item["text"]}'
        for item in results
    )

    system_message = {
        "role": "system",
        "content": (
            "POLICY ASSISTANT. "
            "Answer using only the context below. "
            "If the answer is not available in the context, "
            "say that you do not have enough information."
        )
    }

    user_message = {
        "role": "user",
        "content": f"CONTEXT:\n{context}\nQUESTION:\n{question}"
    }

    result = call_mock([
        system_message,
        user_message
    ])

    sources = list(dict.fromkeys(
        item["source"] for item in results
    ))

    return result, sources
def ungrounded_answer(question):

    messages = [
        {
            "role": "system",
            "content": "POLICY ASSISTANT. Answer the question."
        },
        {
            "role": "user",
            "content": question
        }
    ]

    return call_mock(messages)
def is_answerable(expected_file):

    value = str(expected_file).strip().lower()

    return value not in [
        "", "nan", "none", "null",
        "unanswerable", "not answerable"
    ]


def file_matches(source, expected):

    return os.path.basename(str(source)).lower() == \
           os.path.basename(str(expected)).lower()


def evaluate(collection, eval_df, threshold=0.32):

    records = []

    for _, row in eval_df.iterrows():

        question = row["question"]

        expected = row["expected_file"]

        results = retrieve(question, collection, k=3)

        top1 = results[0] if results else {
            "source": "",
            "similarity": 0
        }

        hit_at_3 = any(
            file_matches(x["source"], expected)
            for x in results
        ) if is_answerable(expected) else False

        grounded, sources = answer(
            question, collection, threshold
        )

        ungrounded = ungrounded_answer(question)

        records.append({
            "question": question,
            "expected_file": expected,
            "top1_source": top1["source"],
            "top1_similarity": top1["similarity"],
            "hit_at_3": hit_at_3,
            "grounded_answer": grounded,
            "ungrounded_answer": ungrounded
        })

    return pd.DataFrame(records)
if __name__ == "__main__":
    collection = build_collection(400, 60)
    eval_df = pd.read_csv("data/raw/policy_eval.csv")

    policy_files = sorted(
        glob.glob("data/policies/*.txt")
    )
    results = evaluate(collection, eval_df)

    results.to_csv(
        "outputs/rag_eval.csv",
        index=False
    )
    answerable = eval_df[
        eval_df["expected_file"].apply(is_answerable)
    ]

    unanswerable = eval_df[
        ~eval_df["expected_file"].apply(is_answerable)
    ]

    evaluated_answerable = results[
        results["expected_file"].apply(is_answerable)
    ]

    evaluated_unanswerable = results[
        ~results["expected_file"].apply(is_answerable)
    ]

    print("\n========== RETRIEVAL RESULTS ==========")

    top3 = evaluated_answerable["hit_at_3"].sum()

    top1 = sum(
        file_matches(a, b)
        for a, b in zip(
            evaluated_answerable["top1_source"],
            evaluated_answerable["expected_file"]
        )
    )

    print("Top-3 correct:", top3, "of", len(answerable))

    print("Top-1 correct:", top1, "of", len(answerable))

    print(
        "Answerable similarity range:",
        evaluated_answerable["top1_similarity"].min(),
        "to",
        evaluated_answerable["top1_similarity"].max()
    )

    print(
        "Unanswerable similarities:",
        evaluated_unanswerable["top1_similarity"].tolist()
    )

    keyword_hits = 0

    for _, row in answerable.iterrows():

        predicted, count = keyword_baseline(
            row["question"], policy_files
        )

        if file_matches(predicted, row["expected_file"]):
            keyword_hits += 1

    print(
        "\nKeyword baseline:",
        keyword_hits,
        "of",
        len(answerable)
    )
    print("\n========== UNGROUNDED ANSWERS ==========")

    print(
        results["ungrounded_answer"].value_counts()
    )
    print("\n========== SMALL CHUNK EXPERIMENT ==========")

    small_collection = build_collection(200, 30)

    print(
        "Small chunk count:",
        small_collection.count()
    )

    print("\nEvaluation completed.")

def compare_chunk_sizes(eval_df):

    large_collection = build_collection(400, 60)
    small_collection = build_collection(200, 30)

    answerable = eval_df[
        eval_df["expected_file"].apply(is_answerable)
    ]

    large_hits = 0
    small_hits = 0

    large_answers = 0
    small_answers = 0

    for _, row in answerable.iterrows():

        question = row["question"]
        expected = row["expected_file"]
        large_results = retrieve(
            question, large_collection, 3
        )

        small_results = retrieve(
            question, small_collection, 3
        )
        if any(
            file_matches(x["source"], expected)
            for x in large_results
        ):
            large_hits += 1

        if any(
            file_matches(x["source"], expected)
            for x in small_results
        ):
            small_hits += 1
        large_answer, _ = answer(
            question, large_collection, 0.32
        )

        small_answer, _ = answer(
            question, small_collection, 0.32
        )

        if large_answer != FALLBACK:
            large_answers += 1

        if small_answer != FALLBACK:
            small_answers += 1

    print("\n400/60 RESULTS")
    print("Correct top-3 policy hits:", large_hits)
    print("Non-fallback grounded answers:", large_answers)

    print("\n200/30 RESULTS")
    print("Correct top-3 policy hits:", small_hits)
    print("Non-fallback grounded answers:", small_answers)

    print("\nChunk counts:")
    print("400/60:", large_collection.count())
    print("200/30:", small_collection.count())
if __name__ == "__main__":
    compare_chunk_sizes(eval_df)
