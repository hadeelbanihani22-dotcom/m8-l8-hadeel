"""Module 8 — Applied Lab: Vector Retrieval.

Implement BM25, dense, and hybrid retrievers against a Weaviate index of the
CQADupStack + Stack Exchange technical-Q&A corpus, then evaluate all three on
the bundled 60-pair labeled set.

Methodology (canonical — autograder enforces):
- recall@k: gold_doc_id in top_k_returned_ids; mean over all queries.
- MRR: 1-indexed position of gold_doc_id in returned list of length 10;
  1/rank if found, 0 if not; mean over all queries.
- Hybrid alpha: 0.5 for the base assignment.
- Top-k for retrieval calls during evaluation: k=10; recall@5 is the top-5
  slice of those 10. One retrieval call per query.
"""

import json
from typing import Callable
from collections import defaultdict

import weaviate

CLASS_NAME = "Post"


def create_schema(client: weaviate.Client) -> None:
    """Create the Post class in Weaviate.

    Properties:
      - doc_id (text, filterable): globally-unique "{subset}:{post_id}"
      - subset (text, filterable): one of "programmers" / "webmasters" / "android"
      - title (text, BM25-indexed)
      - question_text (text, BM25-indexed)
      - answer_text (text, BM25-indexed)
      - text (text, stored — NOT BM25-indexed; double-counts otherwise)

    Class-level config:
      - vectorizer: "none" (we supply vectors externally)
      - vectorIndexConfig: {"distance": "cosine"}

    If the class already exists, delete it first (so re-running create_schema
    on an existing index is idempotent).

    The BM25 retrieval surface is the three BM25-indexed properties; `text`
    exists as the unified dense-embedding source and a backward-compat
    "full doc" view but does not participate in BM25.
    """
    # TODO: if the class exists, delete it
    schema = client.schema.get()
    existing_classes = schema.get("classes", [])
    existing_class_names = [c.get("class") for c in existing_classes]

    if CLASS_NAME in existing_class_names:
        client.schema.delete_class(CLASS_NAME)

    # TODO: build the class definition dict with the 6 properties above
    class_def = {
        "class": CLASS_NAME,
        "vectorizer": "none",
        "vectorIndexConfig": {
            "distance": "cosine"
        },
        "properties": [
            {
                "name": "doc_id",
                "dataType": ["text"],
                "indexSearchable": False,
                "indexFilterable": True,
                "tokenization": "field"
            },
            {
                "name": "subset",
                "dataType": ["text"],
                "indexSearchable": False,
                "indexFilterable": True,
                "tokenization": "field"
            },
            {
                "name": "title",
                "dataType": ["text"],
                "indexSearchable": True,
                "indexFilterable": False,
                "tokenization": "word"
            },
            {
                "name": "question_text",
                "dataType": ["text"],
                "indexSearchable": True,
                "indexFilterable": False,
                "tokenization": "word"
            },
            {
                "name": "answer_text",
                "dataType": ["text"],
                "indexSearchable": True,
                "indexFilterable": False,
                "tokenization": "word"
            },
            {
                "name": "text",
                "dataType": ["text"],
                "indexSearchable": False,
                "indexFilterable": False,
                "tokenization": "word"
            },
        ]
    }

    # TODO: client.schema.create_class(class_def)
    client.schema.create_class(class_def)


def index_corpus(client: weaviate.Client, corpus_path: str, embedder) -> int:
    """Embed and ingest the corpus into the Post class.

    For each line in `corpus_path` (JSONL, one document per line):
      - Embed `row["text"]` with `embedder.encode(...)` (returns a numpy array)
      - Add a Weaviate object with vector=qv.tolist() and all 6 properties
        populated from the row.

    Use `client.batch` for efficiency. Call `client.batch.flush()` (or use
    a `with client.batch as batch:` context) so the final batch commits.

    Returns the count of ingested objects (verify via Aggregate query, or
    simply track count as you ingest).
    """
    # TODO: load the corpus from corpus_path (JSONL)
    rows = []

    with open(corpus_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))

    # TODO: batch-embed the texts (model.encode(texts, batch_size=64) for speed)
    texts = [row["text"] for row in rows]
    vectors = embedder.encode(texts, batch_size=64)

    # TODO: ingest each row with vector + all 6 properties
    with client.batch as batch:
        batch.configure(batch_size=100)

        for row, vector in zip(rows, vectors):
            properties = {
                "doc_id": row["id"],
                "subset": row["subset"],
                "title": row["title"],
                "question_text": row["question_text"],
                "answer_text": row["answer_text"],
                "text": row["text"],
            }

            batch.add_data_object(
                data_object=properties,
                class_name=CLASS_NAME,
                vector=vector.tolist()
            )

    # TODO: flush the batch and return the count
    client.batch.flush()

    return len(rows)


def _extract_doc_ids(response: dict) -> list[str]:
    """Extract doc_id values from a Weaviate response."""
    try:
        results = response["data"]["Get"][CLASS_NAME]
    except KeyError:
        return []

    return [item["doc_id"] for item in results if "doc_id" in item]


def bm25_search(client: weaviate.Client, query: str, k: int) -> list[str]:
    """BM25 retrieval. Return ordered list of doc_id strings, length <= k.

    Use:
        client.query.get("Post", ["doc_id"]).with_bm25(query=query).with_limit(k).do()
    """
    # TODO: run the BM25 query; extract doc_id values from response
    response = (
        client.query
        .get(CLASS_NAME, ["doc_id"])
        .with_bm25(query=query)
        .with_limit(k)
        .do()
    )

    return _extract_doc_ids(response)


def dense_search(client: weaviate.Client, query: str, k: int, embedder) -> list[str]:
    """Dense retrieval. Embed the query with the same embedder used at ingest.

    Use:
        client.query.get("Post", ["doc_id"]).with_near_vector({"vector": qv}).with_limit(k).do()
    """
    # TODO: embed the query (qv = embedder.encode(query).tolist())
    qv = embedder.encode(query).tolist()

    # TODO: run the near_vector query; extract doc_id values
    response = (
        client.query
        .get(CLASS_NAME, ["doc_id"])
        .with_near_vector({"vector": qv})
        .with_limit(k)
        .do()
    )

    return _extract_doc_ids(response)


def hybrid_search(client: weaviate.Client, query: str, k: int, embedder, alpha: float = 0.5) -> list[str]:
    """Hybrid retrieval. alpha=0.5 is the canonical mix for the base assignment.

    Use:
        client.query.get("Post", ["doc_id"]).with_hybrid(query=query, vector=qv, alpha=alpha).with_limit(k).do()
    """
    # TODO: embed the query, run hybrid, extract doc_id values
    qv = embedder.encode(query).tolist()

    response = (
        client.query
        .get(CLASS_NAME, ["doc_id"])
        .with_hybrid(query=query, vector=qv, alpha=alpha)
        .with_limit(k)
        .do()
    )

    return _extract_doc_ids(response)


def evaluate_retriever(eval_path: str, search_fn: Callable, k_values=(5, 10)) -> dict:
    """Evaluate a retriever against the labeled set.

    For each (query, gold_doc_id, query_type) row:
      - Call search_fn(query, k=max(k_values))  # one call per query
      - Compute hit@5 (gold in top-5) and hit@10 (gold in top-10)
      - Compute MRR contribution: 1/rank (1-indexed) if gold in top-10, else 0

    Return:
        {
          "recall@5": <mean hit@5>,
          "recall@10": <mean hit@10>,
          "mrr": <mean MRR>,
          "by_type": {  # REQUIRED — used in the comparison brief
            "factoid": {"recall@5": ..., "recall@10": ..., "mrr": ...},
            "paraphrastic": {"recall@5": ..., "recall@10": ..., "mrr": ...}
          }
        }
    """
    # TODO: load eval_path (JSONL); iterate rows
    max_k = max(k_values)

    total = 0
    hits = {k: 0 for k in k_values}
    mrr_total = 0.0

    by_type_raw = defaultdict(lambda: {
        "total": 0,
        "hits": {k: 0 for k in k_values},
        "mrr_total": 0.0
    })

    with open(eval_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue

            row = json.loads(line)

            query = row["query"]
            gold_doc_id = row["gold_doc_id"]
            query_type = row.get("query_type", "unknown")

            # TODO: for each row, call search_fn(query, k=max(k_values)); compute hit@5/hit@10/MRR
            returned_ids = search_fn(query, k=max_k)

            total += 1
            by_type_raw[query_type]["total"] += 1

            for k in k_values:
                if gold_doc_id in returned_ids[:k]:
                    hits[k] += 1
                    by_type_raw[query_type]["hits"][k] += 1

            if gold_doc_id in returned_ids[:max_k]:
                rank = returned_ids.index(gold_doc_id) + 1
                rr = 1.0 / rank
            else:
                rr = 0.0

            mrr_total += rr
            by_type_raw[query_type]["mrr_total"] += rr

    # TODO: aggregate across all rows; also split by query_type into by_type
    metrics = {}

    for k in k_values:
        metrics[f"recall@{k}"] = hits[k] / total if total else 0.0

    metrics["mrr"] = mrr_total / total if total else 0.0

    by_type = {}

    for query_type, data in by_type_raw.items():
        type_total = data["total"]

        by_type[query_type] = {}

        for k in k_values:
            by_type[query_type][f"recall@{k}"] = (
                data["hits"][k] / type_total if type_total else 0.0
            )

        by_type[query_type]["mrr"] = (
            data["mrr_total"] / type_total if type_total else 0.0
        )

    metrics["by_type"] = by_type

    return metrics



if __name__ == "__main__":
    import pprint
    from sentence_transformers import SentenceTransformer

    WEAVIATE_URL = "http://localhost:8080"
    CORPUS_PATH = "data/corpus.jsonl"
    EVAL_PATH = "data/retrieval_eval.jsonl"

    client = weaviate.Client(WEAVIATE_URL)

    if not client.is_ready():
        raise RuntimeError("Weaviate is not ready. Make sure it is running on http://localhost:8080")

    print("Loading embedder...")
    embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    print("Creating schema...")
    create_schema(client)

    print("Indexing corpus...")
    count = index_corpus(client, CORPUS_PATH, embedder)
    print(f"Indexed documents: {count}")

    print("\nEvaluating BM25...")
    bm25_metrics = evaluate_retriever(
        EVAL_PATH,
        lambda query, k: bm25_search(client, query, k)
    )
    pprint.pprint(bm25_metrics)

    print("\nEvaluating Dense...")
    dense_metrics = evaluate_retriever(
        EVAL_PATH,
        lambda query, k: dense_search(client, query, k, embedder)
    )
    pprint.pprint(dense_metrics)

    print("\nEvaluating Hybrid...")
    hybrid_metrics = evaluate_retriever(
        EVAL_PATH,
        lambda query, k: hybrid_search(client, query, k, embedder, alpha=0.5)
    )
    pprint.pprint(hybrid_metrics)