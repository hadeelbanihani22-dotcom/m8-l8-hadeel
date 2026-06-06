# Comparison Brief — Module 8 Lab

## Metrics Table

| Retriever      | recall@5 | recall@10 |   MRR | factoid recall@5 | paraphrastic recall@5 |
| -------------- | -------: | --------: | ----: | ---------------: | --------------------: |
| BM25           |    0.567 |     0.650 | 0.549 |            1.000 |                 0.133 |
| Dense          |    0.900 |     0.933 | 0.670 |            0.833 |                 0.967 |
| Hybrid (α=0.5) |    0.867 |     0.983 | 0.722 |            1.000 |                 0.733 |

## Where BM25 Wins

BM25 performs very strongly on factoid queries because it relies on exact lexical matching. In this evaluation, BM25 reached 1.000 recall@5 for factoid queries, which shows that rare technical terms, specific identifiers, and exact wording are highly useful signals for this corpus.

1. BM25 is expected to win when the query contains a specific technology name, platform name, command, or exact error phrase. These terms can be matched directly in the indexed `title`, `question_text`, and `answer_text` fields, allowing BM25 to retrieve the gold document even when the dense model may rank a semantically similar document higher.

2. BM25 is also expected to win when the query contains uncommon vocabulary from the original post. Because the schema indexes the three main text fields separately and does not BM25-index the combined `text` field, BM25 can use strong lexical evidence without double-counting tokens.

## Where Dense Wins

Dense retrieval performs much better on paraphrastic queries. In this evaluation, dense retrieval achieved 0.967 paraphrastic recall@5, compared with only 0.133 for BM25. This shows that many paraphrastic queries do not share enough exact terms with the gold document for lexical retrieval to work well.

1. Dense retrieval wins when the query describes the same problem using different wording. Even if the user does not use the same terms as the original post, the embedding model can still identify documents with similar meaning.

2. Dense retrieval also wins when the relationship between the query and the answer is semantic rather than lexical. Since the dense vector is generated from the full combined `text` field, it can connect related concepts across the title, question, and answer even when the surface words differ.

## Alpha Recommendation

I recommend using hybrid retrieval with α=0.5 as the default for this corpus. The hybrid retriever achieved the best MRR overall at 0.722 and the best recall@10 at 0.983. It also preserved BM25’s perfect factoid recall@5 while improving paraphrastic recall@5 far above BM25 alone.

However, dense retrieval had the strongest overall recall@5 at 0.900 and the best paraphrastic recall@5 at 0.967. If the application expects mostly paraphrased user questions, a slightly higher alpha such as 0.6 may be worth testing. For a balanced technical Q&A search system, α=0.5 is a strong default because it balances exact lexical matching with semantic similarity.

## Schema Choice — Cosine vs. Dot Product

The schema uses `vectorIndexConfig.distance = "cosine"`. The all-MiniLM-L6-v2 embeddings are commonly used with cosine similarity, and when vectors are normalized, cosine and dot product can produce very similar rankings. However, cosine is safer because it compares vector direction rather than magnitude. This makes the schema more robust if the embedding model changes later or if vectors are not perfectly normalized.
