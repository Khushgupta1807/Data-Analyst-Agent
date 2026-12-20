"""Run local embedding checks on synthetic passages and multi-document questions."""

from retrieval import retrieve

EXAMPLES = [
    (
        "Why did shipping become expensive?",
        "Freight charges rose after a fuel surcharge.",
    ),
    (
        "What lowered employee turnover?",
        "Staff retention improved with flexible working hours.",
    ),
    ("Why did revenue rise?", "Higher sales came from new customers."),
    (
        "What delayed production?",
        "Factory operations stopped during equipment repairs.",
    ),
    (
        "How did the company reduce electricity use?",
        "Solar panels cut grid power consumption.",
    ),
]


def evaluate():
    passages = [
        ("fixture", page, passage) for page, (_, passage) in enumerate(EXAMPLES, 1)
    ]
    ranks = []
    for expected, (query, _) in enumerate(EXAMPLES, 1):
        hits = retrieve(passages, query)
        rank = next((i for i, hit in enumerate(hits, 1) if hit[1] == expected), None)
        ranks.append(rank)
    print("Ranks", ranks)
    print("Top-1 accuracy", ranks.count(1) / len(ranks))
    print("Mean reciprocal rank", sum(1 / rank for rank in ranks if rank) / len(ranks))

    import pymupdf

    from rag.search import DocumentCache

    docs = []
    for name, text in [
        ("sales.pdf", "Revenue rose 18 percent due to higher retail demand."),
        ("cost.pdf", "Profit fell because freight costs increased by 24 percent."),
        ("other.pdf", "Staff retention improved with flexible working hours."),
    ]:
        with pymupdf.open() as pdf:
            pdf.new_page().insert_text((50, 50), text)
            docs.append((name, pdf.tobytes()))
    cache = DocumentCache()
    hits = cache.search(docs, "Why did revenue grow while profit fell?")
    print(
        "Two-document source set correct",
        {hit[0] for hit in hits} == {"sales.pdf", "cost.pdf"},
    )
    for question in ("What was the dividend payout?", "How many employees were hired?"):
        print(question, "Passages returned", len(cache.search(docs, question)))


if __name__ == "__main__":
    evaluate()
