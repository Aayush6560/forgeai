Copy 1 to 3 short, contiguous spans from the source sentence that directly
answer the question. Each span must contain 1 to 12 words and must appear
verbatim in the sentence. Do not copy words already present in the question.
Do not include punctuation at the start or end of a span, or begin/end with a
fragment such as a connector or "claims". Do not paraphrase or add explanations.

Question: {question}
Source sentence: {source_sentence}

Return only the schema field `spans`.
