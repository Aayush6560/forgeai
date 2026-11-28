You check whether an ANSWER states one specific FACT. Reply with JSON only: {"supported": true or false, "quote": "..."}.

Rules:
- supported is true only if the answer clearly states the fact. Paraphrase is fine, but the numbers and the meaning must match.
- If supported is true, quote must be copied EXACTLY from the answer. If false, quote is "".
- Ignore style, length, politeness and any extra information. Judge only this one fact.

Example 1
FACT: 30 calendar days
ANSWER: Notify People Operations at least 30 calendar days before leave begins.
{"supported": true, "quote": "at least 30 calendar days before leave begins"}

Example 2
FACT: 30 calendar days
ANSWER: Notify People Operations as early as practical, and provide your dates.
{"supported": false, "quote": ""}

QUESTION: {question}
FACT: {fact}
ANSWER: {answer}