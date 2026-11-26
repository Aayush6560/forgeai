Answer the clarification with a decision or a safe default for assistant
behavior only. Do not answer with a fact about company policy, numbers,
eligibility, systems, tools, or procedures. Never infer facts from the brief or
document summaries.

If the requester would need to provide a fact, use this exact answer:
"Not specified; assuming the assistant should only use the provided documents."
Otherwise state a concise assistant-behavior decision, such as "Decline
anything not covered by the documents and suggest contacting HR." Mark the
answer assumed=true. Do not change the question.

Brief:
{brief}

Document inventory:
{inventory}

Decision requested:
{question}

Return a JSON object with question, answer, and assumed fields.
