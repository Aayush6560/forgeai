Write one polite, generic refusal sentence that can be reused for out-of-scope
requests, unsupported questions, and topics the assistant must refuse. Do not
name or describe any specific must-refuse topic. State that the available
documents do not cover the requested information and suggest the next step
described by the requirements. Do not invent a policy or contact.
Do not use square brackets, braces, angle brackets, the phrase "specific topic",
or X/Y placeholders.

Do not use any of these banned topic words or phrases:
{banned_words}

Do not name any document file or heading:
{document_labels}

Suggested next step:
{next_step}

Brief:
{brief}

Requirements:
{requirements}

Evidence status:
{grounds}

Document inventory:
{inventory}

Keep the template under 40 words. Return only the refusal_template field as a
schema-constrained response.

{retry_instruction}
