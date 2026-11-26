Extract the subjects needed for assistant requirements from the brief and
document inventory.

1. `brief_topics`: list EVERY distinct subject the brief explicitly asks the
assistant to handle. Use short noun phrases of at most eight words each, keeping
the brief's wording wherever possible. Do not infer extra topics or remove a
requested topic because the inventory may not cover it.
2. `document_topics`: separately list the main subject areas of EACH document.
Return one entry per inventory path, with that document's path and its short
noun-phrase topics. Use only subjects supported by that document's inventory
entry.

Do not include coverage judgments, assistant behavior, questions, policy facts,
or descriptions of what the documents do not contain. Preserve distinct topics
even when they are related. Return JSON matching:
{{"brief_topics": ["..."], "document_topics": [{{"path": "...", "topics": ["..."]}}]}}

Brief:
{brief}

Document inventory:
{inventory}
