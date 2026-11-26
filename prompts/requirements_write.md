Turn the brief and clarification answers into structured assistant requirements.
Use the extracted topics below as the authoritative subject list. Preserve
every brief topic in `must_answer`, followed by document subject areas, with
duplicates removed and no more than eight topics total. Brief topics must come
first. Never remove or reword away a brief topic because the inventory may not
cover it; deciding answerability is the later groundability stage. Do not
mention coverage in `must_answer`.

Requirements:
- `scope`, `audience`, and `tone` describe the requested assistant behavior.
- `must_answer` contains only short subject-matter topic phrases of at most
  eight words each. Use the extracted brief topics first and then document
  subject areas. Do not phrase topics as questions or statements about the
  assistant.
- `must_refuse` contains only topics the brief or clarification answers say to
  decline, plus clearly out-of-scope requests such as legal advice. Never put a
  topic in `must_refuse` merely because it appears absent from the documents.
  Keep this list short and specific, and do not contradict `must_answer`.
- `assumptions` contains only genuinely assumed assistant-behavior decisions,
  one concise line per decision. Do not copy questions or answers from the
  clarification Q&A into this field.
- `open_gaps` records unresolved decisions or information needs.

Do not invent company policy facts, numbers, systems, procedures, or topics
unrelated to the brief. Return a JSON object matching the Requirements schema.

Brief:
{brief}

Extracted topics:
{topics}

Document inventory:
{inventory}

Clarification answers:
{qa}
