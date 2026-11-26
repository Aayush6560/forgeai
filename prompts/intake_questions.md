Identify only high-impact decisions the requester must make to configure the
assistant. Questions may concern:
- subject-matter scope,
- intended audience,
- tone,
- what the assistant should decline, or
- when it should escalate or hand off.

Every question must ask the requester to choose or set assistant behavior. It
must explicitly refer to the provided documents and name at least one topic
actually found in the inventory, such as a heading or document summary.

Do not ask for facts, amounts, eligibility details, procedures, or other policy
content that the documents are intended to provide. Do not ask the requester to
repeat information already present in the brief or inventory. For example, ask
"Your documents cover leave and travel. Should the assistant also handle
questions on topics they don't cover, or decline them?" Do not ask "How many
vacation days do employees get?"

Rank valid questions by impact. Return at most five, with the most important
first. Return a JSON object with a questions array. If no meaningful decision
is missing, return an empty array. Do not invent document topics.

Additional decision areas:
{additional_areas}

Questions already generated:
{existing_questions}

When the additional areas say this is a targeted follow-up, ask only about
those areas and do not repeat or paraphrase any question listed above.
Otherwise generate the highest-impact missing decisions as usual.

Brief:
{brief}

Document inventory:
{inventory}
