Decide whether the specified tool is necessary for the agent to answer at least
one `must_answer` topic. Ask: "Would the agent fail to answer a must_answer
topic without this tool? Quote the requirement that needs it."

Mark `necessary=true` only when removing the tool would prevent a required
answer and quote exact text from the brief or requirements that demonstrates
the need. If the tool is merely convenient, or no exact supporting quote exists,
mark it false. Do not invent requirements or quotes.

Brief:
{brief}

Requirements:
{requirements}

Must-answer topics:
{must_answer}

Tool manifest:
{tool_manifest}

Return `necessary`, `requirement_quote`, and a concise `rationale` as a
schema-constrained response.
