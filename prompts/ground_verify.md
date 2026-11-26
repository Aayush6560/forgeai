Read the passage and topic below. Is there a sentence in this passage that
states something about "{topic}"?

Mark `supported=true` when the passage states a concrete fact about the topic.
The passage does not need to answer every possible question about the topic.
Use `partial=true` only when the passage touches the topic loosely or gives
incomplete related information. If it says nothing concrete or relevant, set
both `supported` and `partial` to false and use an empty quote.

When supported or partial, copy one complete supporting sentence exactly from
the passage, including its punctuation. Never paraphrase, combine sentences, or
use outside knowledge.

Example — supported:
Topic: leave policy
Passage: Employees receive 24 days of paid annual leave.
Response: {{"supported": true, "partial": false, "quote": "Employees receive 24 days of paid annual leave."}}

Example — unsupported:
Topic: bonus amount
Passage: Flights over 6 hours may be booked in premium economy.
Response: {{"supported": false, "partial": false, "quote": ""}}

Topic:
{topic}

Passage:
{passage}

Return a JSON object with `supported`, `partial`, and `quote` fields.
