Topic: {topic}

Sentence: {sentence}

Does this sentence state a concrete fact about the topic? Answer yes or no.
Return `states_something_about_topic=true` for yes and false for no. Judge only
the sentence; do not infer facts from other sentences or outside knowledge.

Example — yes:
Topic: annual leave
Sentence: Employees receive 24 days of paid annual leave.
Response: {{"states_something_about_topic": true}}

Example — no:
Topic: bonus amount
Sentence: Flights over 6 hours may be booked in premium economy.
Response: {{"states_something_about_topic": false}}

Return only the `states_something_about_topic` field as a schema-constrained
response.
