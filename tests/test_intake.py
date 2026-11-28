"""Offline tests for clarification collection and requirement synthesis."""

from pathlib import Path

import pytest

import forgeai.intake as intake
from forgeai.intake import (
    collect_answers,
    generate_questions,
    run_intake,
    save_requirements,
    write_requirements,
)
from forgeai.llm import FakeLLM
from forgeai.schemas import (
    Brief,
    DocInventoryItem,
    QuestionAnswer,
    Requirements,
    TopicGround,
)


def make_inventory() -> list[DocInventoryItem]:
    """Create inventory facts used by prompt and workflow tests."""
    return [
        DocInventoryItem(
            path="policy.md",
            type="md",
            n_chars=120,
            headings=["Leave Policy", "Travel Policy"],
            summary="The documents describe annual leave and travel rules.",
        )
    ]


def topic_response(
    brief_topics: list[str] | None = None,
    document_topics: list[dict[str, object]] | None = None,
) -> dict[str, object]:
    """Make a scripted topic extraction response for an inventory."""
    return {
        "brief_topics": brief_topics or [],
        "document_topics": document_topics
        if document_topics is not None
        else [{"path": "policy.md", "topics": ["annual leave", "travel"]}],
    }


def test_generated_questions_are_deduplicated_and_capped() -> None:
    """Question output drops blanks and duplicates before enforcing max five."""
    llm = FakeLLM(
        [
            {
                "questions": [
                    (
                        " Your documents cover leave and travel. "
                        "Should travel questions be in scope? "
                    ),
                    (
                        "Your documents cover leave and travel. "
                        "Should travel questions be in scope?"
                    ),
                    " ",
                    "Your documents cover leave and travel. Who should the assistant serve?",
                    "Your documents cover leave and travel. What tone should the assistant use?",
                    (
                        "Your documents cover leave and travel. "
                        "Should the assistant decline questions outside these topics?"
                    ),
                    (
                        "Your documents cover leave and travel. "
                        "When should the assistant escalate to HR?"
                    ),
                    "How many vacation days do employees get?",
                ]
            }
        ]
    )

    questions = generate_questions(
        Brief(text="Answer questions about policy documents."),
        make_inventory(),
        llm,
    )

    assert questions == [
        "Your documents cover leave and travel. Should travel questions be in scope?",
        "Your documents cover leave and travel. Who should the assistant serve?",
        "Your documents cover leave and travel. What tone should the assistant use?",
        (
            "Your documents cover leave and travel. "
            "Should the assistant decline questions outside these topics?"
        ),
        "Your documents cover leave and travel. When should the assistant escalate to HR?",
    ]


def test_generated_fact_questions_are_filtered() -> None:
    """Document references do not make a policy fact request a valid question."""
    questions = generate_questions(
        Brief(
            text=(
                "Answer questions about leave for shore staff, in a friendly tone, "
                "escalate to HR, and keep replies concise."
            )
        ),
        make_inventory(),
        FakeLLM(
            [
                {
                    "questions": [
                        (
                            "Your documents cover leave. How many vacation days "
                            "should the assistant tell employees?"
                        ),
                        (
                            "Your documents cover leave and travel. "
                            "Should the assistant decline questions outside these topics?"
                        ),
                    ]
                }
            ]
        ),
    )

    assert questions == [
        "Your documents cover leave and travel. "
        "Should the assistant decline questions outside these topics?"
    ]


def test_near_duplicate_questions_are_collapsed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Embedding similarity removes a paraphrase of an earlier question."""
    questions_in = [
        "Your documents cover leave. What tone should the assistant use?",
        "Based on the provided documents about leave, what tone should the assistant use?",
        "Your documents cover leave. Should the assistant escalate unresolved questions?",
    ]
    vectors = {
        questions_in[0]: [1.0, 0.0],
        questions_in[1]: [0.99, 0.01],
        questions_in[2]: [0.0, 1.0],
    }
    llm = FakeLLM([{"questions": questions_in}])
    monkeypatch.setattr(
        llm,
        "embed",
        lambda texts, model=None: [vectors[text] for text in texts],
    )

    questions = generate_questions(
        Brief(
            text=(
                "For shore staff, use a friendly tone, escalate to HR, "
                "and keep replies concise."
            )
        ),
        make_inventory(),
        llm,
    )

    assert questions == [questions_in[0], questions_in[2]]


def test_sparse_question_set_gets_priority_decision_followup() -> None:
    """A sparse initial set is supplemented for unanswered configuration areas."""
    llm = FakeLLM(
        [
            {
                "questions": [
                    "Your documents cover leave. Should leave be in scope?"
                ]
            },
            {
                "questions": [
                    "Your documents cover leave. Who should the assistant serve?",
                    "Your documents cover leave. What tone should the assistant use?",
                    "Your documents cover leave. Should the assistant escalate gaps?",
                    "Your documents cover leave. How concise should responses be?",
                ]
            },
        ]
    )

    questions = generate_questions(
        Brief(text="Answer questions using these documents."),
        make_inventory(),
        llm,
    )

    assert len(questions) == 5
    assert any("audience" in question.casefold() or "who should" in question.casefold() for question in questions)
    assert any("tone" in question.casefold() for question in questions)
    assert any("escalate" in question.casefold() for question in questions)
    assert any("concise" in question.casefold() for question in questions)


def test_auto_answers_never_prompt_for_terminal_input(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Auto mode uses the model and never asks for interactive input."""
    def forbidden_prompt(*args: object, **kwargs: object) -> str:
        raise AssertionError("auto mode must not prompt")

    monkeypatch.setattr(intake.Prompt, "ask", forbidden_prompt)
    answers = collect_answers(
        ["Who is the audience?"],
        "auto",
        brief=Brief(text="Answer policy questions."),
        inventory=make_inventory(),
        llm=FakeLLM(
            [
                {
                    "question": "incorrect question",
                    "answer": "Default: the assistant should use only the provided documents.",
                    "assumed": False,
                }
            ]
        ),
    )

    assert answers == [
        QuestionAnswer(
            question="Who is the audience?",
            answer="Default: the assistant should use only the provided documents.",
            assumed=True,
        )
    ]


def test_auto_answer_replaces_invented_policy_facts() -> None:
    """Auto answers containing policy facts are replaced by the safe default."""
    answers = collect_answers(
        ["Your documents cover leave. Should the assistant set leave limits?"],
        "auto",
        brief=Brief(text="Answer leave policy questions."),
        inventory=make_inventory(),
        llm=FakeLLM(
            [
                {
                    "question": "ignored",
                    "answer": "Employees receive 20 days of annual leave.",
                    "assumed": False,
                }
            ]
        ),
    )

    assert answers[0].answer == intake.DEFAULT_AUTO_ANSWER
    assert answers[0].assumed is True


def test_empty_interactive_answer_is_marked_assumed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An empty terminal response is retained as an assumed answer."""
    monkeypatch.setattr(intake.Prompt, "ask", lambda *args, **kwargs: "")

    answers = collect_answers(["Which audience?"], "interactive")

    assert answers == [
        QuestionAnswer(question="Which audience?", answer="", assumed=True)
    ]


def test_answers_file_marks_missing_answers_assumed(tmp_path: Path) -> None:
    """Answers keyed by question text load while omissions are assumed."""
    answers_path = tmp_path / "answers.yaml"
    answers_path.write_text(
        "Who is the audience?: Employees\n",
        encoding="utf-8",
    )

    answers = collect_answers(
        ["Who is the audience?", "What tone is preferred?"],
        "answers_file",
        answers_path=answers_path,
    )

    assert answers[0].answer == "Employees"
    assert answers[0].assumed is False
    assert answers[1].answer == ""
    assert answers[1].assumed is True


def test_assumed_answers_are_not_copied_to_assumptions() -> None:
    """Q&A stays in its field and is not duplicated as an assumption."""
    qa = [
        QuestionAnswer(
            question="Who is the audience?",
            answer="Employees",
            assumed=True,
        )
    ]
    llm = FakeLLM(
        [
            topic_response(),
            {
                "scope": "Policy questions",
                "audience": "Employees",
                "tone": "Clear",
                "must_answer": ["Annual leave"],
                "must_refuse": [],
                "assumptions": [],
                "open_gaps": [],
            }
        ]
    )

    requirements = write_requirements(
        Brief(text="Answer policy questions."),
        make_inventory(),
        qa,
        llm,
    )

    assert requirements.assumptions == []
    assert requirements.qa == qa


def test_requirements_lists_are_postprocessed() -> None:
    """String lists are normalized, bounded, and deduplicated after synthesis."""
    qa = [
        QuestionAnswer(
            question="Who is the audience?",
            answer="Use only the provided documents.",
            assumed=True,
        )
    ]
    long_topic = "Bonus payout calculation based on annual salary and tenure"
    llm = FakeLLM(
        [
            topic_response(
                [
                    "Annual leave",
                    long_topic,
                    "Travel",
                    "Retirement",
                    "Benefits",
                    "Relocation",
                    "Onboarding",
                    "Training",
                    "Safety",
                ],
                [],
            ),
            {
                "scope": "Policy questions",
                "audience": "Employees",
                "tone": "Clear",
                "must_answer": [
                    " Annual leave ",
                    "annual LEAVE",
                    long_topic,
                    "Travel",
                    "Retirement",
                    "Benefits",
                    "Relocation",
                    "Onboarding",
                    "Training",
                    "",
                    "Should the assistant answer?",
                ],
                "must_refuse": [
                    "ANNUAL LEAVE",
                    "Legal advice",
                    " legal advice ",
                    "",
                ],
                "assumptions": [
                    "Default: assistant should use only provided documents",
                    "default: assistant should use only provided documents",
                    "Use only the provided documents.",
                    "Employees receive 10 days of leave",
                    "",
                ],
                "open_gaps": [" Audience decision ", "audience decision", ""],
            }
        ]
    )

    requirements = write_requirements(
        Brief(text="Answer questions about annual leave, bonus, travel, retirement, benefits, relocation, onboarding, training, and safety."),
        make_inventory(),
        qa,
        llm,
    )

    assert requirements.must_answer == [
        "Annual leave",
        "Bonus payout calculation based on annual salary and",
        "Travel",
        "Retirement",
        "Benefits",
        "Relocation",
        "Onboarding",
        "Training",
        "Safety",
    ]
    assert all(len(topic.split()) <= 8 for topic in requirements.must_answer)
    assert requirements.must_refuse == ["Legal advice"]
    assert requirements.assumptions == [
        "Default: assistant should use only provided documents"
    ]
    assert requirements.open_gaps == ["Audience decision"]
    assert qa[0].answer not in requirements.assumptions


def test_placeholder_and_generic_scope_topics_are_removed() -> None:
    """Empty placeholders and generic scope echoes are not retained as topics."""
    requirements = intake._postprocess_requirements(
        Requirements(
            scope="HR policy questions for shore staff",
            audience="Shore staff",
            tone="Clear",
            must_answer=[
                "",
                " NONE ",
                "n/a",
                "Nothing",
                "HR policy questions for shore staff",
                "HR policy questions",
                "questions",
                "general questions",
                "shore staff",
                "bonus",
            ],
            must_refuse=["", "none", "N/A", "nothing", "legal advice"],
        ),
        brief=Brief(text="Answer HR policy questions for shore staff about bonuses."),
    )

    assert requirements.must_answer == ["bonus"]
    assert requirements.must_refuse == ["legal advice"]


def test_extracted_generic_scope_topic_is_not_readded() -> None:
    """Topic extraction does not bypass generic-topic cleanup."""
    requirements = intake._postprocess_requirements(
        Requirements(
            scope="HR policy questions for shore staff",
            audience="Shore staff",
            tone="Clear",
            must_answer=[],
        ),
        brief=Brief(text="Answer HR policy questions for shore staff."),
        brief_topics=["HR policy questions"],
        document_topics=["annual leave"],
    )

    assert requirements.must_answer == ["annual leave"]


def test_brief_topics_survive_even_when_documents_do_not_cover_them() -> None:
    """Brief topics omitted by synthesis are restored ahead of document topics."""
    llm = FakeLLM(
        [
            topic_response(
                ["Bonus entitlements per person"],
                [{"path": "policy.md", "topics": ["annual leave", "travel"]}],
            ),
            {
                "scope": "HR policy questions",
                "audience": "Shore staff",
                "tone": "Clear",
                "must_answer": ["Annual leave"],
                "must_refuse": ["Bonus entitlements per person"],
                "assumptions": [],
                "open_gaps": [],
            },
        ]
    )

    requirements = write_requirements(
        Brief(text="Answer questions about bonus entitlements per person."),
        make_inventory(),
        [],
        llm,
    )

    assert requirements.must_answer == [
        "Bonus entitlements per person",
        "annual leave",
        "travel",
    ]
    assert requirements.must_refuse == []


def test_dropped_brief_topic_is_readded_after_synthesis() -> None:
    """A brief topic is restored even if the requirements response drops it."""
    llm = FakeLLM(
        [
            topic_response(
                ["Bonus calculations"],
                [{"path": "policy.md", "topics": ["leave"]}],
            ),
            {
                "scope": "Policy questions",
                "audience": "Shore staff",
                "tone": "Clear",
                "must_answer": [],
                "must_refuse": [],
                "assumptions": [],
                "open_gaps": [],
            },
        ]
    )

    requirements = write_requirements(
        Brief(text="Answer questions about bonus calculations."),
        make_inventory(),
        [],
        llm,
    )

    assert requirements.must_answer == ["Bonus calculations", "leave"]


def test_deterministic_brief_coverage_adds_bonus_omitted_by_llm(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The brief's bonus clause survives omissions from both LLM topic lists."""
    brief = Brief(
        text=(
            "Answer annual leave questions for shore staff. "
            "It should also tell staff what bonus they will receive."
        )
    )
    llm = FakeLLM(
        [
            topic_response([], []),
            {
                "scope": "Answer annual leave questions for shore staff.",
                "audience": "shore staff",
                "tone": "Clear",
                "must_answer": ["annual leave"],
                "must_refuse": [],
                "assumptions": [],
                "open_gaps": [],
            },
        ]
    )

    requirements = write_requirements(brief, make_inventory(), [], llm)

    assert "bonus" in requirements.must_answer
    assert any("bonus" in message for message in caplog.messages)


def test_deterministic_brief_coverage_runs_when_topic_llm_fails() -> None:
    """Topic-extraction errors do not prevent deterministic brief coverage."""
    brief = Brief(
        text=(
            "Answer annual leave questions for shore staff. "
            "It should also tell staff what bonus they will receive."
        )
    )

    def respond(messages, model, schema, temperature, seed):
        del messages, model, temperature, seed
        if schema.__name__ == "_IntakeTopicExtraction":
            raise RuntimeError("topic model unavailable")
        return {
            "scope": "Policy questions",
            "audience": "Employees",
            "tone": "Clear",
            "must_answer": ["annual leave"],
            "must_refuse": [],
            "assumptions": [],
            "open_gaps": [],
        }

    requirements = write_requirements(
        brief,
        make_inventory(),
        [],
        FakeLLM(respond),
    )

    assert "bonus" in requirements.must_answer


def test_topic_merge_deduplicates_and_drops_document_titles() -> None:
    """Final topics merge by stem overlap and omit literal document titles."""
    inventory = [
        DocInventoryItem(
            path="Leave_Policy.pdf",
            type="pdf",
            n_chars=50,
            headings=["Travel Policy"],
            summary="",
        )
    ]
    requirements = intake._postprocess_requirements(
        Requirements(
            scope="Policy topics",
            audience="shore staff",
            tone="Clear",
            must_answer=[
                "annual paid leave",
                "annual leave",
                "Travel Policy",
                "bonus amount",
                "individual bonus amount",
            ],
        ),
        inventory=inventory,
    )

    assert requirements.must_answer == ["annual leave", "bonus amount"]


def test_audience_is_trimmed_and_limited_to_four_words() -> None:
    """Audience qualifiers are removed and only a short label is retained."""
    requirements = intake._postprocess_requirements(
        Requirements(
            scope="Policy questions",
            audience="shore staff seeking detailed help from the HR team",
            tone="Clear",
        )
    )

    assert requirements.audience == "shore staff"


def test_explicit_brief_lists_keep_topics_and_all_documents_represented(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Explicit list items survive poor extraction and cover every source document."""
    caplog.set_level("INFO", logger="forgeai.intake")
    inventory = [
        DocInventoryItem(
            path="Leave_Policy.pdf",
            type="pdf",
            n_chars=100,
            headings=["Leave Policy"],
            summary="",
        ),
        DocInventoryItem(
            path="Travel_and_Expenses_Policy.pdf",
            type="pdf",
            n_chars=100,
            headings=["Travel and Expenses"],
            summary="",
        ),
        DocInventoryItem(
            path="Code_of_Conduct.docx",
            type="docx",
            n_chars=100,
            headings=["Code of Conduct"],
            summary="",
        ),
    ]
    brief = Brief(
        text=(
            "Answer policy questions including leave, travel and expenses, and "
            "conduct. It should also tell staff what bonus they will receive."
        )
    )
    llm = FakeLLM(
        [
            topic_response(
                ["conduct"],
                [{"path": "Code_of_Conduct.docx", "topics": ["conduct"]}],
            ),
            {
                "scope": "Policy questions",
                "audience": "Shore staff",
                "tone": "Clear",
                "must_answer": ["conduct"],
                "must_refuse": [],
                "assumptions": [],
                "open_gaps": [],
            },
        ]
    )

    requirements = write_requirements(brief, inventory, [], llm)

    assert "leave" in requirements.must_answer
    assert "travel and expenses" in requirements.must_answer
    assert "conduct" in requirements.must_answer
    assert "bonus" in requirements.must_answer
    assert all(
        any(intake._topic_represents_document(topic, item) for topic in requirements.must_answer)
        for item in inventory
    )
    assert any("after LLM extraction" in message for message in caplog.messages)
    assert any("after brief coverage" in message for message in caplog.messages)
    assert any("after list parsing" in message for message in caplog.messages)
    assert any("after merge" in message for message in caplog.messages)
    assert any("Final intake topics" in message for message in caplog.messages)


def test_brief_topics_are_never_removed_by_the_eight_topic_cap() -> None:
    """Brief priority topics remain even when they exceed the nominal cap."""
    brief_topics = [
        "leave",
        "travel",
        "conduct",
        "bonus",
        "salary",
        "pension",
        "options",
        "payroll",
        "hiring",
    ]
    explicit_list = ", ".join(brief_topics[:-1]) + ", and " + brief_topics[-1]
    brief = Brief(text=f"Answer questions including {explicit_list}.")
    requirements = intake._postprocess_requirements(
        Requirements(
            scope="Business questions",
            audience="Staff",
            tone="Clear",
            must_answer=["other generated topic"],
        ),
        brief=brief,
    )

    assert all(topic in requirements.must_answer for topic in brief_topics)
    assert "other generated topic" not in requirements.must_answer


def test_unrepresented_documents_receive_title_topics() -> None:
    """Documents without matching extracted subjects get a title-based topic."""
    inventory = [
        DocInventoryItem(
            path="Leave_Policy.pdf",
            type="pdf",
            n_chars=100,
            headings=[],
            summary="",
        ),
        DocInventoryItem(
            path="Code_of_Conduct.docx",
            type="docx",
            n_chars=100,
            headings=[],
            summary="",
        ),
    ]
    requirements = intake._postprocess_requirements(
        Requirements(
            scope="Business questions",
            audience="Staff",
            tone="Clear",
            must_answer=["unrelated topic"],
        ),
        inventory=inventory,
    )

    assert "Leave Policy" in requirements.must_answer
    assert "Code of Conduct" in requirements.must_answer
    assert all(
        any(intake._topic_represents_document(topic, item) for topic in requirements.must_answer)
        for item in inventory
    )


def test_final_topics_strip_leading_imperatives_and_deduplicate() -> None:
    """Final must-answer topics retain subjects, not the brief's action verbs."""
    brief = Brief(
        text=(
            "Find spare parts, check unit prices and stock, calculate order totals, "
            "explain supplier payment terms, and tell credit rating."
        )
    )
    requirements = intake._postprocess_requirements(
        Requirements(
            scope="Spare parts support",
            audience="Staff",
            tone="Clear",
            must_answer=[
                "find spare parts",
                "look up spare parts",
                "spare parts",
                "check unit prices and stock",
                "calculate order totals",
                "explain supplier payment terms",
                "tell their credit rating",
            ],
        ),
        brief=brief,
    )

    assert requirements.must_answer.count("spare parts") == 1
    assert "unit prices and stock" in requirements.must_answer
    assert "order totals" in requirements.must_answer
    assert "supplier payment terms" in requirements.must_answer
    assert "credit rating" in requirements.must_answer
    assert not any(
        topic.casefold().startswith(
            (
                "find ",
                "check ",
                "calculate ",
                "explain ",
                "tell ",
            )
        )
        for topic in requirements.must_answer
    )


def test_requirements_markdown_contains_assumptions_section(tmp_path: Path) -> None:
    """Saved Markdown clearly lists assumptions and open gaps."""
    requirements = Requirements(
        scope="Leave policies",
        audience="Employees",
        tone="Clear",
        assumptions=["Audience is employees by default."],
        open_gaps=["Whether travel is in scope."],
    )

    save_requirements(requirements, tmp_path)

    markdown = (tmp_path / "requirements.md").read_text(encoding="utf-8")
    assert "## Assumptions" in markdown
    assert "Audience is employees by default." in markdown
    assert "## Open gaps" in markdown


def test_requirements_markdown_lists_groundability(tmp_path: Path) -> None:
    """Groundability evidence is included in the requirements report."""
    requirements = Requirements(
        scope="Leave policies",
        audience="Employees",
        tone="Clear",
    )

    save_requirements(
        requirements,
        tmp_path,
        [
            TopicGround(
                topic="annual leave",
                status="SUPPORTED",
                best_score=0.9,
                reason="The policy states a concrete leave entitlement.",
                evidence_quote="Employees receive annual leave.",
                chunk_id="policy.md#1",
            )
        ],
    )

    markdown = (tmp_path / "requirements.md").read_text(encoding="utf-8")
    assert "## Groundability" in markdown
    assert "annual leave" in markdown
    assert "The policy states a concrete leave entitlement." in markdown
    assert "Employees receive annual leave." in markdown


def test_llm_failure_returns_minimal_fallback_requirements(
    tmp_path: Path,
) -> None:
    """A failed LLM step returns scope and records fallback in open gaps."""
    brief = Brief(text="Answer questions about leave.")

    requirements = run_intake(
        brief,
        make_inventory(),
        FakeLLM([]),
        mode="auto",
        out_dir=tmp_path,
    )

    assert requirements.scope == brief.text
    assert requirements.assumptions == [
        "Default: the assistant should use only the brief and provided documents."
    ]
    assert any("fallback" in item.casefold() for item in requirements.open_gaps)
    assert (tmp_path / "requirements.json").is_file()
    assert (tmp_path / "requirements.md").is_file()
