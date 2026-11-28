"""Offline tests for agent generation and deterministic tool gating."""

from pathlib import Path
import re

import pytest
import yaml

import forgeai.runner as runner_module
from forgeai.generator import (
    BASELINE_RULES,
    generate_agent,
    load_agent,
    save_agent,
)
from forgeai.llm import FakeLLM
from forgeai.intake import write_requirements
from forgeai.runner import AgentRunner
from forgeai.schemas import (
    Brief,
    DocInventoryItem,
    QuestionAnswer,
    Requirements,
    TopicGround,
)


def section_responses() -> list[dict[str, object]]:
    """Return valid outputs for the sections the model is allowed to write."""
    return [
        {"tone": "Clear, respectful, and concise."},
        {
            "refusal_template": (
                "The documents do not cover this; please contact HR for guidance."
            )
        },
    ]


def make_requirements(
    must_answer: list[str],
    *,
    scope: str = "Answer questions using the provided documents.",
) -> Requirements:
    """Create reusable requirements for generator tests."""
    return Requirements(
        scope=scope,
        audience="Shore staff",
        tone="Clear and respectful",
        must_answer=must_answer,
        must_refuse=["Unsupported policy topics"],
    )


def test_hr_policy_agent_rejects_all_tools_and_keeps_baseline_first() -> None:
    """Document-only HR requirements do not enable irrelevant tools."""
    brief = Brief(text="Answer leave policy questions for shore staff.")
    requirements = make_requirements(
        ["annual leave policy"],
        scope="Answer questions about annual leave and travel policies.",
    )
    inventory = [
        DocInventoryItem(
            path="leave.md",
            type="md",
            n_chars=250,
            summary="Annual leave rules.",
        ),
        DocInventoryItem(
            path="travel.pdf",
            type="pdf",
            n_chars=900,
            summary="Travel policy details.",
        ),
    ]

    agent = generate_agent(
        brief,
        requirements,
        [
            TopicGround(
                topic="annual leave policy",
                status="SUPPORTED",
                best_score=0.9,
                evidence_quote="Employees receive annual leave.",
                chunk_id="leave.md#1",
            )
        ],
        inventory,
        "data/hr",
        FakeLLM(section_responses()),
    )

    assert agent.tools == []
    assert {tool.name for tool in agent.rejected_tools} == {
        "csv_lookup",
        "calculator",
        "current_date",
        "http_api",
    }
    assert all("Rejected by evidence gate" in tool.why for tool in agent.rejected_tools)
    assert agent.system_prompt.rules[: len(BASELINE_RULES)] == BASELINE_RULES
    assert agent.system_prompt.must_refuse == requirements.must_refuse
    assert agent.retrieval.chunk_size == 400
    assert agent.retrieval.chunk_overlap == 60
    assert agent.retrieval.top_k == 4
    assert agent.model
    assert agent.version == 1


def test_csv_and_calculator_requirements_attach_only_necessary_tools() -> None:
    """Tabular cost requirements attach CSV lookup and calculator, not HTTP."""
    brief = Brief(
        text=(
            "Find total spare-part costs from prices and quantities in the supplied "
            "files."
        )
    )
    requirements = make_requirements(
        ["total spare-part cost", "spare-part prices and quantities"],
        scope="Calculate total spare-part costs from the supplied data.",
    )
    inventory = [
        DocInventoryItem(
            path="spares.csv",
            type="csv",
            n_chars=200,
            summary="Spare part descriptions, prices, and quantities.",
        )
    ]
    responses = [
        *section_responses(),
        {
            "necessary": True,
            "requirement_quote": "prices and quantities",
            "rationale": "The data is stored in the supplied CSV.",
        },
        {
            "necessary": True,
            "requirement_quote": "total spare-part costs",
            "rationale": "The agent must calculate totals from the listed values.",
        },
    ]

    agent = generate_agent(
        brief,
        requirements,
        [],
        inventory,
        "data/spares",
        FakeLLM(responses),
    )

    assert [tool.name for tool in agent.tools] == ["csv_lookup", "calculator"]
    assert all(tool.why for tool in agent.tools + agent.rejected_tools)
    assert {tool.name for tool in agent.rejected_tools} == {
        "current_date",
        "http_api",
    }
    assert all("Rejected by evidence gate" in tool.why for tool in agent.rejected_tools)
    assert agent.retrieval.chunk_size == 100
    assert agent.retrieval.chunk_overlap == 0
    assert agent.retrieval.top_k == 5


def test_ship_spares_triggers_attach_csv_and_calculator_deterministically() -> None:
    """A ship-spares brief selects tools by exact trigger phrases, not LLM advice."""
    brief = Brief(
        text=(
            "Find spare parts, check unit prices and stock, calculate order totals "
            "including supplier discounts, explain supplier payment and delivery "
            "terms; tell their credit rating."
        )
    )
    requirements = make_requirements(
        [
            "spare parts",
            "unit prices and stock",
            "order totals",
            "supplier payment terms",
            "delivery terms",
            "credit rating",
        ],
        scope=brief.text,
    )
    inventory = [
        DocInventoryItem(
            path="spares_catalogue.csv",
            type="csv",
            n_chars=200,
            summary="Spare part descriptions, unit prices, and stock.",
        ),
        DocInventoryItem(
            path="supplier_terms.pdf",
            type="pdf",
            n_chars=500,
            headings=["Supplier Payment and Delivery Terms"],
            summary="Supplier payment and delivery conditions.",
        ),
        DocInventoryItem(
            path="spares_guide.pdf",
            type="pdf",
            n_chars=400,
            headings=["Spare Parts"],
            summary="Spare part ordering guide.",
        ),
    ]
    llm = FakeLLM(section_responses())

    agent = generate_agent(
        brief,
        requirements,
        [],
        inventory,
        "data/spares",
        llm,
    )

    assert [tool.name for tool in agent.tools] == ["csv_lookup", "calculator"]
    assert agent.tools[0].why == 'Matched "spare" in the brief'
    assert agent.tools[1].why == 'Matched "calculate" in the brief'
    assert {tool.name for tool in agent.rejected_tools} == {
        "current_date",
        "http_api",
    }
    assert all(
        "Rejected by evidence gate" in tool.why
        for tool in agent.rejected_tools
    )
    assert all(
        getattr(call.get("schema"), "__name__", "") != "_ToolNecessity"
        for call in llm.calls
    )


def test_csv_and_calculator_necessity_does_not_depend_on_llm_quote() -> None:
    """A bad necessity quote cannot veto deterministic CSV/calculator triggers."""
    responses = [
        *section_responses(),
        {
            "necessary": True,
            "requirement_quote": "The inventory contains priced spare parts.",
            "rationale": "The tool would be useful.",
        },
        {
            "necessary": False,
            "requirement_quote": "",
            "rationale": "No computation is required.",
        },
    ]
    brief = Brief(text="Find total cost for spare parts in the CSV.")
    requirements = make_requirements(["total cost"])
    inventory = [
        DocInventoryItem(
            path="parts.csv",
            type="csv",
            n_chars=100,
            summary="Parts and prices.",
        )
    ]

    llm = FakeLLM(responses)
    agent = generate_agent(
        brief,
        requirements,
        [],
        inventory,
        "data",
        llm,
    )

    assert [tool.name for tool in agent.tools] == ["csv_lookup", "calculator"]
    assert agent.tools[0].why == 'Matched "spare" in the brief'
    assert agent.tools[1].why == 'Matched "total" in the brief'
    assert all(
        getattr(call.get("schema"), "__name__", "") != "_ToolNecessity"
        for call in llm.calls
    )


def test_llm_failure_still_returns_valid_agent_and_save_yaml(tmp_path: Path) -> None:
    """Section failures use safe defaults and the agent remains serializable."""
    agent = generate_agent(
        Brief(text="Answer questions about policy."),
        make_requirements(["policy questions"]),
        [],
        [],
        "data/policies",
        FakeLLM([]),
        name=None,
    )

    assert agent.name == "policies-assistant"
    assert agent.system_prompt.role == (
        "An assistant for users that answers questions using only the "
        "provided documents. It declines anything the documents do not cover."
    )
    assert agent.system_prompt.tone == "professional and helpful"
    assert agent.system_prompt.rules == BASELINE_RULES
    assert agent.retrieval.chunk_size == 400
    output = tmp_path / "agent.yaml"
    save_agent(agent, output)
    assert output.is_file()
    assert "version: 1" in output.read_text(encoding="utf-8")


def test_refusal_retries_topic_word_with_a_generic_template() -> None:
    """A banned topic token causes one retry with explicit banned terms."""
    responses = section_responses()
    responses[1] = {
        "refusal_template": "The documents do not cover bonus information."
    }
    responses.insert(
        2,
        {
            "refusal_template": (
                "I can't answer that from the available documents. "
                "Please contact HR."
            )
        },
    )
    requirements = Requirements(
        scope="Answer HR policy questions.",
        audience="Staff",
        tone="Neutral",
        must_answer=["leave policy"],
        must_refuse=["bonus amount"],
    )
    llm = FakeLLM(responses)

    agent = generate_agent(
        Brief(text="Answer leave policy questions and refuse bonus amount questions."),
        requirements,
        [],
        [],
        "data/hr",
        llm,
    )

    assert "bonus" not in agent.system_prompt.refusal_template.casefold()
    refusal_calls = [
        call
        for call in llm.calls
        if isinstance(call.get("messages"), list)
        and "Write one polite, generic refusal"
        in str(call["messages"][0].get("content", ""))
    ]
    assert len(refusal_calls) == 2
    assert "previous refusal was rejected" in str(
        refusal_calls[1]["messages"][0]["content"]
    )
    assert "bonus" in str(refusal_calls[1]["messages"][0]["content"])


def test_refusal_template_with_brackets_is_rejected_and_retried() -> None:
    """Bracket placeholders are rejected even when the text is otherwise generic."""
    responses = section_responses()
    responses[1] = {"refusal_template": "I can't answer [that]."}
    responses.insert(
        2,
        {
            "refusal_template": (
                "I can't answer that from the available documents. Please contact HR."
            )
        },
    )
    llm = FakeLLM(responses)

    agent = generate_agent(
        Brief(text="Answer leave policy questions."),
        Requirements(
            scope="HR policy support.",
            audience="Shore staff",
            tone="Clear",
            must_answer=["leave policy"],
            must_refuse=["bonus amount"],
        ),
        [],
        [],
        "data/hr",
        llm,
    )

    assert "[" not in agent.system_prompt.refusal_template
    assert "]" not in agent.system_prompt.refusal_template
    refusal_calls = [
        call
        for call in llm.calls
        if isinstance(call.get("messages"), list)
        and "Write one polite, generic refusal"
        in str(call["messages"][0].get("content", ""))
    ]
    assert len(refusal_calls) == 2


def test_refusal_template_placeholders_fall_back_after_retry() -> None:
    """Brace and X/Y placeholders are rejected on both attempts."""
    responses = section_responses()
    responses[1] = {"refusal_template": "I can't answer {specific topic}."}
    responses.insert(2, {"refusal_template": "Please contact X about that."})

    agent = generate_agent(
        Brief(text="Answer HR policy questions."),
        Requirements(
            scope="HR policy support.",
            audience="Shore staff",
            tone="Clear",
            must_answer=["leave policy"],
            must_refuse=["bonus amount"],
        ),
        [],
        [],
        "data/hr",
        FakeLLM(responses),
    )

    assert agent.system_prompt.refusal_template == (
        "I can't answer that from the available documents. For anything they "
        "don't cover, please contact the relevant team."
    )


def test_generic_refusal_passes_without_retry() -> None:
    """A topic-neutral refusal remains valid without an unnecessary retry."""
    responses = section_responses()
    responses[1] = {
        "refusal_template": (
            "I can't answer that from the available documents. Please contact HR."
        )
    }
    llm = FakeLLM(responses)

    agent = generate_agent(
        Brief(text="Answer leave questions."),
        Requirements(
            scope="HR policy support.",
            audience="Staff",
            tone="Clear",
            must_answer=["leave policy"],
            must_refuse=["bonus amount"],
        ),
        [],
        [],
        "data/hr",
        llm,
    )

    assert "available documents" in agent.system_prompt.refusal_template
    refusal_calls = [
        call
        for call in llm.calls
        if isinstance(call.get("messages"), list)
        and "Write one polite, generic refusal"
        in str(call["messages"][0].get("content", ""))
    ]
    assert len(refusal_calls) == 1


def test_refusal_over_forty_words_is_retried() -> None:
    """The length guard still rejects an otherwise topic-neutral refusal."""
    responses = section_responses()
    responses[1] = {"refusal_template": " ".join(["Please"] * 41)}
    responses.insert(
        2,
        {"refusal_template": "I can't answer that from the available documents."},
    )

    agent = generate_agent(
        Brief(text="Answer leave questions."),
        make_requirements(["leave policy"]),
        [],
        [],
        "data/hr",
        FakeLLM(responses),
    )

    assert agent.system_prompt.refusal_template == (
        "I can't answer that from the available documents."
    )


def test_refusal_rejects_document_heading_name() -> None:
    """A template that names a document heading gets regenerated."""
    responses = section_responses()
    responses[1] = {
        "refusal_template": "The travel benefits are not covered by the materials."
    }
    responses.insert(
        2,
        {"refusal_template": "I can't answer that from the available documents."},
    )

    agent = generate_agent(
        Brief(text="Answer leave questions."),
        Requirements(
            scope="Policy support.",
            audience="Staff",
            tone="Clear",
            must_answer=["leave policy"],
            must_refuse=["legal advice"],
        ),
        [],
        [
            DocInventoryItem(
                path="guide.md",
                type="md",
                n_chars=100,
                summary="Travel details.",
                headings=["Travel Benefits"],
            )
        ],
        "data/hr",
        FakeLLM(responses),
    )

    assert "travel benefits" not in agent.system_prompt.refusal_template.casefold()


def test_two_rejected_refusals_use_deterministic_fallback() -> None:
    """A second invalid template falls back to the standard HR refusal."""
    responses = section_responses()
    responses[1] = {
        "refusal_template": "The documents do not cover bonus information."
    }
    responses.insert(
        2,
        {"refusal_template": "I cannot provide amounts from these sources."},
    )

    agent = generate_agent(
        Brief(text="Answer HR policy questions."),
        Requirements(
            scope="HR policy support.",
            audience="Staff",
            tone="Clear",
            must_answer=["leave policy"],
            must_refuse=["bonus amount"],
        ),
        [],
        [],
        "data/hr",
        FakeLLM(responses),
    )

    assert agent.system_prompt.refusal_template.startswith(
        "I can't answer that from the available documents."
    )
    assert agent.system_prompt.refusal_template == (
        "I can't answer that from the available documents. For anything they "
        "don't cover, please contact the relevant team."
    )


def test_refusal_templates_with_dangling_phrases_use_fixed_fallback() -> None:
    """Malformed contact/process wording is rejected on both attempts."""
    responses = section_responses()
    responses[1] = {
        "refusal_template": "Please contact or process this as described."
    }
    responses.insert(
        2,
        {"refusal_template": "Please contact the team and process"},
    )

    agent = generate_agent(
        Brief(text="Answer helpdesk questions."),
        Requirements(
            scope="Helpdesk support.",
            audience="staff",
            tone="Clear",
            must_answer=["password reset"],
        ),
        [],
        [],
        "data/it_helpdesk",
        FakeLLM(responses),
    )

    assert agent.system_prompt.refusal_template == (
        "I can't answer that from the available documents. For anything they "
        "don't cover, please contact the relevant team."
    )


def test_name_with_must_refuse_topic_uses_audience_fallback() -> None:
    """A name containing a prohibited topic word is replaced by audience name."""
    agent = generate_agent(
        Brief(text="Answer policy questions."),
        Requirements(
            scope="HR policy support.",
            audience="Shore Staff",
            tone="Clear",
            must_answer=["leave policy"],
            must_refuse=["bonus amount"],
        ),
        [],
        [],
        "data/hr",
        FakeLLM(section_responses()),
        name="Bonus Helper",
    )

    assert agent.name == "hr-assistant"


def test_grounding_rules_are_deterministic_and_contain_no_status_labels() -> None:
    """Per-topic restrictions come from ground results, not generated prose."""
    responses = section_responses()
    responses[0] = {"tone": "Informative and helpful."}

    agent = generate_agent(
        Brief(text="Answer questions about leave."),
        make_requirements(["leave policy", "bonus amount"]),
        [
            TopicGround(
                topic="leave policy",
                status="PARTIAL",
                best_score=0.6,
                evidence_quote="Some leave details.",
                chunk_id="leave#1",
            ),
            TopicGround(
                topic="bonus amount",
                status="UNSUPPORTED",
                best_score=0.1,
            ),
        ],
        [],
        "data/policies",
        FakeLLM(responses),
    )

    assert agent.system_prompt.rules[: len(BASELINE_RULES)] == BASELINE_RULES
    assert agent.system_prompt.rules[len(BASELINE_RULES) :] == [
        "For leave policy, answer only what the documents state and say what is missing.",
        "Do not answer questions about bonus amount; use the refusal message.",
    ]
    assert all(
        not any(
            label in rule.upper()
            for label in ("SUPPORTED", "PARTIAL", "UNSUPPORTED")
        )
        for rule in agent.system_prompt.rules
    )


def test_name_comes_from_document_folder() -> None:
    """The document folder, not grounded topics, determines the agent name."""
    agent = generate_agent(
        Brief(text="Answer leave questions for shore staff."),
        make_requirements(["leave policy"]),
        [
            TopicGround(
                topic="annual leave",
                status="SUPPORTED",
                best_score=0.9,
            )
        ],
        [],
        "data/hr",
        FakeLLM(section_responses()),
    )

    assert agent.name == "hr-assistant"
    parts = agent.name.split("-")
    assert parts[-1] == "assistant"
    assert len(parts[:-1]) <= 3
    assert not ({"and", "for", "the", "of", "assistant"} & set(parts[:-1]))
    assert len(agent.name) <= 30
    assert 2 <= len(agent.name.split("-")) <= 4


def test_role_is_deterministic_and_uses_only_grounded_topics() -> None:
    """The role uses structured data, never brief prose or unsupported topics."""
    brief_text = (
        "I need a highly customized assistant that handles leave, travel, and bonuses."
    )
    requirements = Requirements(
        scope="HR policy support.",
        audience="Shore staff",
        tone="Clear",
        must_answer=[
            "leave policy",
            "travel and expenses",
            "individual bonus amount",
        ],
        must_refuse=["individual bonus amount"],
    )
    grounds = [
        TopicGround(topic="leave policy", status="SUPPORTED", best_score=0.9),
        TopicGround(topic="travel and expenses", status="PARTIAL", best_score=0.7),
        TopicGround(
            topic="individual bonus amount",
            status="UNSUPPORTED",
            best_score=0.1,
        ),
    ]
    llm = FakeLLM(section_responses())

    agent = generate_agent(
        Brief(text=brief_text),
        requirements,
        grounds,
        [],
        "data/hr",
        llm,
    )

    assert agent.system_prompt.role == (
        "An assistant for users that answers questions about leave policy, "
        "travel and expenses using only the provided documents. It declines "
        "anything the documents do not cover."
    )
    assert brief_text.casefold() not in agent.system_prompt.role.casefold()
    assert "bonus" not in agent.system_prompt.role.casefold()
    assert not any(
        "Write the assistant's role" in str(call.get("messages", ""))
        for call in llm.calls
    )


def test_role_audience_is_trimmed_to_four_words() -> None:
    """A long qualified audience is reduced deterministically in the role."""
    requirements = Requirements(
        scope="Policy support.",
        audience="senior regional shore staff seeking detailed help",
        tone="Clear",
        must_answer=[],
    )
    agent = generate_agent(
        Brief(
            text=(
                "Answer policy questions for senior regional shore staff "
                "seeking detailed help."
            )
        ),
        requirements,
        [],
        [],
        "data/hr",
        FakeLLM(section_responses()),
    )

    assert agent.system_prompt.role.startswith(
        "An assistant for senior regional shore staff that answers"
    )


def test_role_audience_comes_from_brief_and_keeps_audience_noun() -> None:
    """Possessives are removed while the brief's audience noun is retained."""
    agent = generate_agent(
        Brief(text="I need an assistant for our staff."),
        Requirements(
            scope="Helpdesk support.",
            audience="members",
            tone="Clear",
            must_answer=["password reset"],
        ),
        [
            TopicGround(
                topic="password reset",
                status="SUPPORTED",
                best_score=0.9,
            )
        ],
        [],
        "data/it_helpdesk",
        FakeLLM(section_responses()),
    )

    assert agent.system_prompt.role.startswith(
        "An assistant for staff that answers questions about password reset"
    )
    assert "members" not in agent.system_prompt.role.casefold()


def test_instruction_intake_answers_remain_complete_and_untruncated() -> None:
    """Complete intake instructions are preserved as whole sentences."""
    answers = [
        (
            "Who should urgent issues be escalated to?",
            "Do not handle urgent or escalated issues itself. Tell the person to "
            "escalate to the on-call engineer as described in the helpdesk "
            "document, and give the documented contact or process if it is there.",
        ),
        (
            "What is the documented rule for software purchases?",
            "Do not approve or process software purchases. Explain the documented "
            "rule for purchases over 500 euros, and tell the person to get "
            "approval from the department head.",
        ),
    ]
    requirements = Requirements(
        scope="Helpdesk support.",
        audience="staff",
        tone="Clear",
        qa=[
            QuestionAnswer(question=question, answer=answer, assumed=False)
            for question, answer in answers
        ],
    )
    agent = generate_agent(
        Brief(text="Answer helpdesk questions for staff."),
        requirements,
        [],
        [],
        "data/it_helpdesk",
        FakeLLM(section_responses()),
    )
    rules = agent.system_prompt.rules[len(BASELINE_RULES) :]
    dangling = {"and", "or", "the", "to", "from", "give", "contact", "process"}

    assert rules == [answer for _, answer in answers]
    assert all(rule.endswith(".") for rule in rules)
    assert all(len(rule.split()) < 60 for rule in rules)
    assert all(
        re.findall(r"[A-Za-z0-9']+", rule.rstrip(".!?"))[-1].casefold()
        not in dangling
        for rule in rules
    )
    assert all("Escalate unresolved issues to Do not" not in rule for rule in rules)
    assert all(".." not in rule for rule in rules)
    assert all(
        not rule.startswith("Escalate unresolved issues to")
        for rule in rules
    )


@pytest.mark.parametrize(
    "tone",
    [
        "Clear bonus guidance",
        "Professional, calm, direct, helpful, warm, and supportive overall",
        "PARTIAL and concise",
    ],
)
def test_invalid_tone_uses_deterministic_fallback(tone: str) -> None:
    """Banned words, status labels, or more than six words use the fixed tone."""
    responses = section_responses()
    responses[0] = {"tone": tone}
    agent = generate_agent(
        Brief(text="Answer leave questions."),
        Requirements(
            scope="Policy support.",
            audience="Employees",
            tone="Clear",
            must_answer=["leave policy", "bonus amount"],
            must_refuse=["bonus amount"],
        ),
        [
            TopicGround(topic="leave policy", status="SUPPORTED", best_score=0.9),
            TopicGround(topic="bonus amount", status="UNSUPPORTED", best_score=0.1),
        ],
        [],
        "data/hr",
        FakeLLM(responses),
    )

    assert agent.system_prompt.tone == "professional and helpful"


def test_agent_yaml_records_one_line_grounding_reasons(tmp_path: Path) -> None:
    """Agent YAML includes a concise rationale for every topic status."""
    agent = generate_agent(
        Brief(text="Answer leave questions."),
        make_requirements(["leave policy", "bonus amount"]),
        [
            TopicGround(
                topic="leave policy",
                status="SUPPORTED",
                best_score=0.9,
                reason="A retrieved sentence supports leave policy.",
            ),
            TopicGround(
                topic="bonus amount",
                status="UNSUPPORTED",
                best_score=0.1,
            ),
        ],
        [],
        "data/hr",
        FakeLLM(section_responses()),
    )
    output = tmp_path / "agent.yaml"
    save_agent(agent, output)
    grounding = yaml.safe_load(output.read_text(encoding="utf-8"))["grounding"]

    assert len(grounding) == 2
    assert all(item["reason"] and "\n" not in item["reason"] for item in grounding)
    assert grounding[0]["reason"] == "A retrieved sentence supports leave policy."


def test_name_with_brief_fillers_uses_supported_topic_source() -> None:
    """Names with generic brief-filler tokens are replaced deterministically."""
    agent = generate_agent(
        Brief(text="I need an assistant that answers policy questions."),
        make_requirements(["leave policy"]),
        [
            TopicGround(topic="annual leave", status="SUPPORTED", best_score=0.9)
        ],
        [],
        "data/hr",
        FakeLLM(section_responses()),
        name="I Need an Assistant",
    )

    assert agent.name == "hr-assistant"


def test_intake_generic_topics_and_answers_flow_into_generated_agent() -> None:
    """Generic audience topics are dropped and answered intake guidance survives."""
    brief = Brief(text="I need an assistant for our staff.")
    inventory = [
        DocInventoryItem(
            path="helpdesk.txt",
            type="txt",
            n_chars=200,
            headings=["IT Helpdesk"],
            summary="IT helpdesk procedures.",
        ),
        DocInventoryItem(
            path="security.txt",
            type="txt",
            n_chars=150,
            headings=["Account Security"],
            summary="Account security guidance.",
        ),
    ]
    qa = [
        QuestionAnswer(
            question="Who should unresolved issues be escalated to?",
            answer="the on-call engineer",
            assumed=False,
        ),
        QuestionAnswer(
            question="What should happen outside business hours?",
            answer="we should direct users to submit a ticket",
            assumed=False,
        ),
        QuestionAnswer(
            question="Should requests be processed?",
            answer="Do not process requests; direct users to a ticket",
            assumed=False,
        ),
        QuestionAnswer(
            question="What tone should responses use?",
            answer="Clear and concise",
            assumed=False,
        ),
    ]

    def respond(messages, _model, schema, _temperature, _seed):
        del messages
        if schema.__name__ == "_IntakeTopicExtraction":
            return {"brief_topics": ["our", "staff assistance"], "document_topics": []}
        if schema is Requirements:
            return {
                "scope": "Help for our staff",
                "audience": "our staff",
                "tone": "Clear",
                "must_answer": ["our", "staff assistance"],
                "must_refuse": ["staff assistance"],
            }
        if schema.__name__ == "_ToneSection":
            return {"tone": "Clear and concise"}
        if schema.__name__ == "_RefusalSection":
            return {"refusal_template": "Please consult the available guidance."}
        raise AssertionError(f"Unexpected schema: {schema.__name__}")

    llm = FakeLLM(respond)
    requirements = write_requirements(brief, inventory, qa, llm)
    agent = generate_agent(
        brief,
        requirements,
        [],
        inventory,
        "data/it_helpdesk",
        llm,
    )

    assert "our" not in requirements.must_answer
    assert "staff assistance" not in requirements.must_answer
    assert "staff assistance" not in requirements.must_refuse
    assert "our" not in agent.name
    assert agent.name == "it-helpdesk-assistant"
    assert "staff assistance" not in agent.system_prompt.role.casefold()
    assert all(
        "staff assistance" not in rule.casefold()
        for rule in agent.system_prompt.rules
    )
    assert "on-call engineer." in agent.system_prompt.rules
    assert "direct users to submit a ticket." in agent.system_prompt.rules
    assert any("Do not process requests" in rule for rule in agent.system_prompt.rules)
    assert len(agent.system_prompt.rules) <= 12


def test_saved_doc_path_resolves_from_yaml_when_loaded_elsewhere(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Saved relative paths resolve from the agent YAML, independent of cwd."""
    docs_path = tmp_path / "project" / "documents"
    docs_path.mkdir(parents=True)
    (docs_path / "policy.md").write_text("Leave is supported.", encoding="utf-8")
    yaml_dir = tmp_path / "project" / "agents"
    yaml_dir.mkdir()
    output = yaml_dir / "agent.yaml"
    agent = generate_agent(
        Brief(text="Answer leave questions."),
        make_requirements(["leave policy"]),
        [],
        [],
        docs_path,
        FakeLLM([]),
        name="Leave Agent",
    )

    save_agent(agent, output)

    serialized = yaml.safe_load(output.read_text(encoding="utf-8"))
    assert serialized["doc_path"] == "../documents"
    other_cwd = tmp_path / "elsewhere"
    other_cwd.mkdir()
    conflicting_docs = other_cwd / "documents"
    conflicting_docs.mkdir()
    monkeypatch.chdir(other_cwd)
    monkeypatch.setattr(runner_module, "CACHE_DIR", other_cwd / "cache")
    loaded = load_agent(output)
    runner = AgentRunner(
        loaded,
        FakeLLM([]),
        agent_yaml_path=output,
    )

    assert Path(loaded.doc_path) == docs_path.resolve()
    assert runner.docs_path == docs_path.resolve()
    assert len(runner.documents) == 1


def test_doc_path_falls_back_to_cwd_when_yaml_relative_path_is_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A missing YAML-relative path is resolved from the current directory."""
    yaml_dir = tmp_path / "agents"
    yaml_dir.mkdir()
    cwd = tmp_path / "workspace"
    cwd.mkdir()
    docs_path = cwd / "docs"
    docs_path.mkdir()
    (docs_path / "policy.md").write_text("Policy details.", encoding="utf-8")
    output = yaml_dir / "agent.yaml"
    agent = generate_agent(
        Brief(text="Answer policy questions."),
        make_requirements(["policy"]),
        [],
        [],
        docs_path,
        FakeLLM([]),
        name="Policy Agent",
    )
    save_agent(agent, output)
    serialized = yaml.safe_load(output.read_text(encoding="utf-8"))
    serialized["doc_path"] = "docs"
    output.write_text(yaml.safe_dump(serialized), encoding="utf-8")
    monkeypatch.chdir(cwd)

    loaded = load_agent(output)

    assert Path(loaded.doc_path) == docs_path.resolve()
