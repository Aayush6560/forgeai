"""Grounded retrieval, tool execution, and answer generation for an agent."""

import hashlib
import json
import logging
from pathlib import Path

from forgeai.config import CACHE_DIR, EMBED_MODEL
from forgeai.generator import resolve_doc_path
from forgeai.ingest import Chunk, HybridIndex, ScoredChunk, chunk_documents, load_folder
from forgeai.llm import LLMBadOutput, LLM, load_prompt
from forgeai.schemas import AgentAnswer, AgentDef, AgentResponse
from forgeai.tools import get, to_ollama_tools

logger = logging.getLogger(__name__)
MAX_TOOL_CALLS = 3


class AgentRunner:
    """Run an agent definition over its documents with retrieval grounding."""

    def __init__(
        self,
        agent_def: AgentDef,
        llm: LLM,
        docs_path: str | None = None,
        agent_yaml_path: str | Path | None = None,
    ) -> None:
        """Load documents and reuse a content-addressed index where possible."""
        self.agent_def = agent_def
        self.llm = llm
        self.docs_path = resolve_doc_path(
            docs_path or agent_def.doc_path,
            agent_yaml_path if docs_path is None else None,
        )
        self.documents = []
        self.chunks: list[Chunk] = []
        self.last_retrieved: list[ScoredChunk] = []
        self.index: HybridIndex | None = None
        self.index_path: Path | None = None
        self._initialization_error: Exception | None = None

        try:
            self.documents = load_folder(self.docs_path)
            self.chunks = chunk_documents(
                self.documents,
                chunk_size=agent_def.retrieval.chunk_size,
                chunk_overlap=agent_def.retrieval.chunk_overlap,
            )
            cache_key = self._cache_key()
            self.index_path = CACHE_DIR / "index" / cache_key
            metadata_path = self.index_path / "index.json"
            embedding_path = self.index_path / "embeddings.npy"
            if metadata_path.is_file() and embedding_path.is_file():
                try:
                    self.index = HybridIndex.load(self.index_path, llm)
                    logger.info("Loaded cached retrieval index %s", self.index_path)
                except Exception:
                    logger.exception("Could not load cached index; rebuilding it")
            if self.index is None:
                self.index = HybridIndex(
                    self.chunks,
                    llm,
                    hybrid_alpha=agent_def.retrieval.hybrid_alpha,
                )
                self.index.save(self.index_path)
        except Exception as error:
            logger.exception("Could not initialize agent runner")
            self._initialization_error = error
            if self.index is None:
                self.index = HybridIndex(
                    [],
                    llm,
                    hybrid_alpha=agent_def.retrieval.hybrid_alpha,
                )

    def run(self, question: str) -> AgentAnswer:
        """Answer a question, returning a safe refusal rather than raising."""
        retrieved_ids: list[str] = []
        tool_trace: list[str] = []
        try:
            if self._initialization_error is not None:
                raise RuntimeError(
                    f"Runner initialization failed: {self._initialization_error}"
                )
            search_query = self._rewrite_question(question)
            if self.index is None:
                raise RuntimeError("Retrieval index was not initialized")
            self.last_retrieved = self.index.search(
                search_query,
                top_k=self.agent_def.retrieval.top_k,
                min_score=0.0,
            )
            retrieved_ids = [result.chunk.id for result in self.last_retrieved]
            if (
                not self.last_retrieved
                or max(result.relevance for result in self.last_retrieved)
                < self.agent_def.retrieval.min_score
            ):
                return AgentAnswer(
                    answer=self.agent_def.system_prompt.refusal_template,
                    citations=[],
                    refused=True,
                    retrieved_chunk_ids=retrieved_ids,
                    tool_calls=[],
                    raw="No retrieved chunk met the configured relevance threshold.",
                )

            messages = self._build_messages(question, self.last_retrieved)
            if self.agent_def.tools:
                response, raw = self._generate_with_tools(messages, tool_trace)
            else:
                response, raw = self._generate_response(messages)
            response, raw = self._ensure_citation(
                response,
                raw,
                messages,
            )
            return self._build_answer(
                response,
                raw,
                retrieved_ids,
                tool_trace,
            )
        except Exception as error:
            logger.exception("Agent run failed")
            return AgentAnswer(
                answer=self.agent_def.system_prompt.refusal_template,
                citations=[],
                refused=True,
                retrieved_chunk_ids=retrieved_ids,
                tool_calls=tool_trace,
                raw=f"ERROR: {error}",
            )

    def _ensure_citation(
        self,
        response: AgentResponse,
        raw: str,
        messages: list[dict[str, object]],
    ) -> tuple[AgentResponse, str]:
        """Retry citation-free answers once, then use qualifying retrieved evidence."""
        filtered_response = self._drop_unretrieved_citations(response)
        if filtered_response.citations != response.citations:
            raw = f"{raw}\n[post-check: Removed citations that were not retrieved.]"
        response = filtered_response
        if response.refused or response.citations:
            return response, raw

        try:
            citation_prompt = load_prompt("citation_repair")
            retry_messages = [
                *messages,
                {"role": "assistant", "content": raw},
                {"role": "user", "content": citation_prompt},
            ]
            retry_response = self.llm.chat(
                retry_messages,
                model=self.agent_def.model,
                schema=AgentResponse,
            )
            if not isinstance(retry_response, AgentResponse):
                raise TypeError("LLM did not return a validated AgentResponse")
            response = self._drop_unretrieved_citations(retry_response)
            raw = retry_response.model_dump_json()
            if response.citations != retry_response.citations:
                raw = f"{raw}\n[post-check: Removed citations that were not retrieved.]"
        except Exception as error:
            logger.warning("Citation repair failed: %s", error)
            retry_output = error.raw_output if isinstance(error, LLMBadOutput) else ""
            raw = f"{raw}\n[citation retry failed: {error}; output: {retry_output}]"

        if response.refused or response.citations:
            return response, raw
        return self._auto_cite_if_relevant(response, raw)

    def _drop_unretrieved_citations(self, response: AgentResponse) -> AgentResponse:
        """Remove citation IDs that are not in the retrieved context."""
        retrieved_ids = {item.chunk.id for item in self.last_retrieved}
        valid_citations = [
            citation for citation in response.citations if citation in retrieved_ids
        ]
        return response.model_copy(update={"citations": valid_citations})

    def _auto_cite_if_relevant(
        self,
        response: AgentResponse,
        raw: str,
    ) -> tuple[AgentResponse, str]:
        """Attach only the strongest retrieved chunk when it clears min_score."""
        if response.refused or not self.last_retrieved:
            return response, raw
        best = max(self.last_retrieved, key=lambda item: item.relevance)
        if best.relevance < self.agent_def.retrieval.min_score:
            return response, raw
        response = response.model_copy(update={"citations": [best.chunk.id]})
        return response, f"{raw}\n[auto-citation fallback: {best.chunk.id}]"

    def _cache_key(self) -> str:
        """Hash source content, retrieval settings, and embedding model identity."""
        source = [
            {
                "path": document.path,
                "type": document.type,
                "text": document.text,
                "columns": document.columns,
                "rows": document.rows,
            }
            for document in self.documents
        ]
        cache_payload = {
            "documents": source,
            "retrieval": self.agent_def.retrieval.model_dump(mode="json"),
            "embedding_model": EMBED_MODEL,
        }
        serialized = json.dumps(
            cache_payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    def _rewrite_question(self, question: str) -> str:
        """Rewrite a query when enabled, falling back to the original question."""
        if not self.agent_def.retrieval.query_rewrite:
            return question
        try:
            prompt = load_prompt("query_rewrite", question=question)
            rewritten = self.llm.chat(
                [{"role": "user", "content": prompt}],
                model=self.agent_def.model,
            )
            if isinstance(rewritten, str) and rewritten.strip():
                return rewritten.strip()
            logger.warning("Query rewrite returned no text; using the original question")
        except Exception:
            logger.exception("Query rewrite failed; using the original question")
        return question

    def _build_messages(
        self,
        question: str,
        retrieved: list[ScoredChunk],
    ) -> list[dict[str, object]]:
        """Render the agent instructions and labelled retrieved context."""
        context = "\n\n".join(
            f"[{result.chunk.id}]\n{result.chunk.text}" for result in retrieved
        )
        rules = "\n".join(
            f"{index}. {rule}"
            for index, rule in enumerate(self.agent_def.system_prompt.rules, start=1)
        ) or "- None"
        must_refuse = "\n".join(
            f"- {topic}" for topic in self.agent_def.system_prompt.must_refuse
        ) or "- None"
        contract = json.dumps(
            self.agent_def.output_contract.model_dump(mode="json"),
            ensure_ascii=False,
            sort_keys=True,
        )
        system_prompt = load_prompt(
            "agent_system",
            role=self.agent_def.system_prompt.role,
            tone=self.agent_def.system_prompt.tone,
            rules=rules,
            must_refuse=must_refuse,
            refusal_template=self.agent_def.system_prompt.refusal_template,
            output_contract=contract,
            context=context,
            question=question,
        )
        return [{"role": "system", "content": system_prompt}]

    def _generate_response(
        self,
        messages: list[dict[str, object]],
    ) -> tuple[AgentResponse, str]:
        """Generate a schema-validated answer without tool use."""
        try:
            response = self.llm.chat(
                messages,
                model=self.agent_def.model,
                schema=AgentResponse,
            )
        except LLMBadOutput as error:
            return self._fallback_response(error.raw_output, str(error))
        if not isinstance(response, AgentResponse):
            raise TypeError("LLM did not return a validated AgentResponse")
        return response, response.model_dump_json()

    def _generate_with_tools(
        self,
        messages: list[dict[str, object]],
        tool_trace: list[str],
    ) -> tuple[AgentResponse, str]:
        """Run at most three tool calls, allowing one retry after a tool error."""
        tool_names = [tool.name for tool in self.agent_def.tools]
        definitions = to_ollama_tools(tool_names)
        executed = 0
        tool_errors = 0

        while True:
            response = self.llm.chat(
                messages,
                model=self.agent_def.model,
                tools=definitions,
            )
            if not isinstance(response, dict):
                return self._parse_or_repair(str(response), messages)

            content = response.get("content")
            raw = content if isinstance(content, str) else ""
            calls = response.get("tool_calls")
            if not isinstance(calls, list) or not calls:
                return self._parse_or_repair(raw, messages)

            messages.append(
                {
                    "role": "assistant",
                    "content": raw,
                    "tool_calls": calls,
                }
            )
            must_finish = False
            for call in calls:
                if executed >= MAX_TOOL_CALLS:
                    self._append_tool_result(
                        messages,
                        "tool_limit",
                        "ERROR: Maximum tool call count reached.",
                    )
                    must_finish = True
                    continue
                name, arguments = _parse_tool_call(call)
                result = self._execute_tool(name, arguments)
                executed += 1
                tool_trace.append(
                    f"{name}({json.dumps(arguments, ensure_ascii=False, sort_keys=True)})"
                    f" -> {result}"
                )
                self._append_tool_result(messages, name, result)
                if result.startswith("ERROR:"):
                    tool_errors += 1
                    if tool_errors > 1:
                        must_finish = True

            if executed >= MAX_TOOL_CALLS or must_finish:
                return self._generate_response(messages)

    def _execute_tool(self, name: str, arguments: dict[str, object]) -> str:
        """Invoke a registered tool and convert registry errors into tool output."""
        try:
            tool = get(name, docs_path=str(self.docs_path))
            return tool.run(arguments)
        except Exception as error:
            logger.exception("Could not execute tool %s", name)
            return f"ERROR: {name}: {error}"

    @staticmethod
    def _append_tool_result(
        messages: list[dict[str, object]],
        name: str,
        result: str,
    ) -> None:
        """Feed one tool result back in Ollama's expected message format."""
        messages.append({"role": "tool", "tool_name": name, "content": result})

    def _parse_or_repair(
        self,
        raw: str,
        messages: list[dict[str, object]],
    ) -> tuple[AgentResponse, str]:
        """Validate a tool-enabled final response and retry malformed JSON."""
        try:
            return AgentResponse.model_validate_json(raw), raw
        except Exception as error:
            repair_prompt = load_prompt(
                "agent_repair",
                validation_error=str(error),
            )
            repair_messages = [
                *messages,
                {"role": "assistant", "content": raw},
                {"role": "user", "content": repair_prompt},
            ]
            try:
                response = self.llm.chat(
                    repair_messages,
                    model=self.agent_def.model,
                    schema=AgentResponse,
                )
            except LLMBadOutput as retry_error:
                return self._fallback_response(
                    raw,
                    f"{retry_error}; final invalid output: {retry_error.raw_output}",
                )
            if not isinstance(response, AgentResponse):
                return self._fallback_response(raw, "LLM returned an invalid response type")
            return response, response.model_dump_json()

    @staticmethod
    def _fallback_response(raw: str, note: str) -> tuple[AgentResponse, str]:
        """Build a non-refusal fallback from invalid raw output."""
        response = AgentResponse(answer=raw, citations=[], refused=False)
        return response, f"{raw}\n[validation note: {note}]"

    def _build_answer(
        self,
        response: AgentResponse,
        raw: str,
        retrieved_ids: list[str],
        tool_trace: list[str],
    ) -> AgentAnswer:
        """Apply citation and word-count post-checks without truncating."""
        allowed_ids = set(retrieved_ids)
        citations = [citation for citation in response.citations if citation in allowed_ids]
        notes: list[str] = []
        if len(citations) != len(response.citations):
            notes.append("Removed citations that were not retrieved.")
        word_count = len(response.answer.split())
        max_words = self.agent_def.output_contract.max_words
        if word_count > max_words:
            notes.append(
                f"Answer exceeds max_words ({word_count} > {max_words}); not truncated."
            )
        if notes:
            raw = f"{raw}\n[post-check: {' '.join(notes)}]"
        return AgentAnswer(
            answer=response.answer,
            citations=citations,
            refused=response.refused,
            retrieved_chunk_ids=retrieved_ids,
            tool_calls=tool_trace,
            raw=raw,
        )


def _parse_tool_call(call: object) -> tuple[str, dict[str, object]]:
    """Extract a function name and argument object from an Ollama tool call."""
    if not isinstance(call, dict):
        return "unknown", {}
    function = call.get("function")
    if not isinstance(function, dict):
        return "unknown", {}
    name = function.get("name")
    raw_arguments = function.get("arguments", {})
    if not isinstance(name, str):
        return "unknown", {}
    if isinstance(raw_arguments, str):
        try:
            parsed = json.loads(raw_arguments)
        except json.JSONDecodeError:
            return name, {}
    else:
        parsed = raw_arguments
    return name, parsed if isinstance(parsed, dict) else {}
