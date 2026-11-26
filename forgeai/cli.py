"""Typer command-line entry point for ForgeAI."""

from pathlib import Path

import typer
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt

from forgeai.generator import load_agent
from forgeai.llm import LLM
from forgeai.runner import AgentRunner

app = typer.Typer(help="Build and run grounded LLM agents.")
console = Console()


@app.callback()
def main() -> None:
    """Run ForgeAI commands."""


@app.command()
def chat(
    agent_yaml: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    trace: bool = typer.Option(False, "--trace", help="Show retrieval and tool traces."),
    docs: Path | None = typer.Option(None, "--docs", help="Override the agent documents folder."),
) -> None:
    """Start an interactive chat with an agent YAML definition."""
    try:
        agent_def = load_agent(agent_yaml)
    except Exception as error:
        console.print(f"[red]Could not load agent definition:[/] {error}")
        raise typer.Exit(code=1) from error

    try:
        with LLM() as llm:
            runner = AgentRunner(
                agent_def,
                llm,
                docs_path=str(docs) if docs is not None else None,
                agent_yaml_path=agent_yaml,
            )
            console.print(
                Panel(
                    f"[bold]{agent_def.name}[/bold]\nEnter [bold]exit[/bold] to quit.",
                    title="ForgeAI",
                )
            )
            while True:
                try:
                    question = Prompt.ask("[bold cyan]You[/bold cyan]")
                except EOFError:
                    break
                if question.strip().casefold() == "exit":
                    break
                answer = runner.run(question)
                if answer.refused:
                    console.print("[bold red]REFUSED[/bold red]")
                console.print(answer.answer)
                if answer.citations:
                    console.print(
                        "[dim]Citations: "
                        + ", ".join(answer.citations)
                        + "[/dim]"
                    )
                if trace:
                    console.print("[bold]Retrieved chunks:[/bold]")
                    if runner.last_retrieved:
                        for result in runner.last_retrieved:
                            console.print(
                                f"- {result.chunk.id}: relevance={result.relevance:.3f}, "
                                f"dense={result.dense_sim:.3f}, "
                                f"BM25={result.bm25_raw:.3f}"
                            )
                    else:
                        console.print("- None")
                    console.print("[bold]Tool calls:[/bold]")
                    if answer.tool_calls:
                        for tool_call in answer.tool_calls:
                            console.print(f"- {tool_call}")
                    else:
                        console.print("- None")
    except KeyboardInterrupt:
        console.print("\nGoodbye.")


if __name__ == "__main__":
    app()
