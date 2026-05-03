"""
scripts/demo.py
────────────────
CLI demonstration of the entire AI Agent System.
Runs through all major features without needing a running server.

Usage:
  python scripts/demo.py
  python scripts/demo.py --section leads
  python scripts/demo.py --section agent
  python scripts/demo.py --section automation
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

# ── Make root importable ──────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent.parent))

import typer
from rich import print as rprint
from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table

console = Console()
app = typer.Typer(help="AI Agent System — CLI Demo")


# ══════════════════════════════════════════════════════════════════════════════
# Demo sections
# ══════════════════════════════════════════════════════════════════════════════

async def demo_agent():
    console.rule("[bold cyan]Task 3 & 4 — AI Agent + Workflow Automation[/bold cyan]")
    from agent.core import AIAgent
    from agent.memory import MemoryManager

    mm = MemoryManager()
    agent = AIAgent()

    conversation = [
        "Hello! What tasks can you automate for me?",
        "Can you help me generate a sales report?",
        "What leads have been extracted so far?",
    ]

    session_id = "demo-session-001"
    rprint(Panel("[bold]Multi-turn Conversation Demo[/bold]", style="cyan"))

    for turn, msg in enumerate(conversation, 1):
        console.print(f"\n[yellow]User Turn {turn}:[/yellow] {msg}")
        result = await agent.chat(msg, session_id=session_id)
        console.print(f"[green]Assistant:[/green] {result['response'][:300]}")
        console.print(f"  [dim]Workflow detected: {result['workflow'].get('workflow', 'N/A')}[/dim]")

    console.print(f"\n[dim]Session history: {len(mm.get_history(session_id))} messages stored[/dim]")


async def demo_leads():
    console.rule("[bold magenta]Task 5 — Lead Generation Pipeline[/bold magenta]")
    from leads.extractor import LeadPipeline

    pipeline = LeadPipeline()

    rprint(Panel("[bold]Generating 30 mock leads → cleaning → saving[/bold]", style="magenta"))
    summary = await pipeline.run_mock(count=30)

    table = Table(title="Lead Generation Summary", style="magenta")
    table.add_column("Metric", style="bold")
    table.add_column("Value")
    table.add_row("Total Extracted", str(summary["total_extracted"]))
    table.add_row("After Cleaning", str(summary["after_cleaning"]))
    for tier, count in summary.get("quality_distribution", {}).items():
        table.add_row(f"Quality: {tier}", str(count))
    console.print(table)

    if summary.get("saved_files"):
        console.print(f"\n[dim]Files saved:[/dim]")
        for fmt, path in summary["saved_files"].items():
            console.print(f"  [green]✓[/green] {fmt.upper()}: {path}")

    if summary.get("sample"):
        console.print("\n[bold]Sample Lead:[/bold]")
        sample = summary["sample"][0]
        syntax = Syntax(json.dumps(sample, indent=2, default=str), "json", theme="monokai")
        console.print(syntax)


async def demo_automation():
    console.rule("[bold yellow]Task 4 — Automation Workflows[/bold yellow]")
    from automation.engine import AutomationEngine, WorkflowType

    engine = AutomationEngine()

    # ── Email Processing ──────────────────────────────────────────────────────
    rprint(Panel("[bold]Email Processing Automation[/bold]", style="yellow"))
    email_text = """
    From: sarah.johnson@bigclient.com
    Subject: URGENT — Contract renewal deadline tomorrow
    
    Hi,
    
    I wanted to follow up on our contract renewal discussion from last week.
    The current contract expires on May 1st and we need a decision by EOD today.
    
    We're looking at Option B ($45,000/year) if you can include the extra support tier.
    
    Please confirm ASAP. Also, can we schedule a 15-minute call at 3 PM?
    
    Best,
    Sarah Johnson
    VP of Operations, BigClient Corp
    """

    result = await engine.run(
        workflow=WorkflowType.EMAIL_PROCESSING,
        context={"email_content": email_text},
    )
    console.print(f"[green]Status:[/green] {result['status']}")
    if result["status"] == "success":
        console.print(f"[dim]Elapsed: {result['elapsed_seconds']}s[/dim]")
        syntax = Syntax(json.dumps(result["result"], indent=2, default=str), "json", theme="monokai")
        console.print(syntax)

    # ── Data Analysis ─────────────────────────────────────────────────────────
    console.print()
    rprint(Panel("[bold]Data Analysis Automation[/bold]", style="yellow"))

    sales_data = [
        {"month": "Jan", "revenue": 45000, "leads": 120, "conversions": 18},
        {"month": "Feb", "revenue": 52000, "leads": 145, "conversions": 22},
        {"month": "Mar", "revenue": 61000, "leads": 178, "conversions": 31},
        {"month": "Apr", "revenue": 48000, "leads": 130, "conversions": 19},
        {"month": "May", "revenue": 73000, "leads": 210, "conversions": 38},
    ]

    result = await engine.run(
        workflow=WorkflowType.DATA_ANALYSIS,
        context={"data": sales_data, "question": "Identify revenue trends and conversion rate"},
    )

    if result["status"] == "success":
        stats = result["result"]["statistics"]
        table = Table(title="Dataset Statistics", style="yellow")
        table.add_column("Field")
        table.add_column("Info")
        table.add_row("Rows", str(stats["rows"]))
        table.add_row("Columns", ", ".join(stats["columns"]))
        console.print(table)
        console.print(f"\n[bold]AI Insights:[/bold]")
        console.print(result["result"]["ai_insights"][:500])


async def demo_api():
    console.rule("[bold blue]Task 7 — API Endpoints Overview[/bold blue]")

    table = Table(title="REST API Endpoints", style="blue", show_lines=True)
    table.add_column("Method", style="bold")
    table.add_column("Endpoint")
    table.add_column("Description")

    endpoints = [
        ("GET",    "/",                              "Health check"),
        ("GET",    "/health",                         "System health + stats"),
        ("GET",    "/docs",                           "Swagger UI"),
        ("POST",   "/api/v1/agent/input",             "Store user message"),
        ("POST",   "/api/v1/agent/process",           "Chat with AI agent"),
        ("GET",    "/api/v1/agent/output",            "Retrieve session history"),
        ("DELETE", "/api/v1/agent/session/{id}",      "Clear session"),
        ("POST",   "/api/v1/automation/email",        "Process email"),
        ("POST",   "/api/v1/automation/report",       "Generate report"),
        ("POST",   "/api/v1/automation/analyse",      "Analyse dataset"),
        ("GET",    "/api/v1/automation/jobs",         "List scheduled jobs"),
        ("POST",   "/api/v1/leads/github",            "Extract GitHub leads"),
        ("POST",   "/api/v1/leads/mock",              "Generate mock leads"),
        ("GET",    "/api/v1/leads/latest",            "Load saved leads"),
    ]

    for method, path, desc in endpoints:
        colour = {"GET": "green", "POST": "blue", "DELETE": "red"}.get(method, "white")
        table.add_row(f"[{colour}]{method}[/{colour}]", path, desc)

    console.print(table)
    console.print("\n[bold]Start the server:[/bold]")
    console.print("  [cyan]uvicorn main:app --reload --port 8000[/cyan]")
    console.print("  Then open: [link=http://localhost:8000/docs]http://localhost:8000/docs[/link]")


# ══════════════════════════════════════════════════════════════════════════════
# CLI entry point
# ══════════════════════════════════════════════════════════════════════════════

@app.command()
def main(
    section: str = typer.Option(
        "all",
        "--section", "-s",
        help="Which demo to run: all | agent | leads | automation | api",
    )
):
    console.print(
        Panel.fit(
            "[bold white]AI AGENT SYSTEM — DEMONSTRATION[/bold white]\n"
            "[dim]Senior Architect Edition | FastAPI + OpenAI + Automation[/dim]",
            style="bold blue",
        )
    )

    async def run():
        if section in ("all", "agent"):
            await demo_agent()
        if section in ("all", "leads"):
            await demo_leads()
        if section in ("all", "automation"):
            await demo_automation()
        if section in ("all", "api"):
            await demo_api()

    asyncio.run(run())
    console.print("\n[bold green]✅ Demo complete![/bold green]")


if __name__ == "__main__":
    app()  