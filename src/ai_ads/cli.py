"""ai-ads CLI — operate the system from the terminal."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import structlog
import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from .agents.strategist import StrategistAgent
from .config import load_settings
from .core.models import AccountState, StrategistReport
from .core.scoring import derive_all
from .integrations.meta import MetaClient
from .memory.episodic import EpisodicMemory

app = typer.Typer(
    name="ai-ads",
    help="AI Ads Operating System — autonomous media buying.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()


def _setup_logging() -> None:
    structlog.configure(
        processors=[
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.dev.ConsoleRenderer(),
        ]
    )


# ─────────────────────────────────────────────────────────────────────


@app.command()
def scan(
    max_campaigns: int = typer.Option(25, help="Cap campaigns pulled. Keeps first run fast."),
    output: Path | None = typer.Option(None, help="Optional path to dump snapshot JSON."),
) -> None:
    """Pull a fresh AccountState from Meta and persist it."""
    _setup_logging()
    s = load_settings()

    client = MetaClient(
        access_token=s.meta_access_token,
        ad_account_id=s.meta_ad_account_id,
        app_id=s.meta_app_id,
        app_secret=s.meta_app_secret,
    )
    with console.status("[bold cyan]Pulling Meta snapshot..."):
        state = client.snapshot(max_campaigns=max_campaigns)
        derive_all(state)

    mem = EpisodicMemory(s.db_path)
    snap_id = mem.save_snapshot(state)

    _render_state_summary(state, snap_id)

    if output:
        output.write_text(state.model_dump_json(indent=2))
        console.print(f"\n[dim]Snapshot written to {output}[/dim]")


@app.command()
def decide(
    max_campaigns: int = typer.Option(25, help="Cap campaigns pulled."),
    show_raw: bool = typer.Option(False, help="Print the raw model output."),
) -> None:
    """Pull a snapshot AND run the Strategist Agent on it."""
    _setup_logging()
    s = load_settings()

    client = MetaClient(
        access_token=s.meta_access_token,
        ad_account_id=s.meta_ad_account_id,
        app_id=s.meta_app_id,
        app_secret=s.meta_app_secret,
    )
    with console.status("[bold cyan]Pulling Meta snapshot..."):
        state = client.snapshot(max_campaigns=max_campaigns)
        derive_all(state)

    mem = EpisodicMemory(s.db_path)
    snap_id = mem.save_snapshot(state)
    _render_state_summary(state, snap_id)

    agent = StrategistAgent(api_key=s.anthropic_api_key, model=s.default_model)
    with console.status(f"[bold magenta]Strategist thinking ({s.default_model})..."):
        report = agent.run(state)

    mem.save_report(snap_id, report)
    _render_report(report, show_raw=show_raw)


@app.command()
def log(
    limit: int = typer.Option(20, help="How many recent decisions to show."),
) -> None:
    """Show recent decisions stored in episodic memory."""
    _setup_logging()
    s = load_settings()
    mem = EpisodicMemory(s.db_path)
    decisions = mem.recent_decisions(s.meta_ad_account_id, limit=limit)
    if not decisions:
        console.print("[yellow]No decisions yet. Run `ai-ads decide` first.[/yellow]")
        return
    table = Table(title=f"Recent decisions ({len(decisions)})", show_lines=False)
    table.add_column("Action", style="bold")
    table.add_column("Target")
    table.add_column("Conf", justify="right")
    table.add_column("Prio", justify="right")
    table.add_column("Rationale", max_width=60, overflow="fold")
    for d in decisions:
        table.add_row(
            d.proposal.action,
            f"{d.proposal.target.level}:{d.proposal.target.name or d.proposal.target.id}",
            f"{d.confidence:.2f}",
            f"{d.priority_score:.2f}",
            d.rationale,
        )
    console.print(table)


@app.command()
def doctor() -> None:
    """Verify config, Anthropic + Meta credentials work."""
    _setup_logging()
    try:
        s = load_settings()
    except Exception as e:
        console.print(f"[red]Config invalid:[/red] {e}")
        sys.exit(1)
    console.print("[green]✓[/green] env loaded")
    console.print(f"  account: {s.meta_ad_account_id}")
    console.print(f"  mode:    {s.mode.value}")
    console.print(f"  model:   {s.default_model}")
    console.print(f"  db:      {s.db_path}")

    try:
        client = MetaClient(
            access_token=s.meta_access_token,
            ad_account_id=s.meta_ad_account_id,
            app_id=s.meta_app_id,
            app_secret=s.meta_app_secret,
        )
        info = client._account_info()
        console.print(f"[green]✓[/green] Meta reachable — account: {info.get('name', '?')}")
    except Exception as e:
        console.print(f"[red]✗[/red] Meta call failed: {e}")
        sys.exit(2)

    try:
        from anthropic import Anthropic
        a = Anthropic(api_key=s.anthropic_api_key)
        a.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=10,
            messages=[{"role": "user", "content": "ping"}],
        )
        console.print("[green]✓[/green] Anthropic reachable")
    except Exception as e:
        console.print(f"[red]✗[/red] Anthropic call failed: {e}")
        sys.exit(3)

    console.print("\n[bold green]All green.[/bold green] You can run `ai-ads decide`.")


# ─────────────────────────────────────────────────────────────────────
# rendering
# ─────────────────────────────────────────────────────────────────────


def _render_state_summary(state: AccountState, snapshot_id: str) -> None:
    roas = (
        state.total_revenue_7d / state.total_spend_7d if state.total_spend_7d else None
    )
    health = f"{state.health_score:.0f}/100" if state.health_score is not None else "—"
    body = (
        f"[bold]{state.account_name or state.account_id}[/bold]  "
        f"({state.platform.value}, {state.currency})\n"
        f"7d spend: [cyan]{state.total_spend_7d:,.2f}[/cyan]   "
        f"7d revenue: [cyan]{state.total_revenue_7d:,.2f}[/cyan]   "
        f"ROAS: [cyan]{roas:.2f}[/cyan]" if roas else
        f"[bold]{state.account_name or state.account_id}[/bold]  "
        f"({state.platform.value}, {state.currency})\n"
        f"7d spend: [cyan]{state.total_spend_7d:,.2f}[/cyan]   "
        f"7d revenue: [cyan]{state.total_revenue_7d:,.2f}[/cyan]"
    )
    body += f"\nHealth: {health}   Campaigns: {len(state.campaigns)}   snap={snapshot_id[:8]}"
    console.print(Panel(body, title="Account snapshot", border_style="cyan"))


def _render_report(report: StrategistReport, show_raw: bool = False) -> None:
    console.print()
    console.print(Panel(report.summary, title="Strategist summary", border_style="magenta"))
    if not report.decisions:
        console.print("[yellow]No decisions emitted.[/yellow]")
        if show_raw and report.raw_model_output:
            console.print(Panel(report.raw_model_output, title="raw output", border_style="dim"))
        return

    for i, d in enumerate(report.decisions, 1):
        title = (
            f"#{i}  [bold]{d.proposal.action}[/bold] → "
            f"{d.proposal.target.level}:{d.proposal.target.name or d.proposal.target.id}  "
            f"(conf {d.confidence:.0%}, prio {d.priority_score:.0%})"
        )
        lines = [d.rationale, ""]
        if d.supporting_signals:
            lines.append("[dim]Signals:[/dim]")
            lines.extend(f"  • {s}" for s in d.supporting_signals)
        if d.risks:
            lines.append("\n[dim]Risks:[/dim]")
            lines.extend(f"  • {r}" for r in d.risks)
        if d.alternatives_considered:
            lines.append("\n[dim]Alternatives:[/dim]")
            lines.extend(f"  • {a}" for a in d.alternatives_considered)
        if d.proposal.params:
            lines.append(f"\n[dim]Params:[/dim] {json.dumps(d.proposal.params)}")
        lines.append(
            f"\n[dim]Reversible:[/dim] {d.reversible} ({d.reversal_cost})   "
            f"[dim]Needs approval:[/dim] {d.requires_human_approval}"
        )
        color = "green" if d.confidence > 0.7 else "yellow" if d.confidence > 0.4 else "red"
        console.print(Panel("\n".join(lines), title=title, border_style=color))

    if show_raw and report.raw_model_output:
        console.print(Panel(report.raw_model_output, title="raw output", border_style="dim"))


if __name__ == "__main__":
    app()
