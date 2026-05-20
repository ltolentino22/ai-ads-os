"""ai-ads CLI — operate the system from the terminal."""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import structlog
import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from .agents.orchestrator import Orchestrator
from .agents.risk_officer import RiskOfficer
from .agents.strategist import StrategistAgent
from .config import load_settings
from .core.executor import Executor
from .core.models import AccountState, DecisionCard, RiskReview, StrategistReport
from .core.scoring import derive_all
from .integrations.meta import MetaClient
from .integrations.meta_writes import MetaWrites
from .memory.episodic import EpisodicMemory
from .workers.attribution import AttributionWorker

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


def _render_bandit_campaign(campaign_name: str, allocations: list[Any]) -> None:
    table = Table(
        title=f"Bandit allocations · {campaign_name}",
        show_lines=False,
    )
    table.add_column("Adset", overflow="fold", max_width=36)
    table.add_column("Current", justify="right")
    table.add_column("Proposed", justify="right")
    table.add_column("Δ%", justify="right")
    table.add_column("Sampled ROAS", justify="right")
    table.add_column("mean ± std", justify="right")
    table.add_column("N", justify="right")
    for a in allocations:
        sign = "+" if a.pct_change >= 0 else ""
        color = "green" if a.pct_change > 5 else "red" if a.pct_change < -5 else "yellow"
        table.add_row(
            a.adset_name,
            f"{a.current_daily:.2f}",
            f"{a.proposed_daily:.2f}",
            f"[{color}]{sign}{a.pct_change:.1f}%[/{color}]",
            f"{a.sampled_roas:.2f}",
            f"{a.posterior_mean:.2f} ± {a.posterior_std:.2f}",
            str(a.n_observations),
        )
    console.print(table)


def _render_fatigue(report: Any) -> None:
    if not report.findings:
        console.print("[green]No fatigue signals on active ads.[/green]")
        return
    table = Table(
        title=f"Fatigue findings ({len(report.findings)} scanned, "
        f"{len(report.critical)} critical)",
        show_lines=False,
    )
    table.add_column("Ad", overflow="fold", max_width=40)
    table.add_column("Score", justify="right")
    table.add_column("Bucket", justify="center")
    table.add_column("Signals", overflow="fold", max_width=50)
    bucket_color = {
        "healthy": "green",
        "monitor": "cyan",
        "prepare": "yellow",
        "rotate": "red",
    }
    for f in report.findings:
        color = bucket_color.get(f.bucket, "white")
        table.add_row(
            f.entity_name,
            f"{f.score:.1f}",
            f"[{color}]{f.bucket}[/{color}]",
            "; ".join(f.signals) if f.signals else "—",
        )
    console.print(table)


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


# ─────────────────────────────────────────────────────────────────────
# sprint two: tick (multi-agent) + fatigue
# ─────────────────────────────────────────────────────────────────────


@app.command()
def tick(
    max_campaigns: int = typer.Option(25, help="Cap campaigns pulled."),
    skip_strategist: bool = typer.Option(
        False, "--skip-strategist", help="Don't run the Opus Strategist this tick."
    ),
) -> None:
    """One full multi-agent pass: snapshot → fatigue + scaling + strategist → persist."""
    _setup_logging()
    s = load_settings()
    mem = EpisodicMemory(s.db_path)

    client = MetaClient(
        access_token=s.meta_access_token,
        ad_account_id=s.meta_ad_account_id,
        app_id=s.meta_app_id,
        app_secret=s.meta_app_secret,
    )
    with console.status("[bold cyan]Snapshot..."):
        state = client.snapshot(max_campaigns=max_campaigns)
        derive_all(state)
    snap_id = mem.save_snapshot(state)
    _render_state_summary(state, snap_id)

    orch = Orchestrator(
        anthropic_api_key=s.anthropic_api_key,
        memory=mem,
        meta_client=client,
        strategist_model=s.default_model,
        run_strategist=not skip_strategist,
    )
    with console.status("[bold magenta]Multi-agent tick..."):
        report = orch.tick(state)

    # Persist as a StrategistReport-shaped row so existing memory / CLI
    # commands (log, actionable, execute) keep working unchanged.
    persisted = StrategistReport(
        generated_at=datetime.now(UTC),
        account_id=state.account_id,
        model="orchestrator",
        summary=" | ".join(report.notes),
        decisions=report.decisions,
    )
    mem.save_report(snap_id, persisted)

    console.print()
    console.print(Panel(" | ".join(report.notes), title="Orchestrator notes", border_style="cyan"))
    _render_fatigue(report.fatigue) if report.fatigue else None
    _render_report(persisted)


@app.command()
def bandit(
    max_campaigns: int = typer.Option(25, help="Cap campaigns pulled."),
    seed: int = typer.Option(None, help="Random seed for reproducible sampling."),
) -> None:
    """Run only the Thompson sampling bandit allocator (ABO campaigns)."""
    _setup_logging()
    s = load_settings()
    mem = EpisodicMemory(s.db_path)

    client = MetaClient(
        access_token=s.meta_access_token,
        ad_account_id=s.meta_ad_account_id,
        app_id=s.meta_app_id,
        app_secret=s.meta_app_secret,
    )
    with console.status("[bold cyan]Snapshot..."):
        state = client.snapshot(max_campaigns=max_campaigns)
        derive_all(state)
    mem.save_snapshot(state)

    from .agents.bandit import BanditAllocator, BanditPolicy
    policy = BanditPolicy()
    policy.rng_seed = seed
    allocator = BanditAllocator(memory=mem, meta_client=client, policy=policy)
    cards: list[DecisionCard] = []
    for c in state.campaigns:
        if c.status.value != "active":
            continue
        allocations = allocator.allocate(c, state.account_id)
        if not allocations:
            continue
        _render_bandit_campaign(c.name, allocations)
        from .agents.bandit import _allocation_to_cards
        cards.extend(_allocation_to_cards(allocations, policy))

    if not cards:
        console.print("[yellow]No actionable reallocations (need more data or no ABO campaigns).[/yellow]")
        return

    # Persist as a StrategistReport-shaped row so `actionable` / `execute` work.
    persisted = StrategistReport(
        generated_at=datetime.now(UTC),
        account_id=state.account_id,
        model="bandit",
        summary=f"Bandit reallocator emitted {len(cards)} decisions",
        decisions=cards,
    )
    snap_id = mem.latest_snapshot(state.account_id)
    if snap_id is not None:
        # save_report needs a snapshot row id, not the AccountState; refetch the id.
        # latest_snapshot returns AccountState — we need the row id, so re-save quickly.
        pass
    # Simpler: just save a fresh snapshot reference.
    sid = mem.save_snapshot(state)
    mem.save_report(sid, persisted)
    console.print(f"\n[dim]Persisted {len(cards)} bandit decisions. "
                  f"Run `ai-ads actionable` to review.[/dim]")


@app.command()
def fatigue(
    max_campaigns: int = typer.Option(25, help="Cap campaigns pulled."),
) -> None:
    """Run only the Fatigue Detector and show the table."""
    _setup_logging()
    s = load_settings()
    mem = EpisodicMemory(s.db_path)

    client = MetaClient(
        access_token=s.meta_access_token,
        ad_account_id=s.meta_ad_account_id,
        app_id=s.meta_app_id,
        app_secret=s.meta_app_secret,
    )
    with console.status("[bold cyan]Snapshot..."):
        state = client.snapshot(max_campaigns=max_campaigns)
        derive_all(state)
    mem.save_snapshot(state)

    from .agents.fatigue import FatigueDetector
    report = FatigueDetector(memory=mem).score_account(state)
    if not report.findings:
        console.print("[yellow]No active ads to score.[/yellow]")
        return
    _render_fatigue(report)


# ─────────────────────────────────────────────────────────────────────
# sprint one: execute / approve / attribute / outcomes
# ─────────────────────────────────────────────────────────────────────


@app.command()
def actionable(
    limit: int = typer.Option(20, help="How many actionable decisions to show."),
) -> None:
    """List decisions that are eligible to execute (no terminal execution yet)."""
    _setup_logging()
    s = load_settings()
    mem = EpisodicMemory(s.db_path)
    rows = mem.list_actionable_decisions(s.meta_ad_account_id, limit=limit)
    if not rows:
        console.print("[yellow]No actionable decisions. Run `ai-ads decide` first.[/yellow]")
        return
    table = Table(title=f"Actionable decisions ({len(rows)})", show_lines=False)
    table.add_column("ID", style="dim", overflow="fold", max_width=10)
    table.add_column("Action", style="bold")
    table.add_column("Target")
    table.add_column("Conf", justify="right")
    table.add_column("Prio", justify="right")
    table.add_column("Risk", justify="center")
    for did, card in rows:
        review = mem.latest_risk_review(did)
        risk_cell = (
            "[green]approve[/green]" if review and review.verdict == "approve"
            else "[yellow]escalate[/yellow]" if review and review.verdict == "escalate"
            else "[red]veto[/red]" if review and review.verdict == "veto"
            else "[dim]—[/dim]"
        )
        table.add_row(
            did[:8],
            card.proposal.action,
            f"{card.proposal.target.level}:{card.proposal.target.name or card.proposal.target.id}",
            f"{card.confidence:.2f}",
            f"{card.priority_score:.2f}",
            risk_cell,
        )
    console.print(table)
    console.print(
        "\n[dim]Run `ai-ads execute --id <ID>` to act on one. Add `--dry-run` to preview.[/dim]"
    )


@app.command()
def execute(
    decision_id: str = typer.Option(..., "--id", help="Decision ID (or 8-char prefix)."),
    dry_run: bool = typer.Option(True, help="Don't actually call Meta; show what would happen."),
    approve: bool = typer.Option(
        False,
        "--approve",
        help="Treat this as human-approved (required in suggest mode for execution).",
    ),
    max_campaigns: int = typer.Option(25, help="Cap campaigns pulled for the fresh snapshot."),
) -> None:
    """Run a single decision through risk review and (optionally) execute."""
    _setup_logging()
    s = load_settings()
    mem = EpisodicMemory(s.db_path)

    card_id = _resolve_decision_id(mem, s.meta_ad_account_id, decision_id)
    if card_id is None:
        console.print(f"[red]Decision {decision_id!r} not found.[/red]")
        sys.exit(1)
    card = mem.get_decision(card_id)
    if card is None:
        console.print(f"[red]Decision {card_id!r} disappeared.[/red]")
        sys.exit(1)

    client = MetaClient(
        access_token=s.meta_access_token,
        ad_account_id=s.meta_ad_account_id,
        app_id=s.meta_app_id,
        app_secret=s.meta_app_secret,
    )
    with console.status("[bold cyan]Pulling fresh snapshot..."):
        state = client.snapshot(max_campaigns=max_campaigns)
        derive_all(state)
    mem.save_snapshot(state)

    risk = RiskOfficer(api_key=s.anthropic_api_key, model="claude-sonnet-4-6")
    executor = Executor(memory=mem, risk_officer=risk, writes=MetaWrites(), mode=s.mode)

    with console.status("[bold magenta]Risk review + executor..."):
        ex = executor.execute(
            decision_id=card_id,
            card=card,
            state=state,
            human_approved=approve,
            dry_run=dry_run,
        )
    review = mem.latest_risk_review(card_id)
    _render_execution(card, review, ex, dry_run=dry_run)


@app.command()
def attribute(
    horizon_hours: int = typer.Option(24, help="Wait window before measuring."),
    max_executions: int = typer.Option(25, help="Cap per run."),
) -> None:
    """Run the attribution worker once — close the learning loop."""
    _setup_logging()
    s = load_settings()
    mem = EpisodicMemory(s.db_path)
    client = MetaClient(
        access_token=s.meta_access_token,
        ad_account_id=s.meta_ad_account_id,
        app_id=s.meta_app_id,
        app_secret=s.meta_app_secret,
    )
    worker = AttributionWorker(memory=mem, meta=client, horizon_hours=horizon_hours)
    with console.status(f"[bold cyan]Attribution (horizon={horizon_hours}h)..."):
        produced = worker.run_once(max_executions=max_executions)
    if not produced:
        console.print("[yellow]No executions ripe for attribution yet.[/yellow]")
        return
    table = Table(title=f"Outcomes produced ({len(produced)})")
    table.add_column("Execution", style="dim")
    table.add_column("Reward", justify="right")
    table.add_column("Notes")
    for o in produced:
        reward_str = f"{o.reward:+.3f}" if o.reward is not None else "—"
        color = "green" if (o.reward or 0) > 0.05 else "red" if (o.reward or 0) < -0.05 else "yellow"
        table.add_row(o.execution_id[:8], f"[{color}]{reward_str}[/{color}]", o.notes or "")
    console.print(table)


@app.command()
def outcomes(
    limit: int = typer.Option(20, help="How many recent outcomes to show."),
) -> None:
    """Show recent measured outcomes."""
    _setup_logging()
    s = load_settings()
    mem = EpisodicMemory(s.db_path)
    rows = mem.recent_outcomes(s.meta_ad_account_id, limit=limit)
    if not rows:
        console.print("[yellow]No outcomes yet. Run `ai-ads attribute` after executions land.[/yellow]")
        return
    table = Table(title=f"Recent outcomes ({len(rows)})", show_lines=False)
    table.add_column("Measured at", style="dim")
    table.add_column("Reward", justify="right")
    table.add_column("Horizon", justify="right")
    table.add_column("Notes")
    for o in rows:
        reward_str = f"{o.reward:+.3f}" if o.reward is not None else "—"
        color = "green" if (o.reward or 0) > 0.05 else "red" if (o.reward or 0) < -0.05 else "yellow"
        table.add_row(
            o.measured_at.strftime("%Y-%m-%d %H:%M"),
            f"[{color}]{reward_str}[/{color}]",
            f"{o.horizon_hours}h",
            o.notes or "",
        )
    console.print(table)


# ─────────────────────────────────────────────────────────────────────
# helpers
# ─────────────────────────────────────────────────────────────────────


def _resolve_decision_id(mem: EpisodicMemory, account_id: str, prefix: str) -> str | None:
    """Allow short prefixes for ergonomic CLI use."""
    if len(prefix) >= 32:
        return prefix
    rows = mem.list_actionable_decisions(account_id, limit=200)
    matches = [did for did, _ in rows if did.startswith(prefix)]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        return None
    console.print(f"[red]Prefix {prefix!r} is ambiguous; matches:[/red]")
    for m in matches[:10]:
        console.print(f"  {m}")
    return None


def _render_execution(
    card: DecisionCard,
    review: RiskReview | None,
    ex: Any,
    dry_run: bool,
) -> None:
    rv = (
        f"[green]{review.verdict}[/green]"
        if review and review.verdict == "approve"
        else f"[yellow]{review.verdict}[/yellow]"
        if review and review.verdict == "escalate"
        else f"[red]{review.verdict}[/red]"
        if review
        else "—"
    )
    status_color = {
        "succeeded": "green",
        "executing": "cyan",
        "pending_approval": "yellow",
        "vetoed": "red",
        "failed": "red",
        "skipped": "dim",
    }.get(ex.status, "white")

    body_lines = [
        f"[bold]{card.proposal.action}[/bold] → "
        f"{card.proposal.target.level}:{card.proposal.target.name or card.proposal.target.id}",
        f"Risk verdict: {rv}   reason: {review.reason if review else '—'}",
        f"Status: [{status_color}]{ex.status}[/{status_color}]   mode: {ex.mode}   "
        f"dry_run: {dry_run}",
    ]
    if ex.platform_response:
        body_lines.append(f"\n[dim]Platform response:[/dim] {json.dumps(ex.platform_response)}")
    if ex.error:
        body_lines.append(f"\n[red]Error:[/red] {ex.error}")
    console.print(Panel("\n".join(body_lines), title=f"Execution {ex.id[:8]}", border_style=status_color))


if __name__ == "__main__":
    app()
