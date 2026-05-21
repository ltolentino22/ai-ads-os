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

from .agents.creative import CreativeLead
from .agents.launch import LaunchAgent
from .agents.orchestrator import Orchestrator
from .agents.risk_officer import RiskOfficer
from .agents.strategist import StrategistAgent
from .config import load_settings
from .core.executor import Executor
from .core.models import (
    AccountState,
    BrandProfile,
    CreativeBrief,
    DecisionCard,
    LaunchPlan,
    RiskReview,
    StrategistReport,
)
from .core.scoring import derive_all
from .integrations.meta import MetaClient
from .integrations.meta_writes import MetaWriteError, MetaWrites
from .memory.episodic import EpisodicMemory
from .workers.attribution import AttributionWorker

app = typer.Typer(
    name="ai-ads",
    help="AI Ads Operating System — autonomous media buying.",
    no_args_is_help=True,
    add_completion=False,
)
brand_app = typer.Typer(help="Manage the brand profile.", no_args_is_help=True)
creative_app = typer.Typer(help="Generate and inspect creative briefs.", no_args_is_help=True)
launch_app = typer.Typer(help="Convert briefs into paused Meta ad drafts.", no_args_is_help=True)
app.add_typer(brand_app, name="brand")
app.add_typer(creative_app, name="creative")
app.add_typer(launch_app, name="launch")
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


# ─────────────────────────────────────────────────────────────────────
# sprint four: brand profile + creative generation
# ─────────────────────────────────────────────────────────────────────


@brand_app.command("init")
def brand_init(
    brand_name: str = typer.Option(..., help="Brand name."),
    product_name: str = typer.Option(..., help="Primary product."),
    description: str = typer.Option("", help="One-paragraph product description."),
    audience: str = typer.Option("", help="Target audience (psychographic + need)."),
    voice: str = typer.Option("", help="Voice / tone description."),
    url: str = typer.Option(None, help="Product URL."),
    price: str = typer.Option(None, help="Price point, e.g. '$49' or '$30-50'."),
) -> None:
    """Create or overwrite the brand profile for this account."""
    _setup_logging()
    s = load_settings()
    mem = EpisodicMemory(s.db_path)
    profile = BrandProfile(
        account_id=s.meta_ad_account_id,
        brand_name=brand_name,
        product_name=product_name,
        product_description=description,
        product_url=url,
        target_audience=audience,
        value_proposition="",
        price_point=price,
        voice_tone=voice,
        updated_at=datetime.now(UTC),
    )
    mem.upsert_brand_profile(profile)
    console.print(f"[green]✓[/green] Brand profile saved for {s.meta_ad_account_id}.")
    console.print("[dim]Tip: refine with `ai-ads brand set --field <name> --value <text>`.[/dim]")


@brand_app.command("show")
def brand_show() -> None:
    """Display the current brand profile."""
    _setup_logging()
    s = load_settings()
    mem = EpisodicMemory(s.db_path)
    profile = mem.get_brand_profile(s.meta_ad_account_id)
    if profile is None:
        console.print("[yellow]No brand profile yet. Run `ai-ads brand init`.[/yellow]")
        return
    _render_brand(profile)


_BRAND_FIELDS = {
    "brand_name",
    "product_name",
    "product_description",
    "product_url",
    "target_audience",
    "value_proposition",
    "price_point",
    "voice_tone",
}
_BRAND_LIST_FIELDS = {"do_say", "never_say", "winning_themes"}


@brand_app.command("set")
def brand_set(
    field: str = typer.Option(..., help=f"Field to update. One of: {sorted(_BRAND_FIELDS | _BRAND_LIST_FIELDS)}"),
    value: str = typer.Option(..., help="New value. For list fields use comma-separated values."),
) -> None:
    """Update one field on the brand profile."""
    _setup_logging()
    s = load_settings()
    mem = EpisodicMemory(s.db_path)
    profile = mem.get_brand_profile(s.meta_ad_account_id)
    if profile is None:
        console.print("[yellow]No brand profile yet. Run `ai-ads brand init` first.[/yellow]")
        sys.exit(1)
    if field in _BRAND_FIELDS:
        setattr(profile, field, value)
    elif field in _BRAND_LIST_FIELDS:
        items = [v.strip() for v in value.split(",") if v.strip()]
        setattr(profile, field, items)
    else:
        console.print(f"[red]Unknown field {field!r}.[/red]")
        sys.exit(2)
    profile.updated_at = datetime.now(UTC)
    mem.upsert_brand_profile(profile)
    console.print(f"[green]✓[/green] {field} updated.")


@creative_app.command("generate")
def creative_generate(
    kind: str = typer.Option(..., help="One of: hook, copy, angle, ugc."),
    seed: str = typer.Option(..., "--seed", "-s", help="What you want — a prompt for the Creative Lead."),
    n: int = typer.Option(5, help="How many variations."),
    parent: str = typer.Option(None, "--parent", help="Brief ID (or 8-char prefix) to riff on."),
) -> None:
    """Generate hooks, copies, angles, or UGC scripts."""
    _setup_logging()
    if kind not in {"hook", "copy", "angle", "ugc"}:
        console.print(f"[red]Invalid kind {kind!r}. Use one of: hook, copy, angle, ugc.[/red]")
        sys.exit(1)
    s = load_settings()
    mem = EpisodicMemory(s.db_path)
    lead = CreativeLead(api_key=s.anthropic_api_key, memory=mem)

    parent_id = _resolve_brief_id(mem, s.meta_ad_account_id, parent) if parent else None
    try:
        with console.status(f"[bold magenta]Creative Lead generating {n} {kind}(s)..."):
            briefs = lead.generate(
                account_id=s.meta_ad_account_id,
                kind=kind,  # type: ignore[arg-type]
                seed_prompt=seed,
                n=n,
                parent_brief_id=parent_id,
            )
    except ValueError as e:
        console.print(f"[red]{e}[/red]")
        sys.exit(2)

    if not briefs:
        console.print("[yellow]No valid briefs produced. Try a clearer seed prompt.[/yellow]")
        return
    for b in briefs:
        _render_brief(b)


@creative_app.command("list")
def creative_list(
    kind: str = typer.Option(None, help="Filter by kind: hook|copy|angle|ugc."),
    limit: int = typer.Option(20, help="How many to show."),
) -> None:
    """Recent generated briefs."""
    _setup_logging()
    s = load_settings()
    mem = EpisodicMemory(s.db_path)
    briefs = mem.recent_creative_briefs(s.meta_ad_account_id, kind=kind, limit=limit)
    if not briefs:
        console.print("[yellow]No briefs yet. Use `ai-ads creative generate ...`.[/yellow]")
        return
    table = Table(title=f"Recent briefs ({len(briefs)})", show_lines=False)
    table.add_column("ID", style="dim")
    table.add_column("Kind")
    table.add_column("Summary", overflow="fold", max_width=80)
    table.add_column("When", style="dim")
    for b in briefs:
        summary = _brief_one_liner(b)
        table.add_row(b.id[:8], b.kind, summary, b.generated_at.strftime("%Y-%m-%d %H:%M"))
    console.print(table)


@creative_app.command("show")
def creative_show(
    brief_id: str = typer.Argument(..., help="Brief ID (or 8-char prefix)."),
) -> None:
    """Print one brief in full."""
    _setup_logging()
    s = load_settings()
    mem = EpisodicMemory(s.db_path)
    full_id = _resolve_brief_id(mem, s.meta_ad_account_id, brief_id)
    if full_id is None:
        console.print(f"[red]Brief {brief_id!r} not found.[/red]")
        sys.exit(1)
    brief = mem.get_creative_brief(full_id)
    if brief is None:
        console.print(f"[red]Brief {full_id!r} disappeared.[/red]")
        sys.exit(1)
    _render_brief(brief)


# ─────────────────────────────────────────────────────────────────────
# creative rendering
# ─────────────────────────────────────────────────────────────────────


def _render_brand(p: BrandProfile) -> None:
    body = (
        f"[bold]{p.brand_name}[/bold] · {p.product_name}\n"
        f"{p.product_description or '[dim](no description)[/dim]'}\n"
        f"\n[dim]Audience:[/dim] {p.target_audience or '—'}"
        f"\n[dim]Value prop:[/dim] {p.value_proposition or '—'}"
        f"\n[dim]Price:[/dim] {p.price_point or '—'}"
        f"\n[dim]URL:[/dim] {p.product_url or '—'}"
        f"\n[dim]Voice/tone:[/dim] {p.voice_tone or '—'}"
        f"\n[dim]Do say:[/dim] {', '.join(p.do_say) or '—'}"
        f"\n[dim]Never say:[/dim] {', '.join(p.never_say) or '—'}"
        f"\n[dim]Winning themes:[/dim] {', '.join(p.winning_themes) or '—'}"
    )
    console.print(Panel(body, title=f"Brand profile · {p.account_id}", border_style="cyan"))


def _brief_one_liner(b: CreativeBrief) -> str:
    if b.hook:
        return f"[{b.hook.pattern}] {b.hook.text}"
    if b.ad_copy:
        return b.ad_copy.primary_text
    if b.angle:
        return f"{b.angle.name} — {b.angle.one_liner}"
    if b.ugc_script:
        first = b.ugc_script.scenes[0].on_camera if b.ugc_script.scenes else ""
        return f"{b.ugc_script.name} ({b.ugc_script.duration_seconds}s) — {first[:60]}"
    return "—"


def _render_brief(b: CreativeBrief) -> None:
    title = f"{b.kind} · {b.id[:8]}"
    if b.hook:
        body = (
            f"[bold]{b.hook.text}[/bold]\n"
            f"[dim]pattern:[/dim] {b.hook.pattern}"
            + (f"\n[dim]audience:[/dim] {b.hook.target_audience_hint}"
               if b.hook.target_audience_hint else "")
        )
    elif b.ad_copy:
        body = (
            f"[bold]{b.ad_copy.primary_text}[/bold]\n"
            + (f"[dim]headline:[/dim] {b.ad_copy.headline}\n" if b.ad_copy.headline else "")
            + (f"[dim]description:[/dim] {b.ad_copy.description}\n" if b.ad_copy.description else "")
            + (f"[dim]cta:[/dim] {b.ad_copy.cta}" if b.ad_copy.cta else "")
        )
    elif b.angle:
        a = b.angle
        proof = "\n".join(f"  • {p}" for p in a.proof_points) if a.proof_points else "  —"
        formats = ", ".join(a.suggested_formats) if a.suggested_formats else "—"
        body = (
            f"[bold]{a.name}[/bold] — {a.one_liner}\n"
            f"[dim]Audience:[/dim] {a.target_audience}\n"
            f"\n[dim]Problem:[/dim] {a.problem}"
            f"\n[dim]Agitation:[/dim] {a.agitation}"
            f"\n[dim]Solution:[/dim] {a.solution}"
            f"\n[dim]Proof:[/dim]\n{proof}"
            f"\n[dim]CTA:[/dim] {a.cta}"
            f"\n[dim]Formats:[/dim] {formats}"
        )
    elif b.ugc_script:
        u = b.ugc_script
        scenes = []
        for sc in u.scenes:
            scenes.append(
                f"  [dim]{sc.start_seconds:.1f}-{sc.end_seconds:.1f}s[/dim]  "
                f"[bold]\"{sc.on_camera}\"[/bold]\n"
                + (f"    [dim]on-screen:[/dim] {sc.on_screen_text}\n" if sc.on_screen_text else "")
                + f"    [dim]visual:[/dim] {sc.visual_notes}"
                + (f"\n    [dim]audio:[/dim] {sc.audio_notes}" if sc.audio_notes else "")
            )
        body = (
            f"[bold]{u.name}[/bold]  ({u.duration_seconds}s)\n"
            f"[dim]angle:[/dim] {u.angle_name or '—'}\n"
            f"[dim]captions:[/dim] {u.captions_style}\n\n"
            + "\n\n".join(scenes)
        )
    else:
        body = "(empty brief)"
    console.print(Panel(body, title=title, border_style="magenta"))


def _resolve_brief_id(mem: EpisodicMemory, account_id: str, prefix: str) -> str | None:
    if len(prefix) >= 32:
        return prefix
    rows = mem.recent_creative_briefs(account_id, limit=200)
    matches = [b.id for b in rows if b.id.startswith(prefix)]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        return None
    console.print(f"[red]Prefix {prefix!r} ambiguous; matches:[/red]")
    for m in matches[:10]:
        console.print(f"  {m}")
    return None


# ─────────────────────────────────────────────────────────────────────
# sprint five: launch agent (brief → paused Meta ad)
# ─────────────────────────────────────────────────────────────────────


@launch_app.command("plan")
def launch_plan(
    angle: str = typer.Option(..., "--angle", help="Angle brief ID or 8-char prefix."),
    adset: str = typer.Option(..., "--adset", help="Target Meta adset ID."),
    link: str = typer.Option(..., "--link", help="Destination URL for the ad."),
    copy: str = typer.Option(None, "--copy", help="Optional Copy brief ID or prefix."),
    adset_name: str = typer.Option(None, help="Human-readable adset name for the plan."),
) -> None:
    """Build a LaunchPlan from an Angle (and optional Copy) — no Meta call."""
    _setup_logging()
    s = load_settings()
    mem = EpisodicMemory(s.db_path)
    angle_id = _resolve_brief_id(mem, s.meta_ad_account_id, angle)
    if angle_id is None:
        console.print(f"[red]Angle brief {angle!r} not found.[/red]")
        sys.exit(1)
    copy_id = _resolve_brief_id(mem, s.meta_ad_account_id, copy) if copy else None
    agent = LaunchAgent(api_key=s.anthropic_api_key, memory=mem)
    try:
        plan = agent.plan_from_angle(
            account_id=s.meta_ad_account_id,
            angle_brief_id=angle_id,
            target_adset_id=adset,
            target_adset_name=adset_name,
            link_url=link,
            page_id=s.meta_page_id,
            instagram_actor_id=s.meta_instagram_actor_id,
            copy_brief_id=copy_id,
        )
    except ValueError as e:
        console.print(f"[red]{e}[/red]")
        sys.exit(2)
    _render_plan(plan)


@launch_app.command("shotpackage")
def launch_shotpackage(
    ugc: str = typer.Argument(..., help="UGC brief ID or prefix."),
    output: Path | None = typer.Option(None, "--output", "-o", help="Optional markdown file path."),
) -> None:
    """Generate a creator-ready shot package from a UGC script brief."""
    _setup_logging()
    s = load_settings()
    mem = EpisodicMemory(s.db_path)
    ugc_id = _resolve_brief_id(mem, s.meta_ad_account_id, ugc)
    if ugc_id is None:
        console.print(f"[red]UGC brief {ugc!r} not found.[/red]")
        sys.exit(1)
    agent = LaunchAgent(api_key=s.anthropic_api_key, memory=mem)
    try:
        plan = agent.shot_package(account_id=s.meta_ad_account_id, ugc_brief_id=ugc_id)
    except ValueError as e:
        console.print(f"[red]{e}[/red]")
        sys.exit(2)
    console.print(Panel(
        plan.shot_package_markdown or "(empty)",
        title=f"Shot package · {plan.id[:8]}",
        border_style="magenta",
    ))
    if output:
        output.write_text(plan.shot_package_markdown or "")
        console.print(f"\n[dim]Wrote {output}[/dim]")


@launch_app.command("list")
def launch_list(
    status: str = typer.Option(None, help="Filter: draft|drafted|shot_package|failed"),
    limit: int = typer.Option(20, help="How many plans to show."),
) -> None:
    """List recent launch plans."""
    _setup_logging()
    s = load_settings()
    mem = EpisodicMemory(s.db_path)
    plans = mem.recent_launch_plans(s.meta_ad_account_id, status=status, limit=limit)
    if not plans:
        console.print("[yellow]No launch plans yet.[/yellow]")
        return
    table = Table(title=f"Launch plans ({len(plans)})", show_lines=False)
    table.add_column("ID", style="dim")
    table.add_column("Status")
    table.add_column("Summary", overflow="fold", max_width=70)
    table.add_column("Meta ad", style="dim")
    for p in plans:
        if p.status == "shot_package":
            summary = f"UGC shot package · brief {p.ugc_brief_id[:8] if p.ugc_brief_id else '—'}"
        elif p.creative:
            summary = f"{p.creative.name} → {p.target_adset_name or p.target_adset_id}"
        else:
            summary = "—"
        color = {
            "draft": "yellow",
            "drafted": "green",
            "shot_package": "magenta",
            "failed": "red",
        }.get(p.status, "white")
        table.add_row(
            p.id[:8],
            f"[{color}]{p.status}[/{color}]",
            summary,
            (p.meta_ad_id or "—")[:24],
        )
    console.print(table)


@launch_app.command("show")
def launch_show(plan_id: str = typer.Argument(..., help="Plan ID or prefix.")) -> None:
    """Print one launch plan in full."""
    _setup_logging()
    s = load_settings()
    mem = EpisodicMemory(s.db_path)
    full = _resolve_plan_id(mem, s.meta_ad_account_id, plan_id)
    if full is None:
        console.print(f"[red]Plan {plan_id!r} not found.[/red]")
        sys.exit(1)
    plan = mem.get_launch_plan(full)
    if plan is None:
        console.print(f"[red]Plan {full!r} disappeared.[/red]")
        sys.exit(1)
    _render_plan(plan)


@launch_app.command("execute")
def launch_execute(
    plan_id: str = typer.Argument(..., help="Plan ID or prefix."),
    dry_run: bool = typer.Option(True, help="If true, do not call Meta — show payload."),
) -> None:
    """Send a draft LaunchPlan to Meta — creates a PAUSED ad."""
    _setup_logging()
    s = load_settings()
    mem = EpisodicMemory(s.db_path)
    full = _resolve_plan_id(mem, s.meta_ad_account_id, plan_id)
    if full is None:
        console.print(f"[red]Plan {plan_id!r} not found.[/red]")
        sys.exit(1)
    plan = mem.get_launch_plan(full)
    if plan is None or plan.creative is None:
        console.print("[red]Plan has no ad creative (is it a shot_package?).[/red]")
        sys.exit(2)
    if plan.status not in {"draft", "failed"}:
        console.print(f"[yellow]Plan already {plan.status} — skipping.[/yellow]")
        return
    if plan.creative.page_id is None:
        console.print("[red]No page_id on plan. Set META_PAGE_ID in .env and re-plan.[/red]")
        sys.exit(3)
    if plan.target_adset_id is None:
        console.print("[red]Plan has no target_adset_id.[/red]")
        sys.exit(4)

    # Initialize Meta client to bootstrap FacebookAdsApi.
    MetaClient(
        access_token=s.meta_access_token,
        ad_account_id=s.meta_ad_account_id,
        app_id=s.meta_app_id,
        app_secret=s.meta_app_secret,
    )
    writes = MetaWrites()

    plan.status = "executing"
    mem.save_launch_plan(plan)
    try:
        with console.status("[bold cyan]Creating ad creative..."):
            cr_resp = writes.create_link_ad_creative(
                ad_account_id=s.meta_ad_account_id, payload=plan.creative, dry_run=dry_run
            )
        creative_id = cr_resp.get("creative_id")
        if dry_run:
            console.print(Panel(
                json.dumps(cr_resp.get("params"), indent=2),
                title="DRY RUN · creative params",
                border_style="cyan",
            ))
        elif creative_id:
            plan.meta_creative_id = creative_id

        with console.status("[bold cyan]Creating PAUSED ad..."):
            ad_resp = writes.create_paused_ad(
                ad_account_id=s.meta_ad_account_id,
                adset_id=plan.target_adset_id,
                ad_name=plan.ad_name or plan.creative.name,
                creative_id=creative_id or "DRYRUN",
                dry_run=dry_run,
            )
        if dry_run:
            console.print(Panel(
                json.dumps(ad_resp.get("params"), indent=2),
                title="DRY RUN · ad params",
                border_style="cyan",
            ))
            plan.status = "draft"
            mem.save_launch_plan(plan)
            console.print("[dim]Dry run — nothing was written to Meta.[/dim]")
            return

        plan.meta_ad_id = ad_resp.get("ad_id")
        plan.status = "drafted"
        plan.executed_at = datetime.now(UTC)
        mem.save_launch_plan(plan)
        console.print(
            f"[green]✓[/green] PAUSED ad created on Meta: {plan.meta_ad_id} · "
            f"creative {plan.meta_creative_id}"
        )
    except MetaWriteError as e:
        plan.status = "failed"
        plan.error = str(e)
        mem.save_launch_plan(plan)
        console.print(f"[red]Meta write failed:[/red] {e}")
        sys.exit(5)


# ─────────────────────────────────────────────────────────────────────
# launch rendering helpers
# ─────────────────────────────────────────────────────────────────────


def _resolve_plan_id(mem: EpisodicMemory, account_id: str, prefix: str) -> str | None:
    if len(prefix) >= 32:
        return prefix
    rows = mem.recent_launch_plans(account_id, limit=200)
    matches = [p.id for p in rows if p.id.startswith(prefix)]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        return None
    console.print(f"[red]Prefix {prefix!r} ambiguous; matches:[/red]")
    for m in matches[:10]:
        console.print(f"  {m}")
    return None


def _render_plan(plan: LaunchPlan) -> None:
    if plan.status == "shot_package":
        console.print(Panel(
            plan.shot_package_markdown or "(empty)",
            title=f"Shot package · {plan.id[:8]}",
            border_style="magenta",
        ))
        return
    c = plan.creative
    if c is None:
        console.print(Panel("(no creative payload)", title=f"Plan · {plan.id[:8]}"))
        return
    lines = [
        f"[bold]{c.name}[/bold]",
        "",
        f"[dim]target adset:[/dim] {plan.target_adset_name or plan.target_adset_id}",
        f"[dim]link:[/dim] {c.link_url}",
        f"[dim]page_id:[/dim] {c.page_id or '— (set META_PAGE_ID in .env)'}",
        "",
        f"[bold]Primary text:[/bold] {c.primary_text}",
        f"[bold]Headline:[/bold] {c.headline or '—'}",
        f"[bold]Description:[/bold] {c.description or '—'}",
        f"[bold]CTA:[/bold] {c.cta or 'LEARN_MORE'}",
        "",
        f"[dim]angle brief:[/dim] {plan.angle_brief_id[:8] if plan.angle_brief_id else '—'}",
        f"[dim]copy brief:[/dim] {plan.copy_brief_id[:8] if plan.copy_brief_id else '(generated)'}",
        f"[dim]status:[/dim] {plan.status}",
    ]
    if plan.meta_ad_id:
        lines.append(f"[dim]meta_ad_id:[/dim] {plan.meta_ad_id}")
    if plan.error:
        lines.append(f"[red]error:[/red] {plan.error}")
    console.print(Panel("\n".join(lines), title=f"Launch plan · {plan.id[:8]}", border_style="cyan"))


if __name__ == "__main__":
    app()
