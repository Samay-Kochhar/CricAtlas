from __future__ import annotations

import inspect
import logging
import os
import queue
import threading
import time
from concurrent.futures import Future, wait
from pathlib import Path
from typing import Any

import streamlit as st


ROOT = Path(__file__).resolve().parent
LOGGER = logging.getLogger("cricatlas.streamlit")
CHAT_INPUT_KEY = "atlas_chat_input"
VOICE_DRAFT_KEY = "atlas_voice_draft"
VOICE_REVIEW_KEY = "atlas_voice_review"

SECRET_KEYS = (
    "GEMINI_API_KEY",
    "GEMINI_PRO_MODEL",
    "MULTIFORMAT_PLANNER_ENABLED",
    "MULTIFORMAT_INVESTIGATION_ENABLED",
    "GEMINI_DEFAULT_MODEL",
    "GEMINI_COMPLEX_MODEL",
    "MULTIFORMAT_PLANNER_MODEL",
    "MULTIFORMAT_INVESTIGATION_MODEL",
    "MULTIFORMAT_DUCKDB_PATH",
    "CRICATLAS_RECORDS_MANIFEST",
    "CRICATLAS_RECORDS_MANIFEST_JSON",
    "CRICATLAS_RECORDS_GIT_REPOSITORY",
    "CRICATLAS_RECORDS_GIT_KEY",
    "CRICATLAS_LOCAL_VOICE",
    "CRICATLAS_HOSTED_VOICE",
)
SERVICE_BUNDLE_VERSION = 7
PLAYER_EXPLORER_BUNDLE_VERSION = 1


def apply_cloud_secrets() -> None:
    try:
        secrets = st.secrets
        for key in SECRET_KEYS:
            value = secrets.get(key)
            if value is not None and value != "":
                os.environ[key] = str(value)
    except FileNotFoundError:
        pass

    os.environ.setdefault("APP_ENV", "production")
    os.environ.setdefault("USE_SEMANTIC_ANALYTICS_V2", "true")
    os.environ.setdefault("SEMANTIC_V2_DEV_FALLBACK", "false")
    # Ask "which format?" rather than quietly answering a format-less question from ODIs.
    os.environ.setdefault("CRICATLAS_ASK_FOR_FORMAT", "true")


def _database_signature(path: Path) -> tuple[str, int | None, int | None]:
    """Cheap cache identity; never read or hash the database contents on reruns."""
    path = path.resolve()
    try:
        stat = path.stat()
        return str(path), stat.st_mtime_ns, stat.st_size
    except FileNotFoundError:
        return str(path), None, None


def _multiformat_database_path() -> Path:
    from backend.app.config import resolve_records_path

    return resolve_records_path(ROOT)


@st.cache_resource(show_spinner=False)
def _check_cricket_records(signature: tuple[str, int | None, int | None]) -> None:
    from scripts.bootstrap_multiformat import check_multiformat_database

    check_multiformat_database(Path(signature[0]))



def _start_background(work):
    future = Future()

    def run():
        if future.set_running_or_notify_cancel():
            try:
                future.set_result(work())
            except BaseException as exc:
                future.set_exception(exc)

    threading.Thread(target=run, daemon=True).start()
    return future


def _download_cricket_records(path: Path) -> Path:
    from scripts.bootstrap_multiformat import ensure_multiformat_database

    return ensure_multiformat_database(path)


@st.cache_resource(show_spinner=False)
def _records_download(path: str) -> Future:
    return _start_background(lambda: _download_cricket_records(Path(path)))


class CricketRecordsError(RuntimeError):
    pass


def _prepare_cricket_records(path: Path, download: Future | None = None) -> None:
    from backend.app.services.progress import report

    try:
        if download is not None:
            report("Downloading cricket records")
            download.result()
        elif not path.is_file():
            report("Downloading cricket records")
            _download_cricket_records(path)
        report("Checking the cricket records")
        _check_cricket_records(_database_signature(path))
    except Exception as exc:
        raise CricketRecordsError("The website could not prepare the cricket records. Please try again.") from exc

def _service_signature() -> tuple:
    return (
        _database_signature(_multiformat_database_path()),
        tuple(os.getenv(name, "") for name in (
            "GEMINI_PRO_MODEL", "MULTIFORMAT_PLANNER_ENABLED", "MULTIFORMAT_INVESTIGATION_ENABLED",
            "MULTIFORMAT_PLANNER_MODEL", "MULTIFORMAT_PLANNER_OFFLINE",
            "MULTIFORMAT_INVESTIGATION_MODEL", "MULTIFORMAT_INVESTIGATION_OFFLINE",
        )),
    )


def initialize_services(service_bundle_version: int = SERVICE_BUNDLE_VERSION) -> dict[str, Any]:
    return _initialize_services_cached(service_bundle_version, _service_signature())


@st.cache_resource(show_spinner=False)
def _initialize_services_cached(service_bundle_version: int, data_signature: tuple) -> dict[str, Any]:
    del service_bundle_version, data_signature
    from backend.app.bootstrap import get_services
    from backend.app.api.routes.multiformat import get_multiformat_service

    get_multiformat_service.cache_clear()
    get_services.cache_clear()
    return get_services()


def initialize_player_explorer_services(
    service_bundle_version: int = PLAYER_EXPLORER_BUNDLE_VERSION,
) -> dict[str, Any]:
    return _initialize_player_services_cached(
        service_bundle_version, _database_signature(_multiformat_database_path())
    )


@st.cache_resource(show_spinner=False)
def _initialize_player_services_cached(
    service_bundle_version: int, data_signature: tuple
) -> dict[str, Any]:
    del service_bundle_version
    db_path = Path(data_signature[0])

    from backend.app.db.repository import AnalyticsRepository

    repository = AnalyticsRepository(db_path)
    return {
        "repository": repository,
        "player_names": tuple(repository.list_player_names()),
    }


# Preserve the cache reset hooks used by tests and local maintenance.
initialize_services.clear = _initialize_services_cached.clear
initialize_player_explorer_services.clear = _initialize_player_services_cached.clear


def initialize_matchup_explorer_services() -> dict[str, Any]:
    services = dict(initialize_player_explorer_services(PLAYER_EXPLORER_BUNDLE_VERSION))

    def matchup_handler(**filters):
        # Opening or filtering the page needs only player/venue choices. Defer
        # the full analytical engine until the user submits a matchup.
        return initialize_services(SERVICE_BUNDLE_VERSION)["matchup_handler"](**filters)

    services["matchup_handler"] = matchup_handler
    return services


def render_chart(chart: Any) -> None:
    import plotly.graph_objects as go

    points = [point for point in chart.series if isinstance(point, dict)]
    labels = [str(point.get("label", "")) for point in points]
    values = [float(point.get("value", 0) or 0) for point in points]
    if not points:
        return

    figure = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color="#F28F3B",
            hovertemplate="%{y}: %{x}<extra></extra>",
        )
    )
    figure.update_layout(
        title=chart.title,
        height=max(280, 46 * len(points)),
        margin=dict(l=16, r=16, t=52, b=16),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#F3EDE4",
        yaxis=dict(autorange="reversed"),
    )
    st.plotly_chart(figure, use_container_width=True, config={"displayModeBar": False})


HIDDEN_COLUMNS = {"delivery_rows"}
COLUMN_LABELS = {"dot_ball_pct": "Dot ball %", "strike_rate": "Strike rate", "first_match": "First match", "last_match": "Last match"}


def column_label(column: str) -> str:
    """Show 'dot_ball_pct' as 'Dot ball %'; leave labels that are already readable alone."""
    if column in COLUMN_LABELS:
        return COLUMN_LABELS[column]
    if column != column.lower():
        return column
    return column.replace("_pct", " %").replace("_", " ").capitalize()


def _same_text(text: str) -> str:
    return " ".join(text.split()).lower()


def render_query_response(response: Any, answer_text: str = "") -> None:
    # The headline above already gives the answer; only show summaries that add something.
    shown = _same_text(answer_text)
    for summary in response.summaries:
        if _same_text(summary.body) in shown:
            continue
        with st.container(border=True):
            if summary.title not in {"Answer", "Results"}:
                st.markdown(f"#### {summary.title}")
            st.markdown(summary.body)

    for insufficiency in response.insufficiencies:
        st.warning(f"**{insufficiency.title}**\n\n{insufficiency.detail}")
        if insufficiency.suggestions:
            st.markdown("\n".join(f"- {item}" for item in insufficiency.suggestions))

    for table in response.tables:
        st.markdown(f"#### {table.title}")
        rows = [
            {column_label(column): value for column, value in zip(table.columns, row, strict=False) if column not in HIDDEN_COLUMNS}
            for row in table.rows
        ]
        st.dataframe(rows, use_container_width=True, hide_index=True)

    for chart in response.charts:
        render_chart(chart)

    if response.metric_references or response.evidence_notes or response.citations:
        with st.expander("Evidence, definitions and limitations"):
            for metric in response.metric_references:
                unit = f" ({metric.unit})" if metric.unit else ""
                st.markdown(f"**{metric.label}{unit}:** `{metric.formula}`")
            for note in response.evidence_notes:
                if "trace" in note.title.lower():
                    continue  # internal step-by-step record, not useful to a reader
                title = note.title.removeprefix("Semantic V2 ").capitalize() if note.title.startswith("Semantic V2 ") else note.title
                st.markdown(f"**{title}:** {note.detail}")
            for citation in response.citations:
                if str(citation.locator).startswith("http"):
                    st.markdown(f"- [{citation.label}]({citation.locator})")
                else:
                    st.markdown(f"- Source: {citation.label}")


def apply_ranking_controls(message_index: int, widget_prefix: str) -> None:
    """Commit a submitted ranking before Streamlit renders either answer."""
    from backend.app.cricket_analytics.ranking_controls import controlled_plan
    from backend.app.cricket_analytics.schemas import CricketQueryPlan

    message = st.session_state.messages[message_index]
    reply_data = message["reply"]
    try:
        plan = CricketQueryPlan.model_validate(reply_data["query_response"]["ranking_plan"])
        next_plan = controlled_plan(
            plan,
            unit=st.session_state[f"{widget_prefix}-unit"],
            minimum=st.session_state[f"{widget_prefix}-minimum"],
            sort_by=st.session_state[f"{widget_prefix}-sort"],
            direction=st.session_state[f"{widget_prefix}-direction"],
        )
        services = initialize_services(SERVICE_BUNDLE_VERSION)
        question = reply_data["query_response"]["interpretation"]["original_question"]
        response = services["semantic_service"].answer_ranking_plan(question, next_plan)
        if response.status.value != "supported":
            message["ranking_error"] = (
                response.insufficiencies[0].detail
                if response.insufficiencies
                else "No ranking matched these controls."
            )
            return
        updated = dict(reply_data)
        updated["query_response"] = response.model_dump(mode="json")
        updated["message"] = response.summaries[0].body
        message["reply"] = updated
        message["content"] = updated["message"]
        message.pop("ranking_error", None)
        message["ranking_controls_revision"] = message.get("ranking_controls_revision", 0) + 1
    except ValueError as exc:
        message["ranking_error"] = str(exc)
    except Exception:
        LOGGER.exception("CricAtlas ranking control failed")
        message["ranking_error"] = "The ranking could not be updated. Try a different sample or sort."


def reset_ranking_controls(message_index: int) -> None:
    message = st.session_state.messages[message_index]
    base = message.get("base_reply")
    if base:
        message["reply"] = base
        message["content"] = base["message"]
        message.pop("ranking_error", None)
        message["ranking_controls_revision"] = message.get("ranking_controls_revision", 0) + 1


def render_ranking_controls(reply_data: dict[str, Any], message_index: int) -> bool:
    from backend.app.cricket_analytics.ranking_controls import ranking_options
    from backend.app.cricket_analytics.metric_registry import get_metric
    from backend.app.cricket_analytics.schemas import CricketQueryPlan

    raw_plan = reply_data["query_response"].get("ranking_plan")
    if not raw_plan:
        return True
    message = st.session_state.messages[message_index]
    message.setdefault("base_reply", reply_data)
    try:
        plan = CricketQueryPlan.model_validate(raw_plan)
        units, sorts = ranking_options(plan)
    except ValueError as exc:
        st.error(str(exc))
        return False
    sample = plan.minimum_sample
    active_unit = next(
        (unit for unit in units if sample and getattr(sample, unit) is not None),
        next(iter(units)),
    )
    active_minimum = getattr(sample, active_unit) if sample else None
    active_sort = plan.sort.by if plan.sort and plan.sort.by in sorts else plan.metric
    active_direction = (
        plan.sort.direction
        if plan.sort
        else get_metric(plan.metric, entity=plan.entity, filters=plan.filters).default_sort
    )
    threshold_label = (
        "minimum " + " and ".join(
            f"{getattr(sample, unit)} {label.lower()}"
            for unit, label in units.items()
            if getattr(sample, unit) is not None
        )
        if sample and active_minimum is not None
        else "no minimum"
    )
    base_plan = message["base_reply"]["query_response"]["ranking_plan"]
    is_default = not plan.minimum_sample_explicit and raw_plan.get("sort") == base_plan.get("sort")
    st.caption(
        f"Active ranking{' (default)' if is_default else ''}: "
        f"{threshold_label} · "
        f"{sorts[active_sort]} {'ascending' if active_direction == 'asc' else 'descending'}"
    )
    revision = message.get("ranking_controls_revision", 0)
    widget_prefix = f"ranking-controls-{message_index}-{revision}"
    with st.form(key=f"ranking-controls-{message_index}-{revision}", border=False):
        unit_col, minimum_col, sort_col, direction_col, apply, reset = st.columns(
            [1.5, 1.1, 2, 1.4, 0.8, 0.8], gap="small", vertical_alignment="bottom",
        )
        with unit_col:
            st.selectbox(
                "Minimum sample unit", list(units), index=list(units).index(active_unit),
                format_func=units.get, label_visibility="collapsed",
                key=f"{widget_prefix}-unit",
            )
        with minimum_col:
            st.number_input(
                "Minimum sample (0 = no minimum)", min_value=0, max_value=1_000_000,
                value=active_minimum if active_minimum is not None else 0, step=1,
                label_visibility="collapsed",
                key=f"{widget_prefix}-minimum",
            )
        with sort_col:
            st.selectbox(
                "Sort column", list(sorts), index=list(sorts).index(active_sort),
                format_func=sorts.get, label_visibility="collapsed",
                key=f"{widget_prefix}-sort",
            )
        with direction_col:
            st.selectbox(
                "Sort direction", ["desc", "asc"],
                index=["desc", "asc"].index(active_direction),
                format_func=lambda value: "Descending" if value == "desc" else "Ascending",
                label_visibility="collapsed",
                key=f"{widget_prefix}-direction",
            )
        apply.form_submit_button(
            "Apply", use_container_width=True,
            on_click=apply_ranking_controls, args=(message_index, widget_prefix),
        )
        reset.form_submit_button(
            "Reset", use_container_width=True,
            on_click=reset_ranking_controls, args=(message_index,),
        )
    if message.get("ranking_error"):
        st.error(message["ranking_error"])
        return False
    return True


def stream_answer(text: str):
    import re
    import time

    chunks = re.findall(r"\s*\S+\s*", text)
    # Batch words for longer answers so rendering stays responsive.
    batch = max(2, (len(chunks) + 39) // 40)
    for start in range(0, len(chunks), batch):
        if start:
            time.sleep(0.025)
        yield "".join(chunks[start:start + batch])


def render_reply(
    reply_data: dict[str, Any], message_index: int | None = None, *, stream: bool = False
) -> None:
    from backend.app.services.chat_service import ChatReply

    reply = ChatReply.model_validate(reply_data)
    display_message = reply.message.split("\n\n", maxsplit=1)[0] if reply.query_response else reply.message
    understood = None
    if display_message.startswith("Showing: ") and "\n" in display_message:
        # "Showing: players · format" says what was searched; lead with the answer instead.
        understood, display_message = display_message.split("\n", maxsplit=1)
    headline = st.empty()
    stream = stream and reply.mode != "clarification" and bool(display_message.strip())
    if not stream:
        headline.markdown(display_message)
    if understood:
        st.caption(understood.replace("Showing: ", "Searched: ", 1))
    if reply.resolution_note:
        st.caption(reply.resolution_note)
    if reply.query_response:
        if (
            message_index is not None
            and reply.query_response.ranking_plan
            and not render_ranking_controls(reply_data, message_index)
        ):
            headline.empty()
            return
        render_query_response(reply.query_response, reply.message)
    if stream:
        headline.container().write_stream(stream_answer(display_message))
    clarification_options = getattr(reply, "clarification_options", [])
    is_latest = message_index is not None and message_index == len(st.session_state.get("messages", [])) - 1
    if clarification_options and is_latest:
        columns = st.columns(min(len(clarification_options), 4))
        for index, item in enumerate(clarification_options):
            if columns[index % len(columns)].button(item.label, key=f"choice-{message_index}-{index}", use_container_width=True):
                st.session_state.pending_prompt = item.message
                st.rerun()
    elif clarification_options:
        st.caption("Options: " + " · ".join(item.label for item in clarification_options))
    if reply.suggestions:
        st.caption("Continue with: " + " · ".join(reply.suggestions[:3]))
    if is_latest:
        retry_question = st.session_state.messages[message_index].get("retry_question")
        if retry_question:
            st.button(
                "Retry question", key=f"retry-{message_index}",
                on_click=st.session_state.update, kwargs={"pending_prompt": retry_question},
            )


SLOW_ANSWER_SECONDS = 15
ANSWER_TIMEOUT_SECONDS = 90
ANSWER_JOB_KEY = "atlas_answer_job"


class AnswerJob:
    def __init__(self, produce_reply):
        from backend.app.services.progress import reporting

        self.steps: queue.SimpleQueue[str] = queue.SimpleQueue()
        self.current = "Reading your question"
        self.completed_steps: list[str] = []
        self.started = time.monotonic()

        def work():
            with reporting(self.steps.put):
                return produce_reply()

        self.future = _start_background(work)

    def wait(self):
        with st.status(self.current + "…", expanded=True) as status:
            for step in self.completed_steps:
                status.write(f"✓ {step}")
            timer = st.empty()
            try:
                while not self.future.done():
                    while not self.steps.empty():
                        step = self.steps.get_nowait()
                        if step != self.current:
                            self.completed_steps.append(self.current)
                            status.write(f"✓ {self.current}")
                            self.current = step
                    elapsed = time.monotonic() - self.started
                    remaining = ANSWER_TIMEOUT_SECONDS - elapsed
                    if remaining <= 0:
                        raise TimeoutError("The answer reached the page time limit")
                    status.update(label=f"{self.current}… ({int(elapsed)}s)")
                    if elapsed >= SLOW_ANSWER_SECONDS:
                        timer.caption("The answer is still in progress.")
                    wait((self.future,), timeout=min(0.5, remaining))
                reply = self.future.result()
            except Exception:
                status.update(label="The answer could not finish", state="error", expanded=False)
                raise
            status.update(label=f"Answer ready ({int(time.monotonic() - self.started)}s)", state="complete", expanded=False)
            return reply


def _produce_chat_reply(question, history, state, records_path, download):
    from backend.app.services.chat_service import ChatHistoryTurn, ConversationState
    from backend.app.services.progress import report

    _prepare_cricket_records(records_path, download)
    report("Loading the cricket records")
    chat_service = initialize_services(SERVICE_BUNDLE_VERSION)["chat_service"]
    turns = [ChatHistoryTurn.model_validate(turn) for turn in history]
    if "conversation_state" in inspect.signature(chat_service.reply).parameters:
        return chat_service.reply(question, turns, ConversationState.model_validate(state) if state else None)
    return chat_service.reply(question, turns)


def voice_model_size() -> str:
    if os.getenv("CRICATLAS_HOSTED_VOICE") == "1":
        return "base"
    if os.getenv("CRICATLAS_LOCAL_VOICE") == "1":
        return "turbo"
    return "base"


@st.cache_resource(show_spinner=False)
def load_voice_model(model_size: str, device: str):
    from faster_whisper import WhisperModel

    packaged_base = ROOT / "models" / "whisper-base"
    if model_size == "base" and (packaged_base / "model.bin").is_file():
        model_size = str(packaged_base)
    if device == "mps":
        try:
            return WhisperModel(model_size, device=device, compute_type="float16")
        except (ValueError, RuntimeError):
            LOGGER.warning("Could not start Whisper on Apple Metal. Using CPU.", exc_info=True)
    return WhisperModel(model_size, device="cpu", compute_type="int8")


def transcribe_question(audio) -> str:
    model_size = voice_model_size()
    device = (os.getenv("CRICATLAS_VOICE_DEVICE") or "cpu") if model_size == "turbo" else "cpu"
    audio.seek(0)
    segments, _ = load_voice_model(model_size, device).transcribe(
        audio,
        language=os.getenv("CRICATLAS_VOICE_LANGUAGE") or None,
        beam_size=3,
        vad_filter=True,
    )
    return " ".join(segment.text.strip() for segment in segments).strip()


@st.cache_resource(show_spinner=False)
def load_transcript_catalog(signature):
    from backend.app.multiformat.service import MultiFormatService
    from backend.app.multiformat.transcript import TranscriptCatalog

    service = MultiFormatService(Path(signature[0]))
    with service._connect() as conn:
        players = conn.execute("SELECT player_id, name FROM analytics.players").fetchall()
        aliases = conn.execute("SELECT player_id, name FROM analytics.player_names").fetchall()
        coverage = conn.execute("SELECT DISTINCT format, competition FROM analytics.coverage").fetchall()

    def participation(ids, formats, competitions):
        from collections import defaultdict

        player_ids = sorted(ids)
        with service._connect() as conn:
            rows = conn.execute(
                """
                WITH scope AS (
                    SELECT batter_id, bowler_id
                    FROM analytics.deliveries
                    WHERE (NOT ? OR format IN (SELECT unnest(?)))
                      AND (NOT ? OR competition IN (SELECT unnest(?)))
                      AND (batter_id IN (SELECT unnest(?)) OR bowler_id IN (SELECT unnest(?)))
                )
                SELECT DISTINCT batter_id AS player_id, 'batting' AS role
                FROM scope WHERE batter_id IN (SELECT unnest(?))
                UNION ALL
                SELECT DISTINCT bowler_id, 'bowling'
                FROM scope WHERE bowler_id IN (SELECT unnest(?))
                """,
                [bool(formats), sorted(formats), bool(competitions), sorted(competitions),
                 player_ids, player_ids, player_ids, player_ids],
            ).fetchall()
        roles = defaultdict(set)
        for player_id, role in rows:
            roles[player_id].add(role)
        return roles

    return TranscriptCatalog(
        players,
        sorted({competition for _, competition in coverage if competition}),
        aliases=aliases,
        participation=participation,
        formats=sorted({format_name for format_name, _ in coverage if format_name}),
    )


def read_chat_question() -> str | None:
    draft = st.session_state.pop(VOICE_DRAFT_KEY, None)
    if draft:
        st.session_state[CHAT_INPUT_KEY] = draft
    review = st.session_state.get(VOICE_REVIEW_KEY)
    if review:
        for edit in review.changes:
            st.caption(f"Voice draft changed “{edit.original}” to “{edit.options[0]}”. You can edit it below.")
        for edit in review.choices:
            st.caption(f"Check “{edit.original}” in your draft. Possible spelling: {' or '.join(edit.options)}.")
    prompt = st.chat_input(
        "Ask about a player, matchup, venue, phase or metric…",
        key=CHAT_INPUT_KEY,
        accept_audio=True,
        max_upload_size=2,
    )
    pending_prompt = st.session_state.pop("pending_prompt", None)
    if prompt is not None or pending_prompt:
        st.session_state.pop(VOICE_REVIEW_KEY, None)
    if prompt is not None:
        if prompt.audio is not None:
            try:
                with st.spinner("Turning your recording into text…"):
                    transcript = transcribe_question(prompt.audio)
            except Exception:
                LOGGER.exception("Speech transcription failed")
                st.error("Couldn’t transcribe that recording. Try recording again or type your question.")
                return None
            if not transcript:
                st.info("No speech was detected. Try recording again or type your question.")
                return None
            from streamlit_format_explorer import default_db_path

            try:
                catalog = load_transcript_catalog(_database_signature(default_db_path(ROOT)))
                review = catalog.review(transcript)
                st.session_state[VOICE_REVIEW_KEY] = review
                transcript = review.text
            except Exception:
                LOGGER.warning("Could not check voice draft spellings", exc_info=True)
            st.session_state[VOICE_DRAFT_KEY] = transcript
            st.rerun()
        prompt = prompt.text
    return (prompt or pending_prompt or "").strip() or None


def render_page() -> None:
    st.set_page_config(
        page_title="CricAtlas — Evidence-first cricket analysis",
        page_icon="🏏",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <style>
        .stApp {
          background:
            radial-gradient(circle at top left, rgba(242,143,59,.16), transparent 30%),
            radial-gradient(circle at top right, rgba(124,226,180,.12), transparent 25%),
            linear-gradient(180deg, #091015 0%, #11181e 100%);
        }
        [data-testid="stSidebar"] { background: rgba(17,25,32,.96); }
        [data-testid="stChatMessage"] {
          border: 1px solid rgba(255,255,255,.08);
          border-radius: 22px;
          background: rgba(18,25,32,.82);
          padding: .6rem 1rem;
          margin-bottom: .8rem;
        }
        div[data-testid="stVerticalBlockBorderWrapper"] {
          border-color: rgba(255,255,255,.09);
          background: rgba(18,25,32,.72);
          border-radius: 22px;
        }
        .atlas-kicker { color:#FFB268; letter-spacing:.16em; text-transform:uppercase; font-weight:700; font-size:.72rem; }
        .atlas-title { font-size:clamp(2.4rem,4vw,4rem); line-height:.98; letter-spacing:-.05em; margin:.4rem 0 1rem; max-width:14ch; }
        .explorer-title { max-width:18ch; }
        .atlas-copy { color:#A7B2BB; max-width:760px; font-size:1.05rem; line-height:1.7; }
        .status-pill { display:inline-block; color:#7CE2B4; background:rgba(124,226,180,.12); border:1px solid rgba(124,226,180,.28); border-radius:999px; padding:.25rem .7rem; font-size:.72rem; text-transform:uppercase; letter-spacing:.1em; margin:.2rem 0 .8rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    apply_cloud_secrets()

    multiformat_path = _multiformat_database_path()
    download = None
    if not multiformat_path.is_file() and any(
        os.getenv(key) for key in ("CRICATLAS_RECORDS_GIT_REPOSITORY", "CRICATLAS_RECORDS_MANIFEST_JSON")
    ):
        download = _records_download(str(multiformat_path))

    with st.sidebar:
        st.markdown("### CricAtlas")
        st.caption("All formats · evidence-first")
        st.markdown("Database statistics remain the source of truth. Gemini assists with interpretation and explanation.")
        view = st.radio(
            "Navigate",
            ["Ask Atlas", "Player Explorer", "Compare", "Matchups", "Venue Explorer"],
            label_visibility="collapsed",
        )
        if view == "Ask Atlas":
            if st.button("New analysis", width="stretch"):
                st.session_state.messages = []
                st.session_state.history = []
                st.session_state.conversation_state = None
                st.session_state.pop(ANSWER_JOB_KEY, None)
                st.session_state.pop(VOICE_DRAFT_KEY, None)
                st.session_state.pop(VOICE_REVIEW_KEY, None)
                st.rerun()
        st.divider()
        if os.getenv("VERCEL_ENV") != "production":
            st.caption("Private testing deployment")
        st.caption(
            "Chat and the four explorers cover Tests, ODIs, T20Is, the IPL and other leagues, The Hundred "
            "and domestic cricket, men's and women's, using the shared CricAtlas analytics engine."
        )

    if view in {"Player Explorer", "Compare", "Matchups", "Venue Explorer"}:
        try:
            with st.spinner("Preparing the cricket records…"):
                _prepare_cricket_records(multiformat_path, download)
        except CricketRecordsError as exc:
            LOGGER.exception("Could not prepare cricket records for the explorer")
            if download is not None and download.done():
                _records_download.clear(str(multiformat_path))
            st.error(str(exc))
            return
        from streamlit_format_explorer import ExplorerScope, default_db_path, render_other_format_view, render_scope_selector

        multiformat_db = default_db_path(ROOT)
        try:
            scope = render_scope_selector(multiformat_db)
        except Exception:
            LOGGER.exception("CricAtlas Streamlit format selector failed")
            st.error("CricAtlas could not list the other formats, so men's ODIs are shown.")
            scope = ExplorerScope()
        if not scope.original_odi:
            try:
                with st.spinner("Preparing the player database…"):
                    render_other_format_view(view, multiformat_db, scope)
            except Exception:
                LOGGER.exception("CricAtlas Streamlit %s failed for %s", view, scope.key)
                st.error(f"CricAtlas could not prepare {view}. Check the private app logs for details.")
            return
        try:
            with st.spinner("Preparing the player database…"):
                services = (
                    initialize_player_explorer_services(PLAYER_EXPLORER_BUNDLE_VERSION)
                    if view in {"Player Explorer", "Compare", "Venue Explorer"}
                    else initialize_matchup_explorer_services()
                )
            if view == "Player Explorer":
                from streamlit_player_explorer import render_player_explorer

                render_player_explorer(services)
            elif view == "Compare":
                from streamlit_compare_explorer import render_compare_explorer

                render_compare_explorer(services)
            elif view == "Matchups":
                from streamlit_matchup_explorer import render_matchup_explorer

                render_matchup_explorer(services)
            else:
                from streamlit_venue_explorer import render_venue_explorer

                render_venue_explorer(services)
        except Exception:
            LOGGER.exception("CricAtlas Streamlit %s failed to initialize", view)
            st.error(f"CricAtlas could not prepare {view}. Check the private app logs for details.")
        return

    st.markdown("<div class='atlas-kicker'>◆ Cricket intelligence workbench</div>", unsafe_allow_html=True)
    st.markdown("<h1 class='atlas-title'>Ask cricket questions.<br>Inspect the evidence.</h1>", unsafe_allow_html=True)
    st.markdown(
        "<p class='atlas-copy'>Database-backed analysis of Tests, ODIs, T20Is, leagues and domestic cricket, men's and women's, with question-specific tables, Plotly charts, metric definitions and explicit limitations.</p>",
        unsafe_allow_html=True,
    )

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "history" not in st.session_state:
        st.session_state.history = []
    if "conversation_state" not in st.session_state:
        st.session_state.conversation_state = None

    examples_panel = None
    if not st.session_state.messages:
        examples = (
            "How many ODI runs has Virat Kohli scored?",
            "Compare Rohit Sharma and Virat Kohli's ODI batting strike rate.",
            "Show Jasprit Bumrah's ODI bowling economy by phase.",
        )
        examples_panel = st.empty()
        with examples_panel.container():
            columns = st.columns(len(examples))
            for index, example in enumerate(examples):
                columns[index].button(
                    example, key=f"example-{index}", width="stretch",
                    on_click=st.session_state.update, kwargs={"pending_prompt": example},
                )

    for message_index, message in enumerate(st.session_state.messages):
        with st.chat_message(message["role"]):
            if message["role"] == "assistant" and message.get("reply"):
                render_reply(message["reply"], message_index)
            else:
                st.markdown(message["content"])

    job = st.session_state.get(ANSWER_JOB_KEY)
    last_message = st.session_state.messages[-1] if st.session_state.messages else None
    pending_question = last_message["content"] if last_message and last_message["role"] == "user" else None
    if job is not None and not pending_question:
        st.session_state.pop(ANSWER_JOB_KEY, None)
        job = None

    new_question = read_chat_question()
    if pending_question is None:
        if not new_question:
            return
        question = new_question
        if examples_panel is not None:
            examples_panel.empty()
        history = list(st.session_state.history)
        state = st.session_state.conversation_state
        job = AnswerJob(lambda: _produce_chat_reply(question, history, state, multiformat_path, download))
        st.session_state[ANSWER_JOB_KEY] = job
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
    else:
        question = pending_question

    pending_answer = st.empty()
    reply = None
    failure_message = "The previous answer stopped before it finished. Please try again."
    try:
        if job is not None:
            with pending_answer.container(), st.chat_message("assistant"):
                reply = job.wait()
    except CricketRecordsError as exc:
        LOGGER.exception("Could not prepare cricket records for this answer")
        if download is not None and download.done():
            _records_download.clear(str(multiformat_path))
        failure_message = str(exc)
    except TimeoutError:
        LOGGER.warning("CricAtlas chat reached its time limit")
        failure_message = "I ran out of time to answer. Please try again."
    except Exception:
        LOGGER.exception("CricAtlas Streamlit chat failed")
        failure_message = "I couldn't finish this answer. Please try again. Your question has been kept above."

    if reply is not None and not reply.message.strip() and reply.query_response is None:
        LOGGER.error("CricAtlas chat returned an empty reply")
        reply = None
        failure_message = "I couldn't produce an answer to this question. Please try again."
    completed = reply is not None
    if reply is None:
        from backend.app.services.chat_service import ChatReply

        reply = ChatReply(mode="conversation", message=failure_message)
    reply_data = reply.model_dump(mode="json")
    assistant_message = {"role": "assistant", "content": reply.message, "reply": reply_data, "base_reply": reply_data}
    if completed:
        st.session_state.history.extend(
            [
                {"role": "user", "content": question},
                {"role": "assistant", "content": reply.message},
            ]
        )
    else:
        assistant_message["retry_question"] = question
    st.session_state.messages.append(assistant_message)
    st.session_state.pop(ANSWER_JOB_KEY, None)
    if reply.conversation_state is not None:
        st.session_state.conversation_state = reply.conversation_state.model_dump(mode="json")
    elif completed:
        st.session_state.conversation_state = None
    with pending_answer.container(), st.chat_message("assistant"):
        render_reply(reply_data, len(st.session_state.messages) - 1, stream=True)
    if pending_question is not None and new_question:
        st.session_state.pending_prompt = new_question
        st.rerun()


if __name__ == "__main__":
    render_page()
