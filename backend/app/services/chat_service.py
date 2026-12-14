from __future__ import annotations

import inspect
import json
import re
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field

from backend.app.cricket_analytics.canonical_meaning import CanonicalCricketMeaning
from backend.app.cricket_analytics.canonical_patches import VersionedCanonicalMeaning
from backend.app.cricket_analytics.venue_resolution import same_venue_family, venue_alias_matches
from backend.app.domain.evidence_models import CitationSource, EvidenceStatus, QueryInterpretation, QueryResponse
from backend.app.services.follow_up_suggester import suggest_follow_ups
from backend.app.services.gemini_client import GeminiClient
from backend.app.services.progress import report
from backend.app.multiformat.understanding import BARE_T20
from backend.app.services.query_classes import QueryClass

STOPWORDS = {
    "about",
    "against",
    "analyst",
    "analysis",
    "around",
    "batsman",
    "bowler",
    "breakdown",
    "compare",
    "conversation",
    "cricket",
    "explain",
    "from",
    "just",
    "match",
    "middle",
    "overs",
    "over",
    "please",
    "powerplay",
    "query",
    "recent",
    "rate",
    "show",
    "some",
    "stats",
    "strike",
    "tell",
    "their",
    "them",
    "there",
    "these",
    "this",
    "through",
    "venue",
    "what",
    "where",
    "which",
    "with",
}

CHAT_TABLE_VISIBLE_ROWS = 5


class ChatHistoryTurn(BaseModel):
    role: str
    content: str


class ClarificationOption(BaseModel):
    label: str
    message: str


class PendingClarification(BaseModel):
    kind: str
    original_message: str
    options: list[str] = Field(default_factory=list)


class ConversationState(BaseModel):
    version: Literal[1] = 1
    players: list[str] = Field(default_factory=list)
    operation: str | None = None
    metric: str | None = None
    group_by: list[str] = Field(default_factory=list)
    comparison_participants: list[str] = Field(default_factory=list)
    comparison_metrics: list[str] = Field(default_factory=list)
    filters: dict[str, object] = Field(default_factory=dict)
    canonical_meaning: VersionedCanonicalMeaning | None = None
    pending_clarification: PendingClarification | None = None


class ChatReply(BaseModel):
    mode: str
    message: str
    query_response: QueryResponse | None = None
    suggestions: list[str] = Field(default_factory=list)
    clarification_options: list[ClarificationOption] = Field(default_factory=list)
    conversation_state: ConversationState | None = None
    resolved_input: str | None = None
    resolution_note: str | None = None
    activity_trace: list[str] = Field(default_factory=list)


@dataclass(slots=True)
class ChatService:
    repository: object
    query_handler: object
    gemini_client: GeminiClient
    # Answers questions naming a non-ODI format or competition (IPL, Tests, T20Is,
    # ...) from the multi-format database; returns None for everything else.
    multiformat: object | None = None
    # The website turns this on so a question without a format (ODI, Test, IPL...)
    # is asked about instead of quietly answered from ODIs.
    ask_for_format: bool = False
    _venue_names: tuple[str, ...] | None = field(default=None, init=False, repr=False)

    def reply(
        self,
        message: str,
        history: list[ChatHistoryTurn],
        conversation_state: ConversationState | None = None,
    ) -> ChatReply:
        report("Reading your question")
        other = self._ask_to_type_formats(message, conversation_state)
        if other is not None:
            return other
        message, conversation_state = self._apply_format_choice(message, conversation_state)
        format_question = self._ask_for_format(message, history, conversation_state) or self._ask_which_t20(
            message, conversation_state
        )
        if format_question is not None:
            return format_question
        reply = self._reply(message, history, conversation_state)
        reply = self._investigate_odi_refusal(message, reply)
        if reply.query_response is not None:
            from backend.app.domain.evidence_models import EvidenceNote
            from backend.app.multiformat.answers import AFGHAN_NOTE
            notes = reply.query_response.evidence_notes
            notes[:] = [n for n in notes if n.title != "Afghanistan coverage"]
            notes.append(EvidenceNote(title="Afghanistan coverage", detail=AFGHAN_NOTE))
        return reply

    def _apply_format_choice(
        self, message: str, conversation_state: ConversationState | None
    ) -> tuple[str, ConversationState | None]:
        """Turn a typed reply such as "Tests" into the full question it answers."""
        pending = conversation_state.pending_clarification if conversation_state else None
        if pending is None or pending.kind != "format":
            return message, conversation_state
        cleared = conversation_state.model_copy(update={"pending_clarification": None})
        if cleared == ConversationState():
            # Nothing was remembered before the format question: answer it as a fresh
            # question, otherwise the ODI rules would read it as a follow-up.
            cleared = None
        # "T20Is only" (the button label typed out) means "T20Is".
        reply = re.sub(r"\s+", " ", re.sub(r"\b(?:only|just|please)\b", " ", message, flags=re.I)).strip().rstrip(" ?.!")
        # Several formats are fine: "T20Is and IPL", "IPL, The Hundred and BBL".
        if only_formats(reply):
            original = pending.original_message
            if BARE_T20.search(original):
                # Answering "which T20?": the choice replaces the word "T20".
                return BARE_T20.sub(reply, original, count=1), cleared
            return _with_format(original, reply), cleared
        return message, cleared

    def _ask_to_type_formats(
        self, message: str, conversation_state: ConversationState | None
    ) -> ChatReply | None:
        """The "Other / several" button: keep the format question open and ask for typing."""
        pending = conversation_state.pending_clarification if conversation_state else None
        if pending is None or pending.kind != "format" or message.strip() != OTHER_FORMATS:
            return None
        return ChatReply(
            mode="clarification",
            message=(
                "Type the formats or competitions you want, for example \u201cT20Is and IPL\u201d "
                "or \u201cIPL, The Hundred and BBL\u201d. Each one gets its own row, plus a combined total."
            ),
            conversation_state=conversation_state,
        )

    def _ask_which_t20(
        self, message: str, conversation_state: ConversationState | None
    ) -> ChatReply | None:
        """"T20" alone could mean T20Is or all T20 cricket (internationals, leagues, domestic)."""
        if (
            not self.ask_for_format
            or getattr(self.multiformat, "service", None) is None
            or (conversation_state is not None and conversation_state.pending_clarification is not None)
            or not _STATS_QUESTION.search(message)
        ):
            return None
        mask = getattr(getattr(self.multiformat, "planner", None), "without_competition_names", None)
        bare = BARE_T20.search(mask(message) if mask else message)
        if bare is None or bare.group(0).lower().startswith("all"):
            return None
        choices = (("T20Is only", "T20Is"), ("All T20 cricket", "all T20 cricket"))
        state = (conversation_state or ConversationState()).model_copy(
            update={
                "pending_clarification": PendingClarification(
                    kind="format",
                    original_message=message.strip(),
                    options=[label for label, _ in choices],
                )
            }
        )
        return ChatReply(
            mode="clarification",
            message=(
                "Which T20 do you mean? T20Is are official internationals only; all T20 cricket also "
                "counts the IPL and other leagues and domestic T20s. You can also type it (for example "
                "\u201cT20Is and IPL\u201d)."
            ),
            clarification_options=[
                ClarificationOption(label=label, message=(message[:bare.start()] + phrase + message[bare.end():]).strip())
                for label, phrase in choices
            ],
            conversation_state=state,
        )

    def _names_scope(self, message: str) -> bool:
        names_competition = getattr(getattr(self.multiformat, "planner", None), "names_competition", None)
        return names_format(message) or bool(names_competition and names_competition(message))

    def _ask_for_format(
        self,
        message: str,
        history: list[ChatHistoryTurn],
        conversation_state: ConversationState | None,
    ) -> ChatReply | None:
        if (
            not self.ask_for_format
            or getattr(self.multiformat, "service", None) is None  # only ODI records are available
            or (conversation_state is not None and conversation_state.pending_clarification is not None)
            or self._names_scope(message)
            or (
                not _WOMENS_SCOPE_CUE.search(message)
                and any(turn.role == "user" and self._names_scope(turn.content) for turn in history)
            )
            or not _STATS_QUESTION.search(message)
            or self._looks_like_coaching_prompt(message)
        ):
            return None
        state = (conversation_state or ConversationState()).model_copy(
            update={
                "pending_clarification": PendingClarification(
                    kind="format",
                    original_message=message.strip(),
                    options=[label for label, _ in FORMAT_CHOICES],
                )
            }
        )
        return ChatReply(
            mode="clarification",
            message="Which format do you mean? Choose one below, or add it to your question (for example, \u201cin Tests\u201d).",
            clarification_options=[
                *(
                    ClarificationOption(label=label, message=_with_format(message, phrase))
                    for label, phrase in FORMAT_CHOICES
                ),
                ClarificationOption(label="Other / several…", message=OTHER_FORMATS),
            ],
            conversation_state=state,
        )

    def _investigate_odi_refusal(self, message: str, reply: ChatReply) -> ChatReply:
        """When the ODI rules refuse a question, give it to the AI investigation if one is configured."""
        investigator = getattr(self.multiformat, "investigator", None)
        response = reply.query_response
        if (
            investigator is None
            or response is None
            or response.status.value != "unsupported"
            or reply.clarification_options
            or "Multi-format database" in reply.activity_trace
        ):
            return reply
        report("This needs a closer look, so Gemini is searching the cricket records")
        answer = self.multiformat.investigate(
            message.strip(), "the ODI database rules could not answer this question"
        )
        return ChatReply(
            mode="clarification" if answer.clarification else "analysis",
            message=answer.message,
            query_response=answer.query_response,
            clarification_options=[
                ClarificationOption(label=option.rsplit("(", 1)[-1].rstrip(")"), message=option)
                for option in answer.clarification or []
            ],
            conversation_state=reply.conversation_state,
            activity_trace=[*reply.activity_trace, "AI investigation"],
        )

    def _reply(
        self,
        message: str,
        history: list[ChatHistoryTurn],
        conversation_state: ConversationState | None = None,
    ) -> ChatReply:
        normalized_message = message.strip()
        if self.multiformat is not None and (
            conversation_state is None or conversation_state.pending_clarification is None
        ):
            answer = self.multiformat.answer(normalized_message)
            if answer is not None:
                return ChatReply(
                    mode=("clarification" if answer.clarification else
                          "analysis" if answer.query_response is not None and answer.query_response.status.value == "unsupported"
                          else "conversation"),
                    message=answer.message,
                    query_response=answer.query_response,
                    suggestions=answer.suggestions,
                    clarification_options=[
                        ClarificationOption(label=option.rsplit("(", 1)[-1].rstrip(")"), message=option)
                        for option in answer.clarification or []
                    ],
                    conversation_state=conversation_state,
                    activity_trace=["Multi-format database"],
                )
        venue_lookup_message = normalized_message
        if conversation_state is not None and conversation_state.pending_clarification is not None:
            pending = conversation_state.pending_clarification
            if pending.kind in {"metric", "semantic"}:
                resolved_message = self._resolve_pending_choice(normalized_message, pending)
                if resolved_message is not None:
                    normalized_message = self._contextualize_from_state(
                        resolved_message,
                        conversation_state.model_copy(update={"canonical_meaning": None}),
                    )
                elif not self._looks_like_new_question(normalized_message):
                    return ChatReply(
                        mode="clarification",
                        message="Please choose one of the options for your previous question.",
                        conversation_state=conversation_state,
                        clarification_options=self._pending_options(pending),
                    )
                conversation_state = conversation_state.model_copy(
                    update={"pending_clarification": None}
                )
        resolved_pending_venues: list[str] | None = None
        if (
            conversation_state is not None
            and conversation_state.pending_clarification is not None
            and conversation_state.pending_clarification.kind == "venue"
        ):
            pending = conversation_state.pending_clarification
            resolved_pending_venues = self._resolve_pending_venue_selection(
                normalized_message,
                pending.options,
            )
            if not resolved_pending_venues:
                return ChatReply(
                    mode="clarification",
                    message="Please choose one or more of these ODI venues.",
                    conversation_state=conversation_state,
                    clarification_options=[
                        ClarificationOption(label=venue, message=f"What about at {venue}?")
                        for venue in pending.options
                    ],
                )
            normalized_message = "What about at " + " and ".join(resolved_pending_venues) + "?"
            conversation_state = conversation_state.model_copy(
                update={"pending_clarification": None}
            )
        metric_clarification = standalone_metric_clarification(normalized_message)
        if metric_clarification is not None:
            clarification_message, clarification_options = metric_clarification
            pending_state = (conversation_state or ConversationState()).model_copy(
                update={
                    "pending_clarification": PendingClarification(
                        kind="metric",
                        original_message=normalized_message,
                        options=[option.label for option in clarification_options],
                    )
                }
            )
            return ChatReply(
                mode="clarification",
                message=clarification_message,
                conversation_state=pending_state,
                clarification_options=clarification_options,
            )
        venue_matches = (
            resolved_pending_venues
            or self._venue_follow_up_matches(venue_lookup_message)
            if conversation_state is not None
            else []
        )
        if (
            conversation_state is not None
            and len(venue_matches) > 1
            and not same_venue_family(venue_matches)
            and resolved_pending_venues is None
        ):
            pending_state = conversation_state.model_copy(
                update={
                    "pending_clarification": PendingClarification(
                        kind="venue",
                        original_message=normalized_message,
                        options=venue_matches,
                    )
                }
            )
            return ChatReply(
                mode="clarification",
                message="Which ODI venue do you mean?",
                conversation_state=pending_state,
                clarification_options=[
                    ClarificationOption(
                        label=venue,
                        message=f"What about at {venue}?",
                    )
                    for venue in venue_matches
                ],
            )
        contextual_message = self._contextualize_follow_up(
            normalized_message,
            history,
            conversation_state,
            venue_matches=venue_matches,
        )
        resolution_note = None
        if self._looks_like_coaching_prompt(normalized_message):
            coaching_response = QueryResponse(
                status=EvidenceStatus.unsupported,
                interpretation=QueryInterpretation(
                    original_question=normalized_message,
                    query_class=QueryClass.strengths_weaknesses.value,
                    entities=[],
                    filters={"intent": "coaching_explanation"},
                ),
            )
            conversational = (
                self._general_conversation_reply(
                    message=normalized_message,
                    history=history,
                    resolution_note=resolution_note,
                    query_response=coaching_response,
                )
                if self.gemini_client.is_configured()
                else self._offline_coaching_reply(normalized_message)
            )
            used_gemini = self.gemini_client.is_configured()
            if conversational.startswith("I could not get the conversational model response"):
                conversational = self._offline_coaching_reply(normalized_message)
                used_gemini = False
            return ChatReply(
                mode="conversation",
                message=conversational,
                suggestions=[
                    "Check a named batter's strike rate and false-shot percentage against spin.",
                    "Compare the batter's spin numbers with their pace baseline.",
                    "Inspect dismissal rate, dot percentage, and control percentage by bowling style.",
                ],
                conversation_state=conversation_state,
                activity_trace=["Gemini reasoning"] if used_gemini else [],
            )
        report("Calculating the answer from the ODI records")
        query_response = self._query(contextual_message, conversation_state)
        if query_response.clarification_question:
            pending_state = conversation_state
            if query_response.clarification_options:
                pending_state = (conversation_state or ConversationState()).model_copy(
                    update={
                        "pending_clarification": PendingClarification(
                            kind="semantic",
                            original_message=contextual_message,
                            options=list(query_response.clarification_options),
                        )
                    }
                )
            return ChatReply(
                mode="clarification",
                message=query_response.clarification_question,
                query_response=query_response,
                clarification_options=[
                    ClarificationOption(label=option, message=f"{contextual_message} Use {option}.")
                    for option in query_response.clarification_options
                ],
                conversation_state=pending_state,
            )
        entities = query_response.interpretation.entities
        query_class = QueryClass(query_response.interpretation.query_class)
        resolved_input = contextual_message if contextual_message != normalized_message else None
        is_semantic_v2 = (
            "semantic_operation" in query_response.interpretation.filters
            or any(note.title == "Semantic V2 trace" for note in query_response.evidence_notes)
        )

        if query_response.status.value == "supported" and (entities or query_response.tables or is_semantic_v2):
            reply_text, used_gemini = self._analysis_reply(
                message=contextual_message,
                query_response=query_response,
                resolution_note=resolution_note,
            )
            return ChatReply(
                mode="analysis",
                message=reply_text,
                query_response=query_response,
                suggestions=self._suggest_follow_ups(query_class, query_response),
                resolved_input=resolved_input,
                resolution_note=resolution_note,
                activity_trace=self._build_activity_trace(query_response, used_gemini=used_gemini),
                conversation_state=self._conversation_state_from(query_response),
            )

        if query_response.status.value != "supported" and (query_response.tables or query_response.evidence_queries or is_semantic_v2):
            reply_text, used_gemini = self._analysis_reply(
                message=contextual_message,
                query_response=query_response,
                resolution_note=resolution_note,
            )
            return ChatReply(
                mode="analysis",
                message=reply_text,
                query_response=query_response,
                suggestions=self._suggest_follow_ups(query_class, query_response),
                resolved_input=resolved_input,
                resolution_note=resolution_note,
                activity_trace=self._build_activity_trace(query_response, used_gemini=used_gemini),
                conversation_state=conversation_state,
            )

        if self._looks_like_general_chat(message) or not entities:
            conversational = self._general_conversation_reply(
                message=normalized_message,
                history=history,
                resolution_note=resolution_note,
                query_response=query_response,
            )
            return ChatReply(
                mode="conversation",
                message=conversational,
                query_response=query_response if entities else None,
                suggestions=self._suggest_follow_ups(query_class, query_response) if entities else [],
                resolved_input=None,
                resolution_note=resolution_note,
                activity_trace=self._build_activity_trace(query_response, used_gemini=self.gemini_client.is_configured()),
                conversation_state=conversation_state,
            )

        fallback, used_gemini = self._analysis_reply(
            message=contextual_message,
            query_response=query_response,
            resolution_note=resolution_note,
        )
        return ChatReply(
            mode="analysis",
            message=fallback,
            query_response=query_response,
            suggestions=self._suggest_follow_ups(query_class, query_response),
            resolved_input=resolved_input,
            resolution_note=resolution_note,
            activity_trace=self._build_activity_trace(query_response, used_gemini=used_gemini),
            conversation_state=conversation_state,
        )

    @staticmethod
    def _has_ambiguous_strike_rate(message: str) -> bool:
        lowered = message.lower()
        batting_context = re.search(
            r"\b(?:batter|batters|batsman|batting|score|scorer|kohli|rohit|babar|"
            r"klaasen|buttler|warner|miller)\b",
            lowered,
        )
        bowling_context = re.search(r"\b(?:bowler|bowlers|bowling)\b", lowered)
        return (
            "strike rate" in lowered
            and "strike rates" not in lowered
            and "batting strike rate" not in lowered
            and "bowling strike rate" not in lowered
            and batting_context is None
            and bowling_context is None
        )

    @staticmethod
    def _looks_like_new_question(message: str) -> bool:
        return bool(
            re.match(
                r"\s*(?:who|which|what|how|where|when|compare|show|list|rank|give|tell|find)\b",
                message,
                re.IGNORECASE,
            )
        )

    @staticmethod
    def _pending_options(pending: PendingClarification) -> list[ClarificationOption]:
        if pending.kind == "metric":
            clarification = standalone_metric_clarification(pending.original_message)
            return clarification[1] if clarification is not None else []
        return [
            ClarificationOption(
                label=option,
                message=f"{pending.original_message} Use {option}.",
            )
            for option in pending.options
        ]

    @classmethod
    def _resolve_pending_choice(
        cls, message: str, pending: PendingClarification
    ) -> str | None:
        options = cls._pending_options(pending)
        normalized = re.sub(r"[^a-z0-9]+", " ", message.lower()).strip()
        for index, option in enumerate(options):
            label = re.sub(r"[^a-z0-9]+", " ", option.label.lower()).strip()
            answers = {label, option.message.lower().strip()}
            if pending.kind == "metric" and len(options) == 2:
                answers.add(label.split()[0])
            if index < 3:
                answers.update(({"first", "1"}, {"second", "2"}, {"third", "3"})[index])
            if normalized in answers or message.lower().strip() == option.message.lower().strip():
                return option.message
        return None

    def _query(
        self,
        message: str,
        conversation_state: ConversationState | None,
    ) -> QueryResponse:
        try:
            parameters = inspect.signature(self.query_handler).parameters
        except (TypeError, ValueError):
            parameters = {}
        if "conversation_state" in parameters:
            return self.query_handler(
                message,
                conversation_state=conversation_state,
            )
        return self.query_handler(message)

    @staticmethod
    def _has_ambiguous_ranking_metric(message: str) -> bool:
        return bool(
            re.search(
                r"\bbest\s+(?:statistics|stats|numbers)\b",
                message,
                flags=re.IGNORECASE,
            )
        )

    @staticmethod
    def _conversation_state_from(query_response: QueryResponse) -> ConversationState:
        interpretation = query_response.interpretation
        raw_filters = interpretation.filters
        participants = raw_filters.get("compare_players")
        comparison_metrics = raw_filters.get("comparison_metrics")
        semantic_group_by = raw_filters.get("semantic_group_by")
        internal_keys = {
            "compare_players",
            "comparison_metrics",
            "semantic_operation",
            "semantic_metric",
            "semantic_group_by",
        }
        canonical_meaning = None
        trace_note = next(
            (note for note in query_response.evidence_notes if note.title == "Semantic V2 trace"),
            None,
        )
        if trace_note:
            try:
                raw_meaning = json.loads(trace_note.detail).get("canonical_meaning")
                if raw_meaning:
                    canonical_meaning = VersionedCanonicalMeaning(
                        meaning=CanonicalCricketMeaning.model_validate(raw_meaning)
                    )
            except (json.JSONDecodeError, TypeError, ValueError):
                canonical_meaning = None
        return ConversationState(
            players=list(dict.fromkeys(interpretation.entities)),
            operation=(
                str(raw_filters["semantic_operation"])
                if isinstance(raw_filters.get("semantic_operation"), str)
                else None
            ),
            metric=(
                str(raw_filters["semantic_metric"])
                if isinstance(raw_filters.get("semantic_metric"), str)
                else None
            ),
            group_by=(
                [str(dimension) for dimension in semantic_group_by if isinstance(dimension, str)]
                if isinstance(semantic_group_by, list)
                else []
            ),
            comparison_participants=(
                [str(player) for player in participants if isinstance(player, str)]
                if isinstance(participants, list)
                else []
            ),
            comparison_metrics=(
                [str(metric) for metric in comparison_metrics if isinstance(metric, str)]
                if isinstance(comparison_metrics, list)
                else []
            ),
            filters={key: value for key, value in raw_filters.items() if key not in internal_keys},
            canonical_meaning=canonical_meaning,
        )

    def _contextualize_follow_up(
        self,
        message: str,
        history: list[ChatHistoryTurn],
        conversation_state: ConversationState | None = None,
        venue_matches: list[str] | None = None,
    ) -> str:
        structured = self._contextualize_from_state(
            message,
            conversation_state,
            venue_matches=venue_matches,
        )
        if conversation_state is not None:
            return structured
        if not history:
            return message

        lowered = message.lower()
        referential_markers = (
            "the player",
            "this player",
            "same player",
            "this trend",
        )
        has_explicit_cross_turn_reference = any(
            marker in lowered for marker in referential_markers
        )
        has_referential_context = (
            has_explicit_cross_turn_reference
            or bool(re.search(r"\b(?:his|him)\b", lowered))
        )
        if self._message_mentions_player(message) and not has_explicit_cross_turn_reference:
            return message

        context_markers = (
            *referential_markers,
            "year by year",
            "role changes",
            "over time",
        )
        if (
            not any(marker in lowered for marker in context_markers)
            and not re.search(r"\b(?:his|him)\b", lowered)
        ):
            return message

        player = self._last_player_from_history(history)
        if not player:
            return message

        contextual = re.sub(r"\b(?:the|this|same) player\b", player, message, flags=re.IGNORECASE)
        contextual = re.sub(r"\bthis trend\b", f"{player} trend", contextual, flags=re.IGNORECASE)
        contextual = re.sub(r"\bhis\b", f"{player}'s", contextual, flags=re.IGNORECASE)
        contextual = re.sub(r"\bhim\b", player, contextual, flags=re.IGNORECASE)
        if contextual == message:
            contextual = self._append_context(contextual, f"for {player}")

        history_text = " ".join(turn.content for turn in history[-6:]).lower()
        contextual_lower = contextual.lower()
        if not any(token in contextual_lower for token in ("batting", "batter", "bowling", "bowler", "economy", "wicket")):
            if any(token in history_text for token in ("bowling", "bowler", "economy", "wicket", "bowl AS player", "where bowl")):
                contextual = self._append_context(contextual, "as a bowler")
            elif any(token in history_text for token in ("batting", "batter", "strike rate", "runs scored")):
                contextual = self._append_context(contextual, "as a batter")

        contextual_lower = contextual.lower()
        if not any(token in contextual_lower for token in ("death", "powerplay", "middle overs")):
            if "death overs" in history_text or "death-over" in history_text:
                contextual = self._append_context(contextual, "in death overs")
            elif "powerplay" in history_text:
                contextual = self._append_context(contextual, "in powerplay")
            elif "middle overs" in history_text:
                contextual = self._append_context(contextual, "in middle overs")

        return contextual

    def _contextualize_from_state(
        self,
        message: str,
        state: ConversationState | None,
        venue_matches: list[str] | None = None,
    ) -> str:
        if state is None:
            return message
        if state.canonical_meaning is not None:
            return message
        lowered = message.lower()
        if venue_matches is None:
            venue_matches = self._venue_follow_up_matches(message)
        explicit_metric = self._explicit_follow_up_metric(lowered)
        has_explicit_dimension = bool(
            explicit_metric
            or re.search(r"\b20\d{2}\b", lowered)
            or any(
                token in lowered
                for token in (
                    "powerplay",
                    "power play",
                    "middle overs",
                    "death overs",
                    "death-over",
                    "at the death",
                    "leg spin",
                    "leg-spin",
                    "off spin",
                    "off-spin",
                    "wrist spin",
                    "wrist-spin",
                    "finger spin",
                    "finger-spin",
                    "left-arm spin",
                    "left arm spin",
                    "left-arm pace",
                    "left arm pace",
                    "against spin",
                    "against pace",
                )
            )
            or bool(venue_matches)
        )
        is_short_follow_up = any(
            marker in lowered
            for marker in (
                "what about",
                "how about",
                "and in ",
                "now show",
                "now in ",
                "same ",
                "break it down",
                "year by year",
                "over time",
            )
        ) or has_explicit_dimension
        if not is_short_follow_up:
            return message

        filters = dict(state.filters)
        metric = explicit_metric or state.metric
        year_matches = [int(match) for match in re.findall(r"\b(20\d{2})\b", lowered)]
        if year_matches:
            filters["years"] = year_matches
            if "after " in lowered or "since " in lowered:
                filters["year_mode"] = "after"
            elif "before " in lowered:
                filters["year_mode"] = "before"
            else:
                filters.pop("year_mode", None)
        all_phases = all(
            token in lowered
            for token in ("powerplay", "middle", "death")
        )
        for phase, aliases in {
            "powerplay": ("powerplay", "power play"),
            "middle": ("middle overs",),
            "death": ("death overs", "death-over", "at the death"),
        }.items():
            if any(alias in lowered for alias in aliases):
                filters["phase"] = phase
                break
        for style, aliases in {
            "leg_spin": ("leg spin", "leg-spin"),
            "off_spin": ("off spin", "off-spin", "off spinner"),
            "wrist_spin": ("wrist spin", "wrist-spin"),
            "finger_spin": ("finger spin", "finger-spin"),
            "left_arm_spin": ("left-arm spin", "left arm spin"),
            "left_arm_pace": ("left-arm pace", "left arm pace"),
            "spin": ("against spin",),
            "pace": ("against pace",),
        }.items():
            if any(alias in lowered for alias in aliases):
                filters["bowling_style"] = style
                break
        if len(venue_matches) == 1:
            filters["venue"] = venue_matches[0]
            filters.pop("venues", None)
        elif len(venue_matches) > 1:
            filters["venues"] = venue_matches
            filters.pop("venue", None)

        filter_phrases: list[str] = []
        phase = filters.get("phase")
        if phase == "powerplay" and not all_phases:
            filter_phrases.append("in powerplay")
        elif phase == "middle" and not all_phases:
            filter_phrases.append("in middle overs")
        elif phase == "death" and not all_phases:
            filter_phrases.append("in death overs")
        bowling_style = filters.get("bowling_style")
        if isinstance(bowling_style, str):
            filter_phrases.append(f"against {bowling_style.replace('_', ' ')}")
        venue = filters.get("venue")
        if isinstance(venue, str):
            filter_phrases.append(f"at {venue}")
        venues = filters.get("venues")
        if isinstance(venues, list) and venues:
            venue_names = [str(item) for item in venues if isinstance(item, str)]
            if venue_names:
                filter_phrases.append(f"at {' and '.join(venue_names)}")
        years = filters.get("years")
        if isinstance(years, list) and years and all(isinstance(year, int) for year in years):
            year_text = " and ".join(str(year) for year in years)
            year_mode = filters.get("year_mode")
            if year_mode == "after":
                filter_phrases.append(f"after {year_text}")
            elif year_mode == "before":
                filter_phrases.append(f"before {year_text}")
            else:
                filter_phrases.append(f"in {year_text}")

        metrics = state.comparison_metrics or ([metric] if metric else [])
        metric_text = " and ".join(self._follow_up_metric_phrase(metric) for metric in metrics)
        if state.operation == "matchup" and len(state.players) >= 2 and metric:
            batter, bowler = state.players[:2]
            suffix = f" {' '.join(filter_phrases)}" if filter_phrases else ""
            return (
                f"What is {batter}'s {metric.replace('_', ' ')} "
                f"against {bowler}{suffix}?"
            )
        if len(state.comparison_participants) >= 2:
            players = " and ".join(state.comparison_participants)
            metric_phrase = f" by {metric_text}" if metric_text else ""
            suffix = (
                " "
                + " ".join(
                    [
                        *filter_phrases,
                        "across powerplay, middle overs, and death overs",
                    ]
                )
                if all_phases
                else f" {' '.join(filter_phrases)}" if filter_phrases else ""
            )
            return f"Compare {players}{metric_phrase}{suffix}".strip()

        player = state.players[-1] if state.players else None
        if player and metric:
            suffix = f" {' '.join(filter_phrases)}" if filter_phrases else ""
            if state.group_by == ["year"]:
                return f"Show {player}'s {metric.replace('_', ' ')} trend year by year{suffix}"
            return f"What is {player}'s {metric.replace('_', ' ')}{suffix}?"
        return message

    @staticmethod
    def _explicit_follow_up_metric(lowered: str) -> str | None:
        metric_aliases = (
            ("bowling_strike_rate", ("bowling strike rate",)),
            ("batting_strike_rate", ("batting strike rate",)),
            ("economy_rate", ("economy", "economical")),
            ("wickets_taken", ("wickets taken", "wicket count", "wickets")),
            ("runs_scored", ("runs scored", "run count", "runs")),
            ("batting_average", ("batting average",)),
            ("bowling_average", ("bowling average",)),
            ("boundary_percentage", ("boundary percentage", "boundary rate")),
            (
                "batter_dot_ball_percentage",
                ("batter dot-ball percentage", "batter dot ball percentage"),
            ),
            (
                "bowler_dot_ball_percentage",
                ("bowler dot-ball percentage", "bowler dot ball percentage"),
            ),
        )
        for metric, aliases in metric_aliases:
            if any(alias in lowered for alias in aliases):
                return metric
        return None

    @staticmethod
    def _follow_up_metric_phrase(metric: str) -> str:
        if metric == "runs_scored":
            return "run count"
        return metric.replace("_", " ")

    def _venue_follow_up_matches(self, message: str) -> list[str]:
        lowered = message.lower()
        venues = self._known_venues()
        if venues:
            explicit = [venue for venue in venues if venue.lower() in lowered]
            if explicit:
                return explicit
            aliases = venue_alias_matches(message, venues)
            if aliases:
                return aliases
            stopwords = {
                "about", "and", "at", "club", "compare", "cricket", "death",
                "ground", "in", "international", "middle", "now", "of", "overs",
                "players", "powerplay", "same", "sports", "stadium", "the", "what",
            }
            query_tokens = {token for token in re.findall(r"[a-z0-9]+", lowered) if len(token) > 1} - stopwords
            if not query_tokens:
                return []
            matches = [
                venue
                for venue in venues
                if query_tokens & set(re.findall(r"[a-z0-9]+", venue.lower()))
            ]
            if matches:
                return matches
            return []
        search_venues = getattr(self.repository, "search_venues", None)
        return [
            venue
            for venue in (search_venues(message, limit=5) if callable(search_venues) else [])
            if isinstance(venue, str)
        ]

    def _known_venues(self) -> tuple[str, ...]:
        if self._venue_names is not None:
            return self._venue_names
        list_venues = getattr(self.repository, "list_venues", None)
        self._venue_names = tuple(
            venue
            for venue in (list_venues() if callable(list_venues) else [])
            if isinstance(venue, str)
        )
        return self._venue_names

    def _resolve_pending_venue_selection(self, message: str, options: list[str]) -> list[str]:
        lowered = message.lower().strip(" .?!,;:")
        if lowered in {
            "all",
            "all of them",
            "all venues",
            "both",
            "both of them",
            "both venues",
        }:
            return list(options)

        ordinal_patterns = (
            (0, r"^(?:1|1st|first|the first|option 1|first one)$"),
            (1, r"^(?:2|2nd|second|the second|option 2|second one)$"),
            (2, r"^(?:3|3rd|third|the third|option 3|third one)$"),
        )
        for index, pattern in ordinal_patterns:
            if index < len(options) and re.fullmatch(pattern, lowered):
                return [options[index]]

        explicit = [option for option in options if option.lower() in lowered]
        if explicit:
            return explicit

        aliases = [venue for venue in self._venue_follow_up_matches(message) if venue in options]
        if aliases:
            return aliases

        query_tokens = set(re.findall(r"[a-z0-9]+", lowered)) - {
            "at", "stadium", "the", "venue",
        }
        if not query_tokens:
            return []
        partial = [
            option
            for option in options
            if query_tokens <= set(re.findall(r"[a-z0-9]+", option.lower()))
        ]
        return partial if len(partial) == 1 else []


    @staticmethod
    def _append_context(message: str, suffix: str) -> str:
        return f"{message.rstrip(' .?!,;:')} {suffix}"

    def _message_mentions_player(self, message: str) -> bool:
        lowered = message.lower()
        return any(player.lower() in lowered for player in self.repository.list_player_names())

    def _last_player_from_history(self, history: list[ChatHistoryTurn]) -> str | None:
        players = self.repository.list_player_names()
        for turn in reversed(history[-8:]):
            lowered = turn.content.lower()
            for player in players:
                if player.lower() in lowered:
                    return player
        return None

    def _analysis_reply(
        self,
        message: str,
        query_response: QueryResponse,
        resolution_note: str | None,
    ) -> tuple[str, bool]:
        fallback = self._analysis_text(query_response, resolution_note)
        if (
            query_response.status != EvidenceStatus.supported
            or not self.gemini_client.is_configured()
        ):
            return fallback, False
        if self._requires_exact_numeric_response(query_response):
            return fallback, False
        if isinstance(getattr(self.gemini_client, "approved_model", None), str):
            return fallback, False

        prompt = (
            "You are Atlas, an ODI cricket analyst assistant.\n"
            "You are given a database-backed result. Rewrite it as a concise, sharp analyst answer.\n"
            "Rules:\n"
            "- Respect the database result exactly.\n"
            "- Copy every statistic exactly if any statistics are present.\n"
            "- Do not invent statistics or entities.\n"
            "- If external context exists, treat it as secondary.\n"
            "- If a name was resolved, mention it naturally once.\n"
            "- Keep the answer short and useful.\n\n"
            f"User question: {message}\n"
            f"Resolution note: {resolution_note or 'none'}\n"
            f"Database status: {query_response.status.value}\n"
            f"Entities: {', '.join(query_response.interpretation.entities) or 'none'}\n"
            f"Summaries: {' | '.join(block.body for block in query_response.summaries[:2]) or 'none'}\n"
            f"Insufficiencies: {' | '.join(block.detail for block in query_response.insufficiencies[:2]) or 'none'}\n"
            f"Citations: {' | '.join(citation.label for citation in query_response.citations[:4]) or 'none'}\n\n"
            "Reply as Atlas."
        )
        report("Writing the answer")
        generated = self.gemini_client.generate_text(prompt, prefer_complex=False)
        if not generated:
            return fallback, False
        if not self._preserves_numeric_tokens(fallback, generated):
            return fallback, False
        return generated, True

    def _general_conversation_reply(
        self,
        message: str,
        history: list[ChatHistoryTurn],
        resolution_note: str | None,
        query_response: QueryResponse,
    ) -> str:
        if not self.gemini_client.is_configured():
            if resolution_note:
                return f"{resolution_note} I can analyze ODI data once you ask a more specific cricket question."
            return (
                "I can talk generally about ODI cricket and analyze database-backed questions, "
                "but Gemini is not configured right now. Ask a more specific player, venue, or matchup question."
            )

        history_text = "\n".join(
            f"{turn.role}: {turn.content}" for turn in history[-8:] if turn.content.strip()
        )
        prompt = (
            "You are Atlas, an ODI cricket analyst assistant.\n"
            "Rules:\n"
            "- You may talk conversationally about cricket.\n"
            "- If the local database already answered something, do not contradict it.\n"
            "- If the database is insufficient, say that clearly.\n"
            "- Keep answers concise and useful.\n"
            "- If a name was auto-resolved, mention that naturally once.\n\n"
            f"Resolution note: {resolution_note or 'none'}\n"
            f"Database status: {query_response.status.value}\n"
            f"Database summaries: {' | '.join(block.body for block in query_response.summaries[:2]) or 'none'}\n"
            f"Database insufficiencies: {' | '.join(block.detail for block in query_response.insufficiencies[:2]) or 'none'}\n"
            f"Conversation history:\n{history_text or 'none'}\n\n"
            f"User message: {message}\n\n"
            "Reply as Atlas."
        )
        generated = self.gemini_client.generate_text(prompt, prefer_complex=False)
        if generated:
            return generated
        if resolution_note:
            return f"{resolution_note} I could not get the conversational model response, but I can still analyze ODI questions."
        return "I could not get the conversational model response right now, but I can still analyze ODI questions."

    @staticmethod
    def _analysis_text(query_response: QueryResponse, resolution_note: str | None) -> str:
        summary_text = "\n\n".join(block.body for block in query_response.summaries[:2]).strip()
        if not summary_text and query_response.insufficiencies:
            summary_text = query_response.insufficiencies[0].detail
        evidence_text = ChatService._table_text_sections(query_response)
        if evidence_text:
            summary_text = f"{summary_text}\n\n{evidence_text}".strip()
        if resolution_note:
            return f"{resolution_note}\n\n{summary_text}".strip()
        return summary_text or "I analyzed the ODI data and attached the structured evidence below."

    @staticmethod
    def _table_text_sections(query_response: QueryResponse) -> str:
        if not query_response.tables:
            return ""

        sections = []
        for table in query_response.tables[:4]:
            if not table.rows:
                continue
            header = " | ".join(table.columns)
            rows = [
                " | ".join(str(cell) if cell is not None else "-" for cell in row)
                for row in table.rows[:CHAT_TABLE_VISIBLE_ROWS]
            ]
            extra = (
                ""
                if len(table.rows) <= CHAT_TABLE_VISIBLE_ROWS
                else f"\n... {len(table.rows) - CHAT_TABLE_VISIBLE_ROWS} more rows in the evidence panel"
            )
            sections.append(f"{table.title}\n{header}\n" + "\n".join(rows) + extra)
        return "\n\n".join(sections)

    @staticmethod
    def _requires_exact_numeric_response(query_response: QueryResponse) -> bool:
        summary_text = " ".join(block.body for block in query_response.summaries)
        table_values = " ".join(
            str(cell)
            for table in query_response.tables
            for row in table.rows
            for cell in row
            if cell is not None
        )
        source = f"{summary_text} {table_values}".strip()
        return bool(re.search(r"\d", source))

    @staticmethod
    def _preserves_numeric_tokens(fallback: str, generated: str) -> bool:
        fallback_tokens = re.findall(r"\d+(?:\.\d+)?", fallback)
        if not fallback_tokens:
            return True
        generated_tokens = set(re.findall(r"\d+(?:\.\d+)?", generated))
        return all(token in generated_tokens for token in fallback_tokens)

    @staticmethod
    def _looks_like_general_chat(message: str) -> bool:
        lowered = message.lower()
        conversational_markers = (
            "hello",
            "hi",
            "hey",
            "what do you think",
            "can we talk",
            "explain",
            "why",
            "help me think",
            "brainstorm",
        )
        return any(token in lowered for token in conversational_markers)

    @staticmethod
    def _looks_like_coaching_prompt(message: str) -> bool:
        lowered = message.lower()
        coaching_markers = (
            "talk me through",
            "how to judge",
            "how do i judge",
            "how should i judge",
            "help me judge",
            "teach me",
            "what should i look for",
            "walk me through",
        )
        return any(marker in lowered for marker in coaching_markers)

    @staticmethod
    def _offline_coaching_reply(message: str) -> str:
        lowered = message.lower()
        if "spin" in lowered:
            return (
                "To judge a batter's weakness against spin, compare their spin sample with their own pace baseline: "
                "strike rate, dot-ball percentage, false-shot percentage, dismissal rate, and boundary percentage. "
                "Then split by spin type if possible, because wrist spin and finger spin can expose different problems. "
                "A real weakness usually shows up across more than one signal, not just one low-scoring innings."
            )
        return (
            "Judge a batting weakness by comparing the filtered sample with the batter's normal baseline: scoring rate, "
            "dot pressure, false shots, dismissals, boundary rate, and sample size. One metric can mislead; a good read "
            "needs the same pattern across several signals."
        )

    def _build_activity_trace(self, query_response: QueryResponse, used_gemini: bool) -> list[str]:
        trace = []
        if used_gemini:
            trace.append("Gemini reasoning")
        if query_response.interpretation.entities or query_response.tables or query_response.visuals:
            trace.append("ODI database")
        if any(citation.source_type == CitationSource.external_web for citation in query_response.citations):
            trace.append("Web context")
        return trace

    @staticmethod
    def _suggest_follow_ups(query_class: QueryClass, query_response: QueryResponse) -> list[str]:
        filters = query_response.interpretation.filters
        operation = filters.get("semantic_operation")
        if operation == "player_compare":
            return [
                "Compare the same players in powerplay, middle, and death overs.",
                "Compare the same players against a specific team or bowling style.",
            ]
        if isinstance(filters.get("bowling_style"), str):
            return [
                "Compare this result with the player's overall ODI baseline.",
                "Compare the player against pace, off spin, leg spin, and left-arm spin.",
                "Break the result down by powerplay, middle, and death overs.",
            ]
        if "length" in filters.get("semantic_group_by", []):
            return [
                "Compare every length on strike rate, dot-ball percentage, and dismissals.",
                "Break the length results down by powerplay, middle, and death overs.",
            ]
        if operation == "aggregate" and "venue" not in filters:
            return [
                "Adjust the minimum ball threshold and re-sort this result.",
                "Break this result down by powerplay, middle, and death overs.",
            ]
        return suggest_follow_ups(query_class)


def standalone_metric_clarification(
    message: str,
) -> tuple[str, list[ClarificationOption]] | None:
    """Metric choices required before any analytics run, shared by Chat and Workbench."""
    if ChatService._has_ambiguous_ranking_metric(message):
        replacements = (
            ("Runs scored", "most runs"),
            ("Batting strike rate", "highest batting strike rate"),
            ("Wickets taken", "most wickets"),
            ("Economy rate", "best economy rate"),
        )
        return (
            "Which metric should I use to rank the ODI statistics?",
            [
                ClarificationOption(
                    label=label,
                    message=re.sub(
                        r"\bbest\s+(?:statistics|stats|numbers)\b",
                        replacement,
                        message,
                        count=1,
                        flags=re.IGNORECASE,
                    ),
                )
                for label, replacement in replacements
            ],
        )
    if ChatService._has_ambiguous_strike_rate(message):
        return (
            "Do you mean batting strike rate or bowling strike rate?",
            [
                ClarificationOption(
                    label="Batting strike rate",
                    message=re.sub(
                        r"\bstrike rate\b",
                        "batting strike rate",
                        message,
                        count=1,
                        flags=re.IGNORECASE,
                    ),
                ),
                ClarificationOption(
                    label="Bowling strike rate",
                    message=re.sub(
                        r"\bstrike rate\b",
                        "bowling strike rate",
                        message,
                        count=1,
                        flags=re.IGNORECASE,
                    ),
                ),
            ],
        )
    return None


FORMAT_CHOICES = (
    ("ODIs", "in ODIs"),
    ("Tests", "in Tests"),
    ("T20Is", "in T20Is"),
    ("IPL", "in the IPL"),
    ("All T20s", "in all T20 cricket"),
    ("All formats", "across all formats"),
)
# Sent by the "Other / several…" button; the reply asks the user to type formats.
OTHER_FORMATS = "Other / several formats"

_STATS_QUESTION = re.compile(
    r"\b(?:runs?|wickets?|average|strike[ -]?rate|economy|sixes|fours|boundar\w*|dot[ -]?balls?|"
    r"centur\w*|hundreds|fifties|dismiss\w*|scored|stats?|statistics|records?|compare|comparison|"
    r"vs\.?|versus|matchups?|phases?|powerplay|death overs|middle overs|ducks?|innings|batting|bowling|"
    r"most|best|highest|lowest|top)\b",
    re.I,
)
_WOMENS_SCOPE_CUE = re.compile(r"\bwomen(?:['’]?s)?\b", re.I)


def names_format(message: str) -> bool:
    """True when the question names a format or competition, such as ODIs or the WPL."""
    from backend.app.multiformat.chat import _ODI, detect_scope
    from backend.app.multiformat.understanding import COMPETITIONS

    message = message.replace("’", "'")
    return bool(
        _ODI.search(message)
        or detect_scope(message)
        or any(re.search(pattern, message, re.I) for pattern, *_ in COMPETITIONS)
        or re.search(
            r"\b(?:tests?|t20s?|t20is?|twenty20|hundred|domestic|franchise|"
            r"one[- ]?days?|list[ -]a|first[ -]class)\b|all[ -]formats?|across formats|every format",
            message,
            re.I,
        )
    )


_FORMAT_WORDS = re.compile(
    r"\b(?:tests?|t20s?|t20is?|twenty20|hundred|domestic|franchise|women|women's|womens|men|men's|mens|"
    r"one[- ]?days?|list[ -]a|first[ -]class|odis?|internationals?|leagues?|cricket|formats?)\b",
    re.I,
)
_JOINING_WORDS = re.compile(r"\b(?:and|or|both|the|in|all|across|plus|every|of|them)\b|[,&+/]", re.I)


def only_formats(reply: str) -> bool:
    """True for a reply that only names formats or competitions ("T20Is and IPL", "IPL, The Hundred and BBL")."""
    from backend.app.multiformat.chat import _SCOPES
    from backend.app.multiformat.understanding import COMPETITIONS

    if not names_format(reply):
        return False
    rest = reply.replace("’", "'")
    for pattern, *_ in COMPETITIONS:
        rest = re.sub(pattern, " ", rest, flags=re.I)
    for pattern, *_ in _SCOPES:
        rest = pattern.sub(" ", rest)
    rest = _JOINING_WORDS.sub(" ", _FORMAT_WORDS.sub(" ", rest))
    return not rest.strip(" .?!")


def _with_format(question: str, phrase: str) -> str:
    """'Compare X and Y.' + 'in Tests' -> 'Compare X and Y in Tests.'"""
    stripped = question.strip()
    body = stripped.rstrip(" ?.!")
    if not re.match(r"(?:in|across)\b", phrase, re.I):
        phrase = f"in {phrase}"
    return f"{body} {phrase}{'?' if stripped.endswith('?') else '.'}"
