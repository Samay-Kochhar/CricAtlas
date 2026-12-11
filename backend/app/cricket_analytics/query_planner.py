from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Literal, cast

from pydantic import ValidationError

from backend.app.config import DEFAULT_GEMINI_PRO_MODEL
from backend.app.cricket_analytics.canonical_meaning import (
    CanonicalMeaningResolver,
    MeaningStatus,
    _extract_players,
    compile_canonical_meaning,
)
from backend.app.cricket_analytics.canonical_patches import (
    canonical_meaning_from_state,
    interpret_meaning_patch,
)
from backend.app.cricket_analytics.language_meaning import (
    LanguageMeaningCandidate,
    MeaningCallReason,
    extraction_prompt,
)
from backend.app.cricket_analytics.canonical_dismissals import DISMISSAL_TYPE_SOURCE
from backend.app.cricket_analytics.match_facts import (
    TOSS_PATTERN,
    WORLD_CUP_COMPETITIONS_BY_YEAR,
    extract_match_fact_meaning,
)
from backend.app.cricket_analytics.ontology import METRICS, ontology_context
from backend.app.cricket_analytics.plan_normalizer import (
    is_passive_dismissal_question,
    normalize_plan,
    requested_bowling_style,
    requested_limit_from_wording,
    requested_metric_from_wording,
    requested_minimum_sample,
    requested_sort_direction,
)
from backend.app.cricket_analytics.plan_validator import validate_plan
from backend.app.cricket_analytics.player_roles import PlayerParticipation, PlayerRoleResolver, Role
from backend.app.cricket_analytics.response_policy import (
    POLICY_SOURCE,
    apply_response_policy,
    capability_outcome,
)
from backend.app.cricket_analytics.schemas import CricketQueryPlan, MinimumSampleSpec, OperationType, SortSpec, ValidationResult
from backend.app.cricket_analytics.venue_resolution import venue_alias_matches
from backend.app.cricket_analytics.trace import QueryTrace
from backend.app.services.gemini_client import GeminiClient, GeminiStructuredResult
from backend.app.services.player_resolution import ALIASES, normalize_name, resolve_player_name


LEFT_HAND_TERMS = ("left-handers", "left handers", "left-hand batters", "left-handed batters")
RIGHT_HAND_TERMS = ("right-handers", "right handers", "right-hand batters", "right-handed batters")


def _mentions_both_hands(question: str) -> bool:
    return any(token in question for token in LEFT_HAND_TERMS) and any(
        token in question for token in RIGHT_HAND_TERMS
    )


@dataclass(slots=True)
class PlannerResult:
    plan: CricketQueryPlan | None
    validation: ValidationResult
    used_gemini: bool


class SemanticQueryPlanner:
    def __init__(
        self,
        gemini_client: GeminiClient,
        available_players: list[str],
        available_venues: list[str] | None = None,
        available_teams: list[str] | None = None,
        *,
        allow_dev_fallback: bool = True,
        player_participation: dict[str, PlayerParticipation] | None = None,
    ) -> None:
        self.gemini_client = gemini_client
        self.available_players = available_players
        self.available_venues = available_venues or []
        self.available_teams = available_teams or []
        self.allow_dev_fallback = allow_dev_fallback
        self.player_roles = PlayerRoleResolver(player_participation)

    def plan(
        self,
        question: str,
        trace: QueryTrace,
        conversation_state: Any | None = None,
    ) -> PlannerResult:
        patched = self._plan_canonical_patch(question, trace, conversation_state)
        if patched is not None:
            return patched
        match_fact = self._plan_registered_match_fact(question, trace)
        if match_fact is not None:
            return match_fact
        team_metric = self._plan_registered_team_metric(question, trace)
        if team_metric is not None:
            return team_metric
        canonical_state = (
            None
            if canonical_meaning_from_state(conversation_state) is not None
            else conversation_state
        )
        canonical = self._plan_canonical_slice(question, trace, canonical_state)
        if canonical is not None:
            return canonical

        use_fast_local_plan = (
            self.allow_dev_fallback
            and self._has_explicit_deterministic_intent(question)
        )
        if use_fast_local_plan:
            fast_plan = self._plan_with_deterministic_fallback(question, trace)
            if fast_plan.plan is not None and fast_plan.validation.valid:
                return fast_plan

        if self.gemini_client.is_configured():
            planned = self._plan_with_gemini(question, trace, prefer_complex=self._needs_complex_model(question))
            if planned.plan is not None and planned.validation.valid:
                self._finalize_planner_trace(trace, repair_outcome="not_needed")
                return planned
            repaired = self._repair_with_gemini(question, planned.plan, planned.validation, trace)
            self._finalize_planner_trace(
                trace,
                repair_outcome=(
                    "succeeded" if repaired.plan is not None and repaired.validation.valid else "failed"
                ),
            )
            if repaired.plan is not None and repaired.validation.valid:
                return repaired

        if not self.allow_dev_fallback:
            validation = ValidationResult(
                valid=False,
                errors=["Semantic V2 planner could not produce a validated LLM plan."],
            )
            trace.validation_result = validation.model_dump(mode="json")
            trace.final_answer_metadata = {"planner_fallback": "disabled"}
            if not trace.planner_outcome:
                trace.planner_outcome = {
                    "attempt_count": 0,
                    "selected_model": None,
                    "finish_reason": None,
                    "parse_outcome": "not_attempted",
                    "validation_outcome": "not_run",
                    "repair_outcome": "not_attempted",
                    "latency_ms": 0.0,
                }
            return PlannerResult(plan=None, validation=validation, used_gemini=self.gemini_client.is_configured())

        return self._plan_with_deterministic_fallback(question, trace)

    def _plan_registered_match_fact(
        self, question: str, trace: QueryTrace
    ) -> PlannerResult | None:
        # Capability policy (for example future prediction) keeps precedence.
        if capability_outcome(question) is not None:
            return None
        meaning = extract_match_fact_meaning(
            question,
            tuple(self.available_teams),
            tuple(_extract_players(question, self.available_players)),
            tuple(self._extract_venues(question.lower())),
        )
        if meaning is None:
            return None
        completeness = meaning.completeness(question)
        trace.language_meaning_candidate = {
            "version": 1,
            **meaning.canonical(),
            "issues": [
                {"concept": issue.concept, "requested": issue.requested}
                for issue in meaning.issues
            ],
        }
        trace.canonical_meaning = meaning.canonical()
        trace.completeness_result = completeness
        outcome = meaning.outcome()
        if outcome is not None:
            status, message = outcome
            if status == "clarification":
                trace.meaning_resolution = {
                    "status": "clarification",
                    "clarification": message,
                    "clarification_options": [],
                    "candidate_sources": ["registered_match_fact_language"],
                }
            else:
                trace.meaning_resolution = {
                    "status": status,
                    "reason": message,
                    "candidate_sources": ["registered_match_fact_language"],
                }
            validation = ValidationResult(valid=False, errors=[message])
            trace.validation_result = validation.model_dump(mode="json")
            return PlannerResult(plan=None, validation=validation, used_gemini=False)

        plan = meaning.compile()
        validation = validate_plan(plan, question)
        trace.meaning_resolution = {
            "status": "resolved",
            "candidate_sources": ["registered_match_fact_language"],
        }
        trace.parsed_json_plan = plan.model_dump(mode="json")
        trace.normalized_plan = plan.model_dump(mode="json")
        trace.validation_result = validation.model_dump(mode="json")
        trace.operation_type = plan.operation
        trace.planner_outcome = {
            "attempt_count": 0,
            "selected_model": None,
            "finish_reason": None,
            "parse_outcome": "registered_match_fact",
            "validation_outcome": "valid" if validation.valid else "invalid",
            "repair_outcome": "not_needed",
            "latency_ms": 0.0,
        }
        return PlannerResult(plan=plan, validation=validation, used_gemini=False)

    def _plan_registered_team_metric(
        self, question: str, trace: QueryTrace
    ) -> PlannerResult | None:
        """Team rankings with explicit batting/bowling-team roles (no model call).

        Only questions the capability policy would otherwise refuse as team
        analysis are claimed, so no existing answer changes route; every other
        capability outcome (for example prediction) keeps precedence.
        """
        from backend.app.cricket_analytics.response_policy import TEAM_ANALYSIS_UNSUPPORTED
        from backend.app.cricket_analytics.team_metrics import (
            TEAM_METRIC_SOURCE,
            extract_team_metric_meaning,
            names_team_role,
        )

        outcome = capability_outcome(question)
        if outcome is not None and outcome[1] != TEAM_ANALYSIS_UNSUPPORTED:
            return None
        if outcome is None and not names_team_role(question):
            # Explicit bowling/batting-side wording is always a team subject,
            # never a player ranking.
            return None
        resolver = CanonicalMeaningResolver(
            available_players=self.available_players,
            available_venues=self.available_venues,
            available_teams=self.available_teams,
            player_participation=self.player_roles.participation,
        )
        meaning = extract_team_metric_meaning(question, resolver, self.available_teams)
        if meaning is None:
            return None
        trace.language_meaning_candidate = {"version": 1, **meaning.canonical()}
        trace.canonical_meaning = meaning.canonical()
        trace.completeness_result = meaning.completeness(question)
        result = meaning.outcome()
        if result is not None:
            status, message, options = result
            trace.meaning_resolution = (
                {
                    "status": "clarification",
                    "clarification": message,
                    "clarification_options": options,
                    "candidate_sources": [TEAM_METRIC_SOURCE],
                }
                if status == "clarification"
                else {
                    "status": status,
                    "reason": message,
                    "candidate_sources": [TEAM_METRIC_SOURCE],
                }
            )
            validation = ValidationResult(valid=False, errors=[message])
            trace.validation_result = validation.model_dump(mode="json")
            return PlannerResult(plan=None, validation=validation, used_gemini=False)

        plan = meaning.compile()
        validation = validate_plan(plan, question)
        trace.meaning_resolution = {
            "status": "resolved",
            "candidate_sources": [TEAM_METRIC_SOURCE],
        }
        trace.parsed_json_plan = plan.model_dump(mode="json")
        trace.normalized_plan = plan.model_dump(mode="json")
        trace.validation_result = validation.model_dump(mode="json")
        trace.operation_type = plan.operation
        trace.planner_outcome = {
            "attempt_count": 0,
            "selected_model": None,
            "finish_reason": None,
            "parse_outcome": "registered_team_metric",
            "validation_outcome": "valid" if validation.valid else "invalid",
            "repair_outcome": "not_needed",
            "latency_ms": 0.0,
        }
        return PlannerResult(plan=plan, validation=validation, used_gemini=False)

    def _plan_canonical_patch(
        self,
        question: str,
        trace: QueryTrace,
        conversation_state: Any | None,
    ) -> PlannerResult | None:
        previous = canonical_meaning_from_state(conversation_state)
        if previous is None:
            return None
        resolver = CanonicalMeaningResolver(
            available_players=self.available_players,
            available_venues=self.available_venues,
            available_teams=self.available_teams,
            player_participation=self.player_roles.participation,
        )
        resolution = interpret_meaning_patch(resolver, question, previous)
        if resolution.status == "not_applicable":
            return None
        trace.meaning_patch = (
            resolution.patch.model_dump(mode="json") if resolution.patch else None
        )
        if resolution.patch is not None:
            trace.completeness_result = {
                "complete": True,
                "allows_execution": resolution.status == "resolved",
                "facts": [
                    {
                        "fact_type": (
                            "filter"
                            if operation.target.startswith("filter.")
                            else "sample_threshold"
                            if operation.target == "minimum_sample"
                            else operation.target
                        ),
                        "concept": operation.target,
                        "requested": operation.value,
                        "evidence": question,
                        "disposition": (
                            "explicitly_replaced_removed"
                            if operation.action in {"replace", "remove"}
                            else "compiled"
                        ),
                        "canonical_target": operation.target,
                        "reason": f"Conversation state {operation.action} operation.",
                    }
                    for operation in resolution.patch.operations
                ],
            }
        if resolution.status == "clarification" or resolution.meaning is None:
            trace.meaning_resolution = {
                "status": "clarification",
                "clarification": resolution.clarification,
                "clarification_options": resolution.clarification_options,
                "candidate_sources": ["structured_patch"],
            }
            validation = ValidationResult(
                valid=False,
                errors=[resolution.clarification or "Clarify the contextual update."],
            )
            trace.validation_result = validation.model_dump(mode="json")
            return PlannerResult(plan=None, validation=validation, used_gemini=False)

        plan = compile_canonical_meaning(resolution.meaning)
        validation = validate_plan(plan, question)
        validation = self._validate_explicit_scope(plan, question, validation)
        trace.canonical_meaning = resolution.meaning.model_dump(mode="json")
        trace.meaning_resolution = {
            "status": "resolved",
            "candidate_sources": ["structured_patch"],
        }
        trace.normalized_plan = plan.model_dump(mode="json")
        trace.validation_result = validation.model_dump(mode="json")
        trace.operation_type = plan.operation
        trace.planner_outcome = {
            "attempt_count": 0,
            "selected_model": None,
            "finish_reason": None,
            "parse_outcome": "canonical_meaning_patch",
            "validation_outcome": "valid" if validation.valid else "invalid",
            "repair_outcome": "not_needed",
            "latency_ms": 0.0,
        }
        return PlannerResult(plan=plan, validation=validation, used_gemini=False)

    def _plan_canonical_slice(
        self,
        question: str,
        trace: QueryTrace,
        conversation_state: Any | None,
    ) -> PlannerResult | None:
        language_resolver = CanonicalMeaningResolver(
            available_players=self.available_players,
            available_venues=self.available_venues,
            available_teams=self.available_teams,
            player_participation=self.player_roles.participation,
        )
        language_resolution = language_resolver.resolve(question, conversation_state)
        language_resolution = apply_response_policy(
            question,
            language_resolution,
            available_players=self.available_players,
            player_roles=self.player_roles,
            conversation_state=conversation_state,
        )
        if language_resolution.status == MeaningStatus.not_applicable:
            return None
        if (
            POLICY_SOURCE not in language_resolution.candidate_sources
            and not language_resolver.accepts(question, conversation_state)
        ):
            return None

        resolution = language_resolution
        rules_first = isinstance(getattr(self.gemini_client, "approved_model", None), str)
        local_outcome = (
            language_resolution.status in {MeaningStatus.resolved, MeaningStatus.data_limitation}
            or bool(language_resolution.clarification_options)
        )
        should_read_with_model = rules_first and not local_outcome or (
            not rules_first and not self.allow_dev_fallback
        )
        used_gemini = self.gemini_client.is_configured() and should_read_with_model
        if used_gemini and POLICY_SOURCE not in resolution.candidate_sources:
            candidate = self._extract_meaning(question, conversation_state, trace)
            if candidate is None:
                parse_outcome = trace.planner_attempts[-1]["parse_outcome"]
                resolution.fallback_reason = (
                    "unavailable_model"
                    if parse_outcome == "unavailable"
                    else "malformed_model"
                )
            if candidate is not None:
                resolution = language_resolver.resolve_candidate(
                    question, conversation_state, candidate
                )
                if (
                    language_resolution.status != MeaningStatus.resolved
                    and resolution.status == MeaningStatus.clarification
                    and DISMISSAL_TYPE_SOURCE not in language_resolution.candidate_sources
                ):
                    reason = (
                        MeaningCallReason.ambiguous
                        if resolution.clarification_options
                        else MeaningCallReason.unresolved
                    )
                    secondary = self._extract_meaning(
                        question,
                        conversation_state,
                        trace,
                        reason=reason,
                        previous=candidate,
                    )
                    if secondary is not None:
                        resolution = language_resolver.resolve_refinement(
                            question,
                            conversation_state,
                            candidate,
                            secondary,
                        )
        if resolution.status != MeaningStatus.resolved or resolution.meaning is None:
            if resolution.completeness is not None:
                trace.completeness_result = resolution.completeness.model_dump(mode="json")
            validation = ValidationResult(
                valid=False,
                errors=[
                    resolution.clarification
                    or resolution.reason
                    or "Unresolved cricket meaning"
                ],
            )
            trace.meaning_resolution = resolution.model_dump(
                mode="json", exclude={"meaning"}
            )
            trace.validation_result = validation.model_dump(mode="json")
            self._finalize_planner_trace(trace, repair_outcome="not_needed")
            return PlannerResult(
                plan=None, validation=validation, used_gemini=used_gemini
            )

        plan = compile_canonical_meaning(resolution.meaning)
        if resolution.completeness is not None:
            trace.completeness_result = resolution.completeness.model_dump(mode="json")
        validation = validate_plan(plan, question)
        validation = self._validate_explicit_scope(plan, question, validation)
        trace.canonical_meaning = resolution.meaning.model_dump(mode="json")
        trace.meaning_resolution = resolution.model_dump(
            mode="json",
            exclude={"meaning"},
        )
        trace.normalized_plan = plan.model_dump(mode="json")
        trace.validation_result = validation.model_dump(mode="json")
        trace.operation_type = plan.operation
        if used_gemini:
            self._finalize_planner_trace(trace, repair_outcome="not_needed")
        else:
            trace.planner_outcome = {
                "attempt_count": 0,
                "selected_model": None,
                "finish_reason": None,
                "parse_outcome": "canonical_meaning",
                "validation_outcome": "valid" if validation.valid else "invalid",
                "repair_outcome": "not_needed",
                "latency_ms": 0.0,
            }
        return PlannerResult(
            plan=plan,
            validation=validation,
            used_gemini=used_gemini,
        )

    def _extract_meaning(
        self,
        question: str,
        conversation_state: Any | None,
        trace: QueryTrace,
        *,
        reason: MeaningCallReason = MeaningCallReason.initial_extraction,
        previous: LanguageMeaningCandidate | None = None,
    ) -> LanguageMeaningCandidate | None:
        prompt = extraction_prompt(question, conversation_state)
        if previous is not None:
            prompt += f"\nResolve the remaining meaning uncertainty using this prior language evidence: {previous.model_dump_json()}"
        model_name = getattr(self.gemini_client, "approved_model", None)
        if not isinstance(model_name, str):
            setting = "default_model" if reason == MeaningCallReason.initial_extraction else "complex_model"
            model_name = getattr(self.gemini_client, setting, None)
        if not isinstance(model_name, str):
            model_name = DEFAULT_GEMINI_PRO_MODEL
        try:
            generator = getattr(self.gemini_client, "generate_structured", None)
            if callable(generator):
                generated = generator(
                    prompt,
                    response_schema=LanguageMeaningCandidate.model_json_schema(),
                    prefer_complex=reason != MeaningCallReason.initial_extraction,
                    model_name=model_name,
                    max_output_tokens=2048,
                )
            else:
                raw = self.gemini_client.generate_text(
                    prompt,
                    prefer_complex=reason != MeaningCallReason.initial_extraction,
                )
                generated = GeminiStructuredResult(
                    text=raw,
                    selected_model=model_name,
                    model_version=None,
                    finish_reason="STOP" if raw else None,
                    latency_ms=0,
                    schema_constrained=False,
                )
        except (RuntimeError, ValueError):
            generated = GeminiStructuredResult(
                text=None,
                selected_model=model_name,
                model_version=None,
                finish_reason=None,
                latency_ms=0,
                error_kind="extraction_unavailable",
            )
        trace.gemini_raw_response = generated.text
        attempt = {
            "attempt": "meaning_extraction",
            "reason": reason.value,
            "selected_model": generated.selected_model,
            "model_version": generated.model_version,
            "finish_reason": generated.finish_reason,
            "latency_ms": round(generated.latency_ms, 3),
            "error_kind": generated.error_kind,
            "schema_constrained": generated.schema_constrained,
            "prompt_token_count": generated.prompt_token_count,
            "output_token_count": generated.output_token_count,
            "parse_outcome": "not_started",
            "validation_outcome": "not_run",
            "raw_response": generated.text,
        }
        trace.planner_attempts.append(attempt)
        if generated.finish_reason != "STOP" or not generated.text:
            attempt["parse_outcome"] = (
                "truncated"
                if generated.finish_reason == "MAX_TOKENS"
                else "unavailable"
            )
            return None
        try:
            candidate = LanguageMeaningCandidate.model_validate_json(generated.text)
        except ValidationError:
            attempt["parse_outcome"] = "schema_invalid"
            return None
        attempt["parse_outcome"] = "parsed"
        attempt["validation_outcome"] = "valid"
        trace.language_meaning_candidate = candidate.model_dump(mode="json")
        return candidate

    def _plan_with_deterministic_fallback(
        self, question: str, trace: QueryTrace
    ) -> PlannerResult:
        fallback = self._fallback_plan(question)
        normalized = self._normalize_and_resolve_players(
            fallback, question, infer_meaning=True
        )
        validation = validate_plan(normalized, question)
        validation = self._validate_explicit_scope(normalized, question, validation)
        trace.parsed_json_plan = fallback.model_dump(mode="json")
        trace.normalized_plan = normalized.model_dump(mode="json")
        trace.validation_result = validation.model_dump(mode="json")
        trace.operation_type = normalized.operation
        return PlannerResult(plan=normalized, validation=validation, used_gemini=False)

    def _has_explicit_deterministic_intent(self, question: str) -> bool:
        lowered = question.lower()
        if self._is_yearly_trend_question(lowered):
            return True

        metric_or_analysis_wording = re.search(
            r"\b(?:"
            r"strike rate|scoring rate|run rate|runs?|average|economy|economical|"
            r"wickets?|dismissals?|dismissed|dismisses|dot balls?|boundaries|boundary rate|"
            r"false shots?|yorkers?|control percentage|balls faced|legal balls|overs bowled|"
            r"fastest|slowest|destructive|dominates?|struggles?|weakness(?:es)?"
            r")\b",
            lowered,
        )
        if metric_or_analysis_wording:
            return True

        named_players = self._extract_players(question)
        return len(named_players) >= 2 and bool(
            re.search(r"\b(?:against|versus|vs|matchup)\b", lowered)
        )

    def _plan_with_gemini(self, question: str, trace: QueryTrace, prefer_complex: bool) -> PlannerResult:
        prompt = self._planner_prompt(question)
        return self._run_gemini_attempt(
            question,
            prompt,
            trace,
            attempt="initial",
            prefer_complex=prefer_complex,
        )

    def _repair_with_gemini(
        self,
        question: str,
        invalid_plan: CricketQueryPlan | None,
        validation: ValidationResult,
        trace: QueryTrace,
    ) -> PlannerResult:
        prompt = (
            "Repair this cricket analytics JSON plan. Return JSON only.\n"
            "Do not write SQL. Use only the provided ontology and schema.\n\n"
            f"Ontology: {json.dumps(ontology_context(), sort_keys=True)}\n"
            f"Original question: {question}\n"
            f"Invalid plan or response: {invalid_plan.model_dump_json() if invalid_plan else trace.gemini_raw_response}\n"
            f"Validation errors: {validation.model_dump_json()}\n"
        )
        return self._run_gemini_attempt(
            question,
            prompt,
            trace,
            attempt="repair",
            prefer_complex=True,
        )

    def _run_gemini_attempt(
        self,
        question: str,
        prompt: str,
        trace: QueryTrace,
        *,
        attempt: str,
        prefer_complex: bool,
    ) -> PlannerResult:
        generated = self._generate_structured(prompt, prefer_complex=prefer_complex)
        raw = generated.text
        if attempt == "repair":
            trace.gemini_raw_response = f"{trace.gemini_raw_response or ''}\n\nREPAIR:\n{raw or ''}".strip()
        else:
            trace.gemini_raw_response = raw

        attempt_trace: dict[str, Any] = {
            "attempt": attempt,
            "selected_model": generated.selected_model,
            "model_version": generated.model_version,
            "finish_reason": generated.finish_reason,
            "latency_ms": round(generated.latency_ms, 3),
            "parse_outcome": "not_started",
            "validation_outcome": "not_run",
            "error_kind": generated.error_kind,
            "prompt_token_count": generated.prompt_token_count,
            "output_token_count": generated.output_token_count,
            "schema_constrained": generated.schema_constrained,
        }
        trace.planner_attempts.append(attempt_trace)

        if generated.finish_reason != "STOP":
            attempt_trace["parse_outcome"] = (
                "truncated" if generated.finish_reason == "MAX_TOKENS" else "incomplete"
            )
            validation = ValidationResult(
                valid=False,
                errors=[f"Gemini planner did not finish cleanly ({generated.finish_reason or 'unknown'})."],
            )
            trace.validation_result = validation.model_dump(mode="json")
            return PlannerResult(plan=None, validation=validation, used_gemini=True)

        if not raw:
            attempt_trace["parse_outcome"] = "empty"
            validation = ValidationResult(valid=False, errors=["Gemini returned no planner response."])
            trace.validation_result = validation.model_dump(mode="json")
            return PlannerResult(plan=None, validation=validation, used_gemini=True)

        payload = self._parse_json_object(raw)
        trace.parsed_json_plan = payload if isinstance(payload, dict) else None
        if not isinstance(payload, dict):
            attempt_trace["parse_outcome"] = "invalid_json"
            validation = ValidationResult(
                valid=False,
                errors=["Gemini response was not a valid JSON object."],
            )
            trace.validation_result = validation.model_dump(mode="json")
            return PlannerResult(plan=None, validation=validation, used_gemini=True)

        try:
            plan = CricketQueryPlan.model_validate(payload)
        except ValidationError as exc:
            attempt_trace["parse_outcome"] = "schema_invalid"
            attempt_trace["validation_outcome"] = "invalid"
            validation = ValidationResult(valid=False, errors=[f"Plan schema validation failed: {exc}"])
            trace.validation_result = validation.model_dump(mode="json")
            return PlannerResult(plan=None, validation=validation, used_gemini=True)

        attempt_trace["parse_outcome"] = "parsed"
        normalized = self._normalize_and_resolve_players(
            plan,
            question,
            infer_meaning=not generated.schema_constrained,
        )
        validation = validate_plan(normalized, question)
        validation = self._validate_explicit_scope(normalized, question, validation)
        attempt_trace["validation_outcome"] = "valid" if validation.valid else "invalid"
        trace.normalized_plan = normalized.model_dump(mode="json")
        trace.validation_result = validation.model_dump(mode="json")
        trace.operation_type = normalized.operation
        return PlannerResult(plan=normalized, validation=validation, used_gemini=True)

    def _validate_explicit_scope(
        self,
        plan: CricketQueryPlan,
        question: str,
        validation: ValidationResult,
    ) -> ValidationResult:
        from backend.app.cricket_analytics.match_state_filters import (
            strip_match_state_phrases,
        )

        # Predicate wording ("over 8") is not reread as an over/phase scope.
        lowered = strip_match_state_phrases(question)
        inferred = self._infer_filters(question, lowered, plan.metric)
        expected_split, expected_values = self._infer_split(lowered, inferred)
        errors = list(validation.errors)
        canonical_breakdown = plan.question_subject == "breakdown" and plan.explanation_intent == "canonical cricket meaning"
        canonical_split = bool(
            plan.question_subject
            and plan.question_subject.startswith("split_")
            and plan.explanation_intent == "canonical cricket meaning"
        )
        canonical_comparison_view = bool(
            plan.question_subject == "comparison"
            and plan.explanation_intent == "canonical cricket meaning"
            and plan.filters.get("comparison_view") == expected_split
        )
        if expected_split is not None and not (
            canonical_split
            or canonical_comparison_view
            or (canonical_breakdown and expected_split in plan.group_by)
        ):
            if plan.operation != "split_compare":
                errors.append(
                    f"Question requests a {expected_split} split comparison, but the plan uses {plan.operation}."
                )
            elif plan.split_by != expected_split:
                errors.append(
                    f"Question requests split_by {expected_split!r}, but the plan uses {plan.split_by!r}."
                )
            elif expected_values and plan.compare_values != expected_values:
                errors.append(
                    f"Question requests split values {expected_values!r}, but the plan uses {plan.compare_values!r}."
                )
        if plan.operation not in {"aggregate", "player_compare", "matchup", "split_compare"}:
            return validation.model_copy(update={"valid": not errors, "errors": errors})
        scope_keys = {
            "venue",
            "venues",
            "phase",
            "years",
            "year_mode",
            "opposition",
            "bowling_style",
        }
        for key in scope_keys:
            if canonical_breakdown and key in plan.group_by and key not in plan.filters:
                continue
            if canonical_split and key == {
                "phase": "phase",
                "bowling_style_group": "bowling_style",
            }.get(plan.split_by):
                continue
            if key == "phase" and plan.filters.get("comparison_view") == "phase":
                continue
            expected = inferred.get(key)
            if expected is not None and plan.filters.get(key) != expected:
                errors.append(
                    f"Question requests {key} filter {expected!r}, but the plan does not preserve it."
                )
        return validation.model_copy(update={"valid": not errors, "errors": errors})

    def _generate_structured(self, prompt: str, *, prefer_complex: bool) -> GeminiStructuredResult:
        generator = getattr(self.gemini_client, "generate_structured", None)
        if callable(generator):
            return generator(
                prompt,
                response_schema=CricketQueryPlan.model_json_schema(),
                prefer_complex=prefer_complex,
                max_output_tokens=2048,
            )

        # Compatibility for existing test doubles. The production Gemini client always uses the typed path above.
        raw = self.gemini_client.generate_text(prompt, prefer_complex=prefer_complex)
        return GeminiStructuredResult(
            text=raw,
            selected_model="legacy-test-double",
            model_version=None,
            finish_reason="STOP" if raw else None,
            latency_ms=0.0,
            error_kind=None if raw else "empty_response",
            schema_constrained=False,
        )

    @staticmethod
    def _finalize_planner_trace(trace: QueryTrace, *, repair_outcome: str) -> None:
        last_attempt = trace.planner_attempts[-1] if trace.planner_attempts else {}
        trace.planner_outcome = {
            "attempt_count": len(trace.planner_attempts),
            "selected_model": last_attempt.get("selected_model"),
            "model_version": last_attempt.get("model_version"),
            "finish_reason": last_attempt.get("finish_reason"),
            "parse_outcome": last_attempt.get("parse_outcome", "not_attempted"),
            "validation_outcome": last_attempt.get("validation_outcome", "not_run"),
            "repair_outcome": repair_outcome,
            "model_call_reasons": [item.get("reason", "legacy_plan_repair" if item.get("attempt") == "repair" else "legacy_plan_generation") for item in trace.planner_attempts],
            "latency_ms": round(
                sum(float(item.get("latency_ms", 0.0)) for item in trace.planner_attempts),
                3,
            ),
        }

    def _normalize_and_resolve_players(
        self,
        plan: CricketQueryPlan,
        question: str,
        *,
        infer_meaning: bool,
    ) -> CricketQueryPlan:
        normalized = normalize_plan(plan)
        filters = dict(normalized.filters)

        for key in ("batter", "bowler", "player"):
            value = filters.get(key)
            if not isinstance(value, str):
                continue
            resolution = resolve_player_name(value, self.available_players)
            if resolution.canonical_name:
                filters[key] = resolution.canonical_name

        compare_players = filters.get("compare_players")
        if infer_meaning and normalized.operation == "player_compare" and not isinstance(compare_players, list):
            compare_players = normalized.compare_values or self._extract_players(question)
        if isinstance(compare_players, list):
            resolved_players: list[object] = []
            for value in compare_players:
                if not isinstance(value, str):
                    resolved_players.append(value)
                    continue
                resolution = resolve_player_name(value, self.available_players)
                resolved_players.append(resolution.canonical_name or value)
            filters["compare_players"] = resolved_players

        updates: dict[str, object] = {"filters": filters}
        resolved_compare_players = filters.get("compare_players")
        if (
            normalized.operation == "player_compare"
            and isinstance(resolved_compare_players, list)
            and len(resolved_compare_players) >= 2
            and (
                infer_meaning
                or not self._comparison_has_explicit_metric_request(question.lower())
            )
        ):
            comparison_metrics = self._infer_comparison_metrics(
                question.lower(),
                normalized.metric,
                normalized.entity,
            )
            filters["comparison_metrics"] = comparison_metrics
            primary_metric = comparison_metrics[0]
            updates.update(
                {
                    "filters": filters,
                    "metric": primary_metric,
                    "group_by": [normalized.entity],
                    "sort": SortSpec(by=primary_metric, direction=METRICS[primary_metric].default_sort),
                }
            )

        normalized = normalized.model_copy(update=updates)
        normalized = self._apply_yearly_trend_contract(
            normalized,
            question,
            infer_metric=infer_meaning,
        )
        return self._apply_question_guardrails(normalized, question) if infer_meaning else normalized

    @staticmethod
    def _is_yearly_trend_question(lowered: str) -> bool:
        explicit_time_wording = any(
            token in lowered
            for token in (
                "by year",
                "year by year",
                "each year",
                "year-wise",
                "year wise",
                "trend",
                "over time",
            )
        )
        change_wording = any(
            token in lowered
            for token in (
                "become more",
                "become less",
                "changed",
                "change since",
                "change after",
                "improved",
                "declined",
                "increased",
                "decreased",
            )
        )
        has_year_scope = bool(re.search(r"\b(?:since|after)\s+20\d{2}\b", lowered))
        return explicit_time_wording or (change_wording and has_year_scope)

    @staticmethod
    def _apply_yearly_trend_contract(
        plan: CricketQueryPlan,
        question: str,
        *,
        infer_metric: bool,
    ) -> CricketQueryPlan:
        lowered = question.lower()
        if plan.operation != "aggregate" or not SemanticQueryPlanner._is_yearly_trend_question(lowered):
            return plan

        metric = plan.metric
        if (
            infer_metric
            and plan.entity == "batter"
            and any(token in lowered for token in ("destructive", "improved", "improving"))
            and not any(token in lowered for token in ("runs", "average", "dot ball", "boundary"))
        ):
            metric = "batting_strike_rate"

        minimum_sample = plan.minimum_sample
        if not plan.minimum_sample_explicit and metric in METRICS:
            defaults = METRICS[metric].minimum_sample.as_dict()
            minimum_sample = MinimumSampleSpec(**defaults) if defaults else None

        return plan.model_copy(
            update={
                "metric": metric,
                "group_by": ["year"],
                "sort": SortSpec(by="year", direction="asc"),
                "limit": 50,
                "minimum_sample": minimum_sample,
                "question_subject": "yearly_trend",
            }
        )

    @staticmethod
    def _apply_question_guardrails(plan: CricketQueryPlan, question: str) -> CricketQueryPlan:
        lowered = question.lower()
        filters = dict(plan.filters)
        compare_players = filters.get("compare_players")
        has_comparison_pair = isinstance(compare_players, list) and len(compare_players) >= 2
        leaderboard_wording = (
            any(prefix in lowered for prefix in ("who has", "which batter", "which bowler", "which player"))
            and any(
                token in lowered
                for token in ("best", "worst", "highest", "lowest", "most", "least", "fewest")
            )
        )

        operation = plan.operation
        entity = plan.entity
        group_by = plan.group_by
        unsupported_reason = plan.unsupported_reason
        direct_batter_style_metric = (
            operation == "matchup"
            and isinstance(filters.get("batter"), str)
            and "bowler" not in filters
            and any(token in lowered for token in ("strike rate", "average", "dot ball", "boundary"))
            and not any(token in lowered for token in ("matchup", "which bowler", "dismissed", "dismisses", "controls"))
        )
        if direct_batter_style_metric:
            operation = "aggregate"
            group_by = ["batter"]
        if operation == "aggregate" and SemanticQueryPlanner._asks_for_bowling_perspective(lowered):
            if "bowler" not in filters:
                named_player = filters.pop("batter", None)
                if isinstance(named_player, str):
                    filters["bowler"] = named_player
            entity = "bowler"
            if not group_by or group_by in (["batter"], ["bowler"]):
                group_by = ["bowler"]
        if operation == "player_compare" and leaderboard_wording and not has_comparison_pair:
            operation = "aggregate"
            group_by = [plan.entity] if plan.entity in {"batter", "bowler", "team"} else group_by
            filters.pop("compare_players", None)
            filters.pop("comparison_metrics", None)
        if (
            operation == "player_compare"
            and not has_comparison_pair
            and SemanticQueryPlanner._is_direct_player_metric_question(lowered, filters)
        ):
            operation = "aggregate"
            group_by = [plan.entity] if plan.entity in {"batter", "bowler"} else group_by
            filters.pop("compare_players", None)
            filters.pop("comparison_metrics", None)
            unsupported_reason = None

        explicit_minimum = requested_minimum_sample(lowered, plan.metric)
        ranking_wording = any(
            token in lowered
            for token in (
                "best",
                "worst",
                "highest",
                "lowest",
                "most",
                "least",
                "fewest",
                "biggest",
                "smallest",
                "fastest",
                "slowest",
            )
        )
        metric = METRICS.get(plan.metric)
        is_rate_ranking = bool(metric and metric.denominator is not None and ranking_wording)
        minimum_sample: MinimumSampleSpec | None = None
        if plan.question_subject == "yearly_trend":
            minimum_sample = plan.minimum_sample
        elif explicit_minimum:
            minimum_sample = explicit_minimum
        elif is_rate_ranking:
            defaults = metric.minimum_sample.as_dict() if metric else {}
            minimum_sample = MinimumSampleSpec(**defaults) if defaults else None

        requested_direction = (
            requested_sort_direction(
                lowered,
                plan.metric,
                entity,
                group_by=group_by,
                filters=filters,
            )
            if operation == "aggregate"
            else None
        )
        sort = (
            SortSpec(by=plan.metric, direction=cast(Literal["asc", "desc"], requested_direction))
            if requested_direction
            else plan.sort
        )

        return plan.model_copy(
            update={
                "operation": operation,
                "entity": entity,
                "group_by": group_by,
                "filters": filters,
                "minimum_sample": minimum_sample,
                "minimum_sample_explicit": bool(explicit_minimum),
                "sort": sort,
                "unsupported_reason": unsupported_reason,
            }
        )

    def _planner_prompt(self, question: str) -> str:
        schema = CricketQueryPlan.model_json_schema()
        return (
            "You are CricAtlas's semantic planner for ODI cricket analytics.\n"
            "Return strict JSON only. Do not explain. Do not write SQL.\n"
            "The LLM understands language; the backend enforces statistical correctness.\n"
            "Choose one operation and fixed metric/dimension IDs from the ontology.\n\n"
            f"Ontology: {json.dumps(ontology_context(), sort_keys=True)}\n\n"
            f"JSON schema: {json.dumps(schema, sort_keys=True)}\n\n"
            "Rules:\n"
            "- bowling type/style questions group_by bowling_style, not bowler.\n"
            "- length questions group/filter length.\n"
            "- shot questions group/filter shot_type.\n"
            "- scoring zone questions group/filter field_zone.\n"
            "- fastest scoring means batting_strike_rate unless the user explicitly asks runs.\n"
            "- hardest to bowl dots to means batter dot_ball_percentage sorted ascending.\n"
            "- For line, length, or bowling_style breakdowns, keep the requested dimension in group_by and the named player in the correct batter or bowler filter.\n"
            "- Named-batter scoring or struggle questions use batter-owned metrics; passive dismissal wording keeps the named player as the batter being dismissed.\n"
            "- Named-bowler dot-ball, wicket, economy, and false-shot-per-over questions use bowler-owned metrics and retain the player in the bowler filter.\n"
            "- Count wording uses count metrics; percentage/rate wording uses its stated denominator. False shots per over is false_shots_per_over.\n"
            "- Preserve exact pace, spin, left-arm pace, left-arm spin, wrist-spin, finger-spin, leg-spin, and off-spin filters without broadening a subtype.\n"
            "- Trend, change, improvement, decline, over-time, and year-by-year questions use aggregate grouped by year, sorted by year ascending, with limit 50.\n"
            "- Trend plans retain every requested player role, phase, style, venue, opposition, and since/after-year filter. Use the metric's default minimum sample for each year.\n"
            "- 'More destructive' or unqualified batter improvement means batting_strike_rate unless another metric is explicit.\n"
            "- For player_compare, preserve every named player and every supported phase, venue, opposition, and bowling_style filter.\n"
            "- For player_compare, infer one shared role from the wording and requested metrics: entity batter for batting metrics, or entity bowler for bowling metrics.\n"
            "- Every comparison_metrics entry must belong to that shared entity role; never mix batter-owned and bowler-owned metrics.\n"
            "- An unqualified batter comparison uses batting_strike_rate, runs_scored, batting_average, batter_dot_ball_percentage, and boundary_percentage.\n"
            "- An unqualified bowler comparison uses economy_rate, bowling_average, bowling_strike_rate, wickets_taken, bowler_dot_ball_percentage, and boundary_percentage.\n"
            "- If the question materially mixes player roles or does not establish one shared comparison role, set unsupported_reason and explain the ambiguity.\n"
            "- If unsupported, set unsupported_reason and choose the closest operation.\n\n"
            "- Toss questions use operation match_fact and fact_type toss; never use winner for a toss.\n"
            f"User question: {question}"
        )

    def _fallback_plan(self, question: str) -> CricketQueryPlan:
        from backend.app.cricket_analytics.match_state_filters import (
            strip_match_state_phrases,
        )

        # Predicate thresholds are compiled by _infer_filters, not reread here.
        lowered = strip_match_state_phrases(question)
        operation = self._infer_operation(lowered)
        metric = self._infer_metric(lowered)
        entity = self._infer_entity(lowered, metric)
        group_by = self._infer_group_by(lowered, entity)
        filters = self._infer_filters(question, lowered, metric)
        compare_players = self._extract_players(question)
        unsupported_reason = self._unsupported_factual_reason(lowered)
        ordered_players = sorted(
            compare_players,
            key=lambda player: lowered.find(player.lower()),
        )
        named_matchup = self._named_batter_bowler_matchup(lowered, ordered_players) if operation != "player_compare" else None
        if named_matchup:
            batter, bowler = named_matchup
            operation = "matchup"
            entity = "matchup"
            metric = "batting_strike_rate"
            group_by = []
            filters = {
                **{key: value for key, value in filters.items() if key not in {"batter", "bowler"}},
                "batter": batter,
                "bowler": bowler,
            }
        if (
            operation == "aggregate"
            and " against " in lowered
            and len(ordered_players) >= 2
            and "batting" in lowered
        ):
            operation = "matchup"
            entity = "batter"
            group_by = ["batter", "bowler"]
            filters.pop("batter", None)
            filters.pop("bowler", None)
            filters["batter"] = ordered_players[0]
            filters["bowler"] = ordered_players[1]
        if operation == "player_compare":
            filters.pop("batter", None)
            filters.pop("bowler", None)
            if self._comparison_looks_bowling(compare_players, lowered, metric):
                entity = "bowler"
                if metric in {"runs_scored", "batting_strike_rate"}:
                    metric = "economy_rate"
            elif self._comparison_looks_batting(compare_players, lowered, metric):
                entity = "batter"
            group_by = [entity]
            filters["compare_players"] = compare_players
            comparison_metrics = self._infer_comparison_metrics(lowered, metric, entity)
            if comparison_metrics:
                filters["comparison_metrics"] = comparison_metrics
                metric = comparison_metrics[0]
            if (
                "phase-wise" in lowered
                or "phase wise" in lowered
                or all(token in lowered for token in ("powerplay", "middle overs", "death overs"))
            ):
                filters["comparison_view"] = "phase"
                filters.pop("phase", None)
            elif "team-wise" in lowered or "team wise" in lowered or "by opposition" in lowered:
                filters["comparison_view"] = "opposition"
            if not unsupported_reason and len(compare_players) < 2:
                unsupported_reason = "Player comparison requires at least two named players."
            explicit_shared_role = bool(re.search(r"\b(?:batting|bowling)\b", lowered)) and all(
                self.player_roles.supports(player, cast(Role, entity)) for player in compare_players
            )
            if not unsupported_reason and self._comparison_has_mixed_roles(compare_players) and not explicit_shared_role:
                unsupported_reason = "Mixed batter-versus-bowler player comparisons are not supported in Semantic V2."
        if operation == "match_fact":
            entity = "team"
            metric = "runs_scored"
            group_by = ["team"]
            filters.update(self._infer_match_fact_filters(lowered))
        requested_limit = self._infer_limit(lowered)
        requested_minimum_sample = self._infer_minimum_sample(lowered, metric)
        split_by, compare_values = self._infer_split(lowered, filters)
        event, window = self._infer_event(lowered, filters)
        default_sort: str = METRICS[metric].default_sort if metric in METRICS else "desc"
        if (
            metric == "runs_scored"
            and "which length" in lowered
            and any(token in lowered for token in ("best", "effective", "against"))
        ):
            entity = "batter"
            metric = "batting_strike_rate"
            default_sort = "asc"
        if "worst" in lowered and metric == "bowling_average":
            default_sort = "desc"
        if any(token in lowered for token in ("fewest", "lowest", "least")) and metric in {
            "boundary_percentage",
            "economy_rate",
            "dot_ball_percentage",
            "false_shot_percentage",
        }:
            default_sort = "asc"
        if (
            any(token in lowered for token in ("struggle", "struggles", "weakness", "vulnerable"))
            and not any(token in lowered for token in ("dominates", "better against", "difference", "compare"))
            and metric in {
            "batting_strike_rate",
            "batting_average",
            "control_percentage",
            }
        ):
            default_sort = "asc"

        if "hardest to bowl dot balls to" in lowered:
            entity = "batter"
            metric = "dot_ball_percentage"
            default_sort = "asc"
            if "batter" not in group_by:
                group_by = ["batter"]
        requested_direction = (
            requested_sort_direction(
                lowered,
                metric,
                entity,
                group_by=group_by,
                filters=filters,
            )
            if operation == "aggregate"
            else None
        )
        if requested_direction:
            default_sort = requested_direction
        if operation == "matchup":
            entity, metric, group_by, filters, default_sort = self._refine_matchup_plan(
                lowered,
                entity,
                metric,
                group_by,
                filters,
                default_sort,
            )
        if (
            operation == "aggregate"
            and "bowler" in filters
            and "batter" not in filters
            and metric in {
                "dot_ball_percentage",
                "bowler_dot_ball_percentage",
                "economy_rate",
                "wickets_taken",
                "wickets",
                "yorker_percentage",
                "yorker_count",
                "false_shots_per_over",
            }
        ):
            entity = "bowler"
            if group_by == ["batter"]:
                group_by = ["bowler"]
        if (
            operation == "aggregate"
            and (not group_by or group_by == [entity])
            and self._is_direct_player_metric_question(lowered, filters)
        ):
            if "batter" in filters and "bowler" not in filters:
                entity = "batter"
                group_by = ["batter"]
            elif "bowler" in filters and "batter" not in filters:
                entity = "bowler"
                group_by = ["bowler"]

        if not group_by and operation == "aggregate":
            group_by = [entity] if entity in {"batter", "bowler", "team"} else []

        minimum_sample = requested_minimum_sample or (MinimumSampleSpec(**METRICS[metric].minimum_sample.as_dict()) if metric in METRICS else None)
        return CricketQueryPlan(
            operation=cast(OperationType, operation),
            entity=entity,
            metric=metric,
            group_by=group_by,
            filters=filters,
            split_by=split_by,
            compare_values=compare_values,
            event=event,
            window=window,
            sort=SortSpec(by=metric, direction=cast(Literal["asc", "desc"], default_sort)),
            limit=requested_limit,
            minimum_sample=minimum_sample,
            minimum_sample_explicit=requested_minimum_sample is not None,
            question_subject=self._question_subject(lowered),
            explanation_intent="deterministic semantic fallback",
            confidence=0.55,
            unsupported_reason=unsupported_reason,
        )

    @staticmethod
    def _infer_split(lowered: str, filters: dict[str, object]) -> tuple[str | None, list[str] | None]:
        if (
            "powerplay" in lowered
            and ("death" in lowered or "death-over" in lowered)
            and "middle overs" not in lowered
        ):
            filters.pop("phase", None)
            return "phase", ["powerplay", "death"]
        if _mentions_both_hands(lowered):
            filters.pop("batter_hand", None)
            return "batter_hand", ["LHB", "RHB"]
        if "wrist spin" in lowered and "finger spin" in lowered:
            filters.pop("bowling_style", None)
            return "bowling_style_group", ["wrist_spin", "finger_spin"]
        if "pace" in lowered and "spin" in lowered and ("compare" in lowered or "versus" in lowered or "vs" in lowered):
            return "bowling_style_group", ["pace", "spin"]
        if "after facing 20 balls" in lowered or "after 20 balls" in lowered:
            return "balls_faced_window", ["first_20_balls", "after_20_balls"]
        if (
            "between overs" in lowered
            and "over_range" in filters
            and re.search(
                r"\b(?:accelerat\w*|compare|difference|gap|chang\w*|improv\w*|"
                r"increas\w*|decreas\w*|better|faster|slower)\b",
                lowered,
            )
        ):
            return "over_range", ["requested_over_range"]
        return None, None

    @staticmethod
    def _infer_event(lowered: str, filters: dict[str, object]) -> tuple[str | None, dict[str, object] | None]:
        if "milestone" in lowered:
            return "batter_reaches_milestone", {"balls_after": 12}
        if "after a wicket" in lowered or "wicket falls" in lowered:
            return "wicket_falls", {"next_n_balls": 6}
        if "after the powerplay" in lowered:
            filters.pop("phase", None)
            return "after_powerplay", {"overs_after": 5}
        if "after early wickets" in lowered or "losing early wickets" in lowered or "lost early wickets" in lowered:
            return "early_wickets", {"overs_after": 10}
        return None, None

    @staticmethod
    def _infer_limit(lowered: str) -> int:
        return requested_limit_from_wording(lowered) or 10

    @staticmethod
    def _infer_minimum_sample(lowered: str, metric: str) -> MinimumSampleSpec | None:
        return requested_minimum_sample(lowered, metric)

    @staticmethod
    def _infer_operation(lowered: str) -> str:
        if TOSS_PATTERN.search(lowered):
            return "match_fact"
        if (
            ("world cup" in lowered or "final" in lowered or "match" in lowered)
            and any(token in lowered for token in ("total", "score", "won", "winner", "win"))
            and "player of the match" not in lowered
        ):
            return "match_fact"
        if any(token in lowered for token in ("should bowl", "optimal", "plan against", "field placement", "defending", "held back", "introduce spin", "introduced early", "targeted", "tactics")):
            return "tactical_recommendation"
        if any(token in lowered for token in ("predict", "predicts", "factor", "factors", "outcome", "victories", "successful chases", "wins most")):
            return "predictive_analysis"
        if any(token in lowered for token in ("immediately after", "after a wicket", "milestone", "after the powerplay", "after early wickets", "losing early wickets", "lost early wickets", "after a timeout", "after timeout")):
            return "event_window"
        if (
            (
                "powerplay" in lowered
                and ("death" in lowered or "death-over" in lowered)
                and "middle overs" not in lowered
            )
            or _mentions_both_hands(lowered)
            or ("wrist spin" in lowered and "finger spin" in lowered)
            or "after facing 20 balls" in lowered
            or "after 20 balls" in lowered
        ):
            return "split_compare"
        if lowered.startswith("compare ") or " compare " in lowered or "who has the better" in lowered or "who scores faster" in lowered:
            return "player_compare"
        if any(token in lowered for token in ("concentrated", "concentration", "entropy", "spread", "variation", "changes most", "changes the most", "distribution", "varies")):
            return "distribution_analysis"
        if "matchup" in lowered or "batter-bowler" in lowered or "finishers" in lowered:
            return "matchup"
        if (
            ("which bowler" in lowered and ("dismissed" in lowered or "dismisses" in lowered or "controls" in lowered))
            or (lowered.startswith("who ") and ("dismissed" in lowered or "dismisses" in lowered))
            or "against wrist spin" in lowered
            or "against left-arm pace" in lowered
            or "against left arm pace" in lowered
            or "dominates left-arm pace" in lowered
            or "dominates left arm pace" in lowered
        ):
            return "matchup"
        if any(token in lowered for token in ("difference", "compare", "better against", "left-handers than right-handers", "wrist spin", "finger spin", "after 20 balls", "after facing 20 balls", "accelerates")):
            return "split_compare"
        return "aggregate"

    @staticmethod
    def _infer_metric(lowered: str) -> str:
        requested_metric = requested_metric_from_wording(lowered)
        if requested_metric:
            return requested_metric
        if "bowling strike rate" in lowered:
            return "bowling_strike_rate"
        if "average" in lowered or re.search(r"\bavg\b", lowered):
            return "bowling_average" if "bowler" in lowered or "bowling" in lowered else "batting_average"
        if "dismissal count" in lowered or "dismissals" in lowered:
            return "dismissals"
        if "overs bowled" in lowered or "bowled the most overs" in lowered or "most overs" in lowered:
            return "overs_bowled"
        if "how many dot balls" in lowered or "dot ball count" in lowered:
            return (
                "bowler_dot_balls"
                if any(token in lowered for token in ("bowl", "bowler", "bowled", "bowls"))
                else "dot_balls"
            )
        if "legal balls" in lowered and "minimum" not in lowered:
            return "legal_balls"
        if "balls has" in lowered or "balls did" in lowered or "how many balls" in lowered:
            return "balls_faced"
        if "bowl most" in lowered or "bowls most" in lowered or "bowled most" in lowered or "bowl most often" in lowered or "bowls most often" in lowered:
            return "legal_balls"
        if "length changes" in lowered or "length changes the most" in lowered or "length changes most" in lowered or "varies line" in lowered:
            return "balls_faced"
        if "after a wicket" in lowered and ("effective" in lowered or "bowler" in lowered):
            return "economy_rate"
        if ("after early wickets" in lowered or "losing early wickets" in lowered or "lost early wickets" in lowered) and ("fastest" in lowered or "scores" in lowered or "recovers" in lowered or "recovers best" in lowered):
            return "batting_strike_rate"
        if "milestone" in lowered or "vulnerable" in lowered:
            return "wickets"
        if "left-handers than right-handers" in lowered:
            return "economy_rate"
        if "death-over economy" in lowered or "death over economy" in lowered:
            return "economy_rate"
        if "accelerates" in lowered or "accelerate" in lowered:
            return "run_rate"
        if "wrist spin" in lowered or "finger spin" in lowered or "leg spin matchups" in lowered:
            return "batting_strike_rate"
        if "one-sided" in lowered and "matchup" in lowered:
            return "batting_strike_rate"
        if "controls" in lowered and "which bowler" in lowered:
            return "dot_ball_percentage"
        if "field placement" in lowered:
            return "runs_scored"
        if "finishers" in lowered:
            return "wickets"
        if "bowling factor" in lowered and "wins" in lowered:
            return "wickets"
        if "false shots per over" in lowered or "false-shot per over" in lowered or "false shots/over" in lowered:
            return "false_shots_per_over"
        if "economy" in lowered or "economical" in lowered:
            return "economy_rate"
        if "wicket opportunity" in lowered:
            return "wicket_opportunity_rate"
        if "yorker percentage" in lowered or "percentage of yorkers" in lowered:
            return "yorker_percentage"
        if "how many yorkers" in lowered or "yorker count" in lowered:
            return "yorker_count"
        if "yorker" in lowered:
            return "yorker_percentage"
        if "false shot" in lowered or "false-shot" in lowered:
            return "false_shot_percentage"
        if "dot ball" in lowered or "dot balls" in lowered or "dot-ball" in lowered or "dot-balls" in lowered or "dots" in lowered:
            return "dot_ball_percentage"
        if "boundaries per 100" in lowered or "boundary rate" in lowered:
            return "boundary_percentage"
        if "boundary" in lowered:
            return "boundary_percentage"
        if "control" in lowered:
            return "control_percentage"
        if "most balls" in lowered or "balls faced" in lowered or "faced the most balls" in lowered:
            return "balls_faced"
        if any(
            token in lowered
            for token in (
                "fastest",
                "strike rate",
                "scoring rate",
                "score rate",
                "how quickly",
                "sr ",
                " sr",
                "score fastest",
                "scores fastest",
                "dominates",
                "destructive",
                "struggle",
                "struggles",
                "improves",
                "improved",
                "vulnerable",
                "effective",
                "optimal bowling plan",
                "introduce spin",
                "introduced early",
            )
        ):
            return "batting_strike_rate"
        if "defending" in lowered or "held back" in lowered:
            return "economy_rate"
        if any(token in lowered for token in ("dismiss", "dismissed", "dismisses", "wicket", "wickets")):
            return "wickets"
        if "runs" in lowered or "score most" in lowered or "scores most" in lowered:
            return "runs_scored"
        return "runs_scored"

    @staticmethod
    def _infer_entity(lowered: str, metric: str) -> str:
        if SemanticQueryPlanner._asks_for_bowling_perspective(lowered):
            return "bowler"
        if "which batter" in lowered or "as a batter" in lowered:
            return "batter"
        if "which bowler" in lowered or "as a bowler" in lowered:
            return "bowler"
        metric_owner = METRICS[metric].owner if metric in METRICS else None
        if ("team" in lowered or "teams" in lowered) and metric == "wickets":
            return "team"
        if metric_owner == "bowler":
            return "bowler"
        if "phase of an innings" in lowered:
            return "innings"
        if "team" in lowered or "teams" in lowered:
            return "team"
        if any(token in lowered for token in ("victories", "successful chases", "predicts", "predict ", "factor", "wins most", "defeat")):
            return "team"
        if "matchup" in lowered:
            return "matchup"
        if metric_owner == "batter":
            return "batter"
        if "which length" in lowered or "which line" in lowered:
            return "bowler"
        if "who should bowl" in lowered or "should bowl" in lowered or "which bowler" in lowered or "bowler" in lowered or metric in {"economy_rate", "yorker_percentage", "wickets_per_over", "wicket_opportunity_rate", "false_shots_per_over"}:
            return "bowler"
        if "which batter" in lowered or "batter" in lowered or metric in {"batting_strike_rate", "runs_scored", "balls_faced"}:
            return "batter"
        if metric in {"wickets", "wickets_taken", "economy_rate", "bowling_strike_rate", "yorker_percentage", "yorker_count", "legal_balls", "overs_bowled", "false_shots_per_over", "bowler_dot_ball_percentage"}:
            return "bowler"
        return "batter"

    @staticmethod
    def _asks_for_bowling_perspective(lowered: str) -> bool:
        return any(token in lowered for token in ("concede", "concedes", "conceded"))

    @staticmethod
    def _is_direct_player_metric_question(lowered: str, filters: dict[str, object]) -> bool:
        if not (filters.get("batter") or filters.get("bowler")):
            return False
        if any(lowered.startswith(prefix) for prefix in ("which ", "who ")):
            return False
        explicit_breakdown_markers = (
            "against which",
            "which bowling",
            "which type",
            "which line",
            "which length",
            "what shot",
            "which shot",
            " by ",
            "group by",
            "breakdown",
            "split",
            "wise",
            "per ",
            " vs ",
            " versus ",
            "matchup",
        )
        return not any(marker in lowered for marker in explicit_breakdown_markers)

    @staticmethod
    def _infer_group_by(lowered: str, entity: str) -> list[str]:
        if any(token in lowered for token in ("bowling type", "bowling style", "type of bowling")):
            return ["bowling_style"]
        if "matchup" in lowered or "batter-bowler" in lowered:
            return ["matchup"]
        if (
            "line" in lowered
            and "length" in lowered
            and any(token in lowered for token in (" by ", "breakdown", "heatmap", "matrix", "wise", "across"))
        ):
            return ["line", "length"]
        if "length" in lowered:
            return ["length"]
        if "line" in lowered:
            return ["line"]
        if "shot" in lowered and "false shot" not in lowered and "false-shot" not in lowered:
            return ["shot_type"]
        if "scoring zone" in lowered or "field zone" in lowered or "wagon" in lowered:
            return ["field_zone"]
        if "phase" in lowered:
            return ["phase"]
        if any(token in lowered for token in ("by year", "year by year", "each year", "year-wise", "year wise")):
            return ["year"]
        if "which venue" in lowered or "which ground" in lowered or "by venue" in lowered:
            return ["venue"]
        if "batting team" in lowered or "which team" in lowered:
            return ["team"]
        if "which bowler" in lowered:
            return ["bowler"]
        if "which batter" in lowered:
            return ["batter"]
        return [entity] if entity in {"batter", "bowler", "team"} else []

    def _infer_filters(self, question: str, lowered: str, metric: str) -> dict[str, object]:
        filters: dict[str, object] = {}
        player = self._extract_player(question)
        if player:
            metric_owner = METRICS[metric].owner if metric in METRICS else ""
            if self._asks_for_bowling_perspective(lowered):
                filters["bowler"] = player
            elif ("which bowler" in lowered or lowered.startswith("who ")) and any(token in lowered for token in ("dismissed", "dismisses", "controls", "against")):
                filters["batter"] = player
            elif is_passive_dismissal_question(lowered):
                filters["batter"] = player
            elif ("which length" in lowered or "which line" in lowered) and any(token in lowered for token in ("dismiss", "against", "to ")):
                filters["batter"] = player
            elif metric_owner == "bowler":
                filters["bowler"] = player
            elif self._is_known_bowler(player) and any(token in lowered for token in ("dot ball", "dot-ball", "economy", "wicket", "yorker")):
                filters["bowler"] = player
            elif any(token in lowered for token in ("score", "scores", "scored", "batter", "batsman", "faced", "dismissed", "dismisses")):
                filters["batter"] = player
            elif any(token in lowered for token in ("bowler", "bowls", "bowled", "economy")):
                filters["bowler"] = player
            else:
                filters["batter"] = player
        year_matches = [int(match) for match in re.findall(r"\b(20\d{2})\b", lowered)]
        if year_matches:
            filters["years"] = year_matches
        if ("after " in lowered or "since " in lowered) and year_matches:
            filters["year_mode"] = "after"
        elif "before " in lowered and year_matches:
            filters["year_mode"] = "before"
        if "powerplay" in lowered or "power play" in lowered:
            filters["phase"] = "powerplay"
        elif "middle overs" in lowered:
            filters["phase"] = "middle"
        elif "death" in lowered or "final overs" in lowered or "final over" in lowered:
            filters["phase"] = "death"
        from backend.app.cricket_analytics.canonical_meaning import _over_range

        over_range = _over_range(lowered)
        if over_range:
            filters["over_range"] = over_range
        if "yorker" in lowered and metric not in {"yorker_percentage", "yorker_count"}:
            filters.setdefault("length", "YORKER")
        elif "short ball" in lowered or "short balls" in lowered or "short-ball" in lowered or "short-balls" in lowered:
            filters["length"] = "SHORT"
        elif "good length" in lowered or "good-length" in lowered:
            filters["length"] = "GOOD_LENGTH"
        elif "full ball" in lowered or "full balls" in lowered or "full-ball" in lowered or "full-balls" in lowered:
            filters["length"] = "FULL"
        bowling_style = requested_bowling_style(lowered)
        if bowling_style:
            filters["bowling_style"] = bowling_style
        if any(token in lowered for token in LEFT_HAND_TERMS):
            filters["batter_hand"] = "LHB"
        elif any(token in lowered for token in RIGHT_HAND_TERMS):
            filters["batter_hand"] = "RHB"
        opposition = self._extract_opposition(lowered)
        if opposition:
            filters["opposition"] = opposition
        venues = [] if "by venue" in lowered else self._extract_venues(lowered)
        if len(venues) > 1:
            filters["venues"] = venues
        elif venues:
            filters["venue"] = venues[0]
        for key, aliases in {
            "midwicket": ("mid wicket", "mid-wicket", "midwicket", "cow corner"),
            "cover": ("cover", "covers"),
            "point": ("point",),
            "third_man": ("third man", "third-man"),
            "fine_leg": ("fine leg", "fine-leg"),
            "square_leg": ("square leg", "square-leg"),
            "long_on": ("long on", "long-on"),
            "long_off": ("long off", "long-off"),
        }.items():
            if any(re.search(rf"\b{re.escape(alias)}\b", lowered) for alias in aliases):
                filters["field_zone"] = key
        from backend.app.cricket_analytics.match_state_filters import (
            registered_predicates,
        )

        filters.update(registered_predicates(question))
        from backend.app.cricket_analytics.match_result_conditions import (
            requested_result_filters,
        )

        # A stated chase/result condition is compiled from its registered
        # wording, never dropped by the legacy planner.
        filters.update(requested_result_filters(question))
        return filters

    def _extract_opposition(self, lowered: str) -> str | None:
        team_aliases = {
            "afg": "Afghanistan",
            "aus": "Australia",
            "aussies": "Australia",
            "ban": "Bangladesh",
            "bangla": "Bangladesh",
            "eng": "England",
            "ind": "India",
            "kiwis": "New Zealand",
            "nz": "New Zealand",
            "pak": "Pakistan",
            "proteas": "South Africa",
            "sa": "South Africa",
            "sl": "Sri Lanka",
            "sri lanka": "Sri Lanka",
            "wi": "West Indies",
        }
        for alias, team in team_aliases.items():
            if (
                f"against {alias}" in lowered
                or f"against the {alias}" in lowered
                or f"versus {alias}" in lowered
                or f"versus the {alias}" in lowered
                or f"vs {alias}" in lowered
                or f"v {alias}" in lowered
            ):
                return team
        teams = self.available_teams or [
            "Australia",
            "India",
            "England",
            "South Africa",
            "New Zealand",
            "Pakistan",
            "Sri Lanka",
            "Bangladesh",
            "West Indies",
            "Afghanistan",
        ]
        for team in teams:
            team_lower = team.lower()
            if f"against {team_lower}" in lowered or f"versus {team_lower}" in lowered or f"vs {team_lower}" in lowered:
                return team
        return None

    def _extract_venue(self, lowered: str) -> str | None:
        venues = self._extract_venues(lowered)
        return venues[0] if venues else None

    def _extract_venues(self, lowered: str) -> list[str]:
        aliases = venue_alias_matches(lowered, self.available_venues)
        if aliases:
            return aliases
        return [venue for venue in self.available_venues if venue.lower() in lowered]

    def _comparison_looks_bowling(self, players: list[str], lowered: str, metric: str) -> bool:
        return (
            metric in {"economy_rate", "bowling_strike_rate", "wickets_taken", "wickets_per_over", "bowler_dot_ball_percentage"}
            or any(token in lowered for token in ("economy", "wicket rate", "dot-ball percentage"))
            or (bool(players) and all(self.player_roles.primary_role(player) == "bowler" for player in players))
        )

    @staticmethod
    def _comparison_looks_batting(players: list[str], lowered: str, metric: str) -> bool:
        return metric in {"runs_scored", "batting_strike_rate", "batter_dot_ball_percentage", "boundary_percentage"} or any(
            token in lowered for token in ("batting strike rate", "scores faster", "against spin", "short balls")
        )

    def _comparison_has_mixed_roles(self, players: list[str]) -> bool:
        roles = {self.player_roles.primary_role(player) for player in players}
        return "batter" in roles and "bowler" in roles

    def _is_known_bowler(self, player: str) -> bool:
        return self.player_roles.primary_role(player) == "bowler"

    def _named_batter_bowler_matchup(
        self,
        lowered: str,
        ordered_players: list[str],
    ) -> tuple[str, str] | None:
        has_matchup_wording = bool(
            re.search(r"\b(?:vs\.?|versus|against|head[- ]to[- ]head)\b", lowered)
        )
        if not has_matchup_wording or len(ordered_players) != 2:
            return None

        return self.player_roles.default_pair(*ordered_players)

    @staticmethod
    def _unsupported_factual_reason(lowered: str) -> str | None:
        if "most catches" in lowered or "catch" in lowered or "catches" in lowered:
            return "Data limitation: fielding catcher records are missing from the available ODI ball-by-ball data."
        if "player of the match" in lowered:
            return "Data limitation: player-of-the-match award metadata is missing from the available ODI data."
        if "which team" in lowered and ("economy" in lowered or "against " in lowered or "versus " in lowered or " vs " in lowered):
            return "Team-level opposition or bowling-economy questions need explicit tested team semantics before Semantic V2 can answer them."
        if "opposition-wise" in lowered or "opponent wise" in lowered:
            return "Opposition-wise splits are understood, but Semantic V2 does not have a tested opposition capability yet."
        if "record against" in lowered:
            return "Head-to-head opposition records are not implemented in Semantic V2 yet."
        return None

    def _infer_match_fact_filters(self, lowered: str) -> dict[str, object]:
        filters: dict[str, object] = {}
        year_match = re.search(r"\b(20\d{2})\b", lowered)
        year = int(year_match.group(1)) if year_match else None
        if "world cup" in lowered and year is not None:
            competition = WORLD_CUP_COMPETITIONS_BY_YEAR.get(year)
            if competition:
                filters["competition"] = competition
        if re.search(r"(?<!semi-)(?<!semi )(?<!quarter-)(?<!quarter )\bfinal\b", lowered):
            filters["match_stage"] = "final"
        if TOSS_PATTERN.search(lowered):
            filters["fact_type"] = "toss"
        elif any(token in lowered for token in ("won", "winner", " win")):
            filters["fact_type"] = "winner"
        elif any(token in lowered for token in ("total", "score")):
            filters["fact_type"] = "team_total"
        team = self._extract_team_mention(lowered)
        if team:
            filters["team"] = team
        return filters

    def _extract_team_mention(self, lowered: str) -> str | None:
        aliases = {
            "afghanistan": "Afghanistan",
            "australia": "Australia",
            "aussies": "Australia",
            "bangladesh": "Bangladesh",
            "england": "England",
            "india": "India",
            "new zealand": "New Zealand",
            "pakistan": "Pakistan",
            "south africa": "South Africa",
            "sri lanka": "Sri Lanka",
            "west indies": "West Indies",
        }
        teams = self.available_teams or list(aliases.values())
        for team in teams:
            if re.search(rf"\b{re.escape(team.lower())}\b", lowered):
                return team
        for alias, team in aliases.items():
            if re.search(rf"\b{re.escape(alias)}\b", lowered):
                return team
        return None

    @staticmethod
    def _refine_matchup_plan(
        lowered: str,
        entity: str,
        metric: str,
        group_by: list[str],
        filters: dict[str, object],
        default_sort: str,
    ) -> tuple[str, str, list[str], dict[str, object], str]:
        is_pair_matchup = "matchup" in lowered or "batter-bowler" in lowered
        if "one-sided" in lowered and "matchup" in lowered:
            return "matchup", "batting_strike_rate", ["matchup"], filters, "desc"
        if is_pair_matchup:
            entity = "matchup"
            group_by = ["matchup"]
        if "which bowler" in lowered and not is_pair_matchup:
            entity = "bowler"
            group_by = ["bowler"]
        if "which batter" in lowered and not is_pair_matchup:
            entity = "batter"
            group_by = ["batter"]
        if "highest false-shot percentage" in lowered or "highest false shot percentage" in lowered:
            metric = "false_shot_percentage"
            default_sort = "desc"
        elif "controls" in lowered:
            metric = "dot_ball_percentage"
            default_sort = "desc"
        elif "dismissed" in lowered or "dismisses" in lowered or "most wickets" in lowered or "successful" in lowered:
            metric = "wickets"
            default_sort = "desc"
        elif "perform" in lowered or "dominates" in lowered:
            metric = "batting_strike_rate"
            default_sort = "desc"
        if "finishers" in lowered:
            entity = "bowler"
            group_by = ["bowler"]
            filters.setdefault("phase", "death")
            metric = "wickets"
            default_sort = "desc"
        return entity, metric, group_by, filters, default_sort

    def _extract_player(self, question: str) -> str | None:
        normalized_question = normalize_name(re.sub(r"['’]s\b", "", question))
        normalized_question = f" {' '.join(normalized_question.split())} "
        for player in self.available_players:
            if f" {normalize_name(player)} " in normalized_question:
                return player
        for alias, canonical in ALIASES.items():
            if f" {normalize_name(alias)} " in normalized_question:
                result = resolve_player_name(canonical, self.available_players)
                if result.canonical_name:
                    return result.canonical_name
        for ngram in re.findall(r"(?:[A-Z][a-z]+|[A-Z]{2,})(?:\s+(?:[A-Z][a-z]+|[A-Z]{2,})){0,3}", question):
            result = resolve_player_name(ngram, self.available_players)
            if result.canonical_name:
                return result.canonical_name
        return None

    def _extract_players(self, question: str) -> list[str]:
        normalized_question = normalize_name(re.sub(r"['’]s\b", "", question))
        normalized_question = f" {' '.join(normalized_question.split())} "
        found: list[str] = []
        for player in self.available_players:
            if f" {normalize_name(player)} " in normalized_question and player not in found:
                found.append(player)
        for alias, canonical in ALIASES.items():
            if f" {normalize_name(alias)} " in normalized_question:
                result = resolve_player_name(canonical, self.available_players)
                player = result.canonical_name or canonical
                if player not in found:
                    found.append(player)
        for ngram in re.findall(r"(?:[A-Z][a-z]+|[A-Z]{2,})(?:\s+(?:[A-Z][a-z]+|[A-Z]{2,})){0,3}", question):
            result = resolve_player_name(ngram, self.available_players)
            if result.canonical_name and result.canonical_name not in found:
                found.append(result.canonical_name)
        return found

    @staticmethod
    def _infer_comparison_metrics(lowered: str, primary_metric: str, entity: str) -> list[str]:
        metrics: list[str] = []
        if "run count" in lowered:
            metrics.append("runs_scored")
        if "wicket rate" in lowered or "wickets per over" in lowered:
            metrics.append("wickets_per_over")
        if "wickets taken" in lowered:
            metrics.append("wickets_taken")
        if "dot-ball percentage" in lowered or "dot ball percentage" in lowered or "dot percentage" in lowered:
            metrics.append("bowler_dot_ball_percentage" if entity == "bowler" else "batter_dot_ball_percentage")
        if "boundary percentage" in lowered:
            metrics.append("boundary_percentage")
        if "economy" in lowered:
            metrics.append("economy_rate")
        if "average" in lowered or re.search(r"\bavg\b", lowered):
            metrics.append("bowling_average" if entity == "bowler" else "batting_average")
        if "bowling strike rate" in lowered:
            metrics.append("bowling_strike_rate")
        elif "batting strike rate" in lowered or "strike rate" in lowered or "scores faster" in lowered:
            metrics.append("batting_strike_rate")
        if not metrics:
            metrics.extend(
                ["economy_rate", "bowling_average", "bowling_strike_rate", "wickets_taken", "bowler_dot_ball_percentage", "boundary_percentage"]
                if entity == "bowler"
                else ["batting_strike_rate", "runs_scored", "batting_average", "batter_dot_ball_percentage", "boundary_percentage"]
            )
        deduped: list[str] = []
        for metric in metrics:
            if metric not in deduped:
                deduped.append(metric)
        return deduped

    @staticmethod
    def _comparison_has_explicit_metric_request(lowered: str) -> bool:
        return bool(re.search(r"\b(?:runs?|wickets?|boundaries)\b", lowered)) or any(
            token in lowered
            for token in (
                "average",
                "avg",
                "boundary percentage",
                "dot-ball percentage",
                "dot ball percentage",
                "dot percentage",
                "economy",
                "runs scored",
                "scores faster",
                "strike rate",
                "wicket rate",
                "wickets per over",
                "wickets taken",
            )
        )

    @staticmethod
    def _question_subject(lowered: str) -> str | None:
        if any(token in lowered for token in ("struggle", "struggles", "weakness", "vulnerable")):
            return "weakness_check"
        if "one-sided" in lowered and "matchup" in lowered:
            return "one_sided_matchup"
        if "which bowler" in lowered:
            return "bowler"
        if "which batter" in lowered:
            return "batter"
        if "which length" in lowered:
            return "length"
        if "which shot" in lowered or "what shot" in lowered:
            return "shot_type"
        return None

    @staticmethod
    def _needs_complex_model(question: str) -> bool:
        lowered = question.lower()
        return (
            len(question) > 140
            or any(token in lowered for token in ("tactical", "optimal", "predict", "factor", "explain why"))
        )

    @staticmethod
    def _parse_json_object(text: str) -> dict[str, Any] | None:
        try:
            parsed = json.loads(text.strip())
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None
