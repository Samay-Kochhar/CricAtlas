from __future__ import annotations

from functools import lru_cache
import os
from pathlib import Path

from backend.app.api.routes.multiformat import get_multiformat_service
from backend.app.config import AppConfig
from backend.app.db.repository import AnalyticsRepository
from backend.app.domain.metric_models import QueryClass
from backend.app.multiformat.chat import MultiFormatChat, UnavailableMultiFormatChat
from backend.app.cricket_analytics.semantic_service import SemanticAnalyticsService
from backend.app.services.analytics_service import AnalyticsService
from backend.app.services.answer_composer import AnswerComposer
from backend.app.services.chat_service import ChatService
from backend.app.services.follow_up_suggester import suggest_follow_ups
from backend.app.services.gemini_client import GeminiClient
from backend.app.services.grounded_context import GroundedContextService
from backend.app.services.metric_catalog import MetricCatalog
from backend.app.services.query_interpreter import QueryInterpreter
from backend.app.services.workbench_service import WorkbenchService


@lru_cache
def get_services():
    config = AppConfig.from_env()
    repository = AnalyticsRepository(config.duckdb_path)
    metric_catalog = MetricCatalog()
    analytics_service = AnalyticsService(
        repository=repository, metric_catalog=metric_catalog
    )
    gemini_client = GeminiClient(
        api_key=config.gemini_api_key,
        default_model=config.gemini_pro_model,
        complex_model=config.gemini_pro_model,
        approved_model=config.gemini_pro_model,
    )
    query_interpreter = QueryInterpreter(
        repository=repository,
        gemini_client=gemini_client,
        fallback_router=analytics_service.router,
    )
    grounded_context = GroundedContextService(gemini_client)
    answer_composer = AnswerComposer()
    semantic_service = SemanticAnalyticsService(
        repository=repository,
        gemini_client=gemini_client,
        app_env=config.app_env,
        allow_dev_fallback=config.semantic_v2_dev_fallback,
    )

    def query_handler(question: str, conversation_state=None):
        if config.use_semantic_analytics_v2:
            semantic_response = semantic_service.answer_question(
                question,
                conversation_state=conversation_state,
            )
            grounded_notes, grounded_citations = grounded_context.gather(
                question, semantic_response
            )
            query_class = QueryClass(semantic_response.interpretation.query_class)
            follow_ups = suggest_follow_ups(query_class)
            return answer_composer.compose(
                semantic_response, grounded_notes, grounded_citations, follow_ups
            )

        return legacy_query_handler(question)

    def legacy_query_handler(question: str):
        response = analytics_service.answer_question(question)
        if response.status.value == "unsupported" and not response.clarification_question:
            interpreted = query_interpreter.interpret(question)
            if interpreted.used_ai:
                response = analytics_service.answer_route(question, interpreted.route)
        grounded_notes, grounded_citations = grounded_context.gather(question, response)
        query_class = QueryClass(response.interpretation.query_class)
        follow_ups = suggest_follow_ups(query_class)
        return answer_composer.compose(
            response, grounded_notes, grounded_citations, follow_ups
        )

    def matchup_handler(**filters):
        return semantic_service.answer_matchup_page(**filters)

    multiformat_service = get_multiformat_service()
    multiformat_chat = (
        MultiFormatChat(multiformat_service)
        if multiformat_service.db_path.exists()
        else UnavailableMultiFormatChat()
    )
    if isinstance(multiformat_chat, MultiFormatChat) and config.multiformat_planner_enabled:
        from backend.app.multiformat.model_planner import GeminiPlanner

        multiformat_chat.fallback_reader = GeminiPlanner(
            gemini_client,
            config.gemini_pro_model,
            multiformat_chat.planner,
            multiformat_service.db_path.parent / "planner_cache",
            offline=os.getenv("MULTIFORMAT_PLANNER_OFFLINE", "false").lower() == "true",
        )
    if multiformat_chat is not None:
        from backend.app.multiformat.investigation import UnansweredBacklog

        multiformat_chat.backlog = UnansweredBacklog(
            Path(os.getenv("UNANSWERED_BACKLOG_PATH", str(multiformat_service.db_path.parent / "unanswered_questions.jsonl")))
        )
        investigation_offline = os.getenv("MULTIFORMAT_INVESTIGATION_OFFLINE", "false").lower() == "true"
        if (
            isinstance(multiformat_chat, MultiFormatChat)
            and config.multiformat_investigation_enabled
            and (gemini_client.is_configured() or investigation_offline)
        ):
            from backend.app.multiformat.investigation import GeminiToolModel, Investigator, ReadOnlyDatabase
            from backend.app.multiformat.investigation_knowledge import build_knowledge_pack

            multiformat_chat.investigator = Investigator(
                GeminiToolModel(
                    config.gemini_api_key,
                    config.gemini_pro_model,
                    multiformat_service.db_path.parent / "investigation_cache",
                    offline=investigation_offline,
                ),
                ReadOnlyDatabase(multiformat_service.db_path),
                lambda: build_knowledge_pack(multiformat_service.db_path),
                backlog=multiformat_chat.backlog,
            )
    chat_service = ChatService(
        repository=repository,
        query_handler=query_handler,
        gemini_client=gemini_client,
        multiformat=multiformat_chat,
        ask_for_format=os.getenv("CRICATLAS_ASK_FOR_FORMAT", "").lower() == "true",
    )
    workbench_service = WorkbenchService(
        repository=repository,
        query_handler=query_handler,
        profile_handler=legacy_query_handler,
    )

    return {
        "config": config,
        "repository": repository,
        "analytics_service": analytics_service,
        "query_interpreter": query_interpreter,
        "semantic_service": semantic_service,
        "query_handler": query_handler,
        "matchup_handler": matchup_handler,
        "chat_service": chat_service,
        "workbench_service": workbench_service,
    }
