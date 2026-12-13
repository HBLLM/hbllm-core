"""
HBLLM Serving Routes — modular API endpoint organization.

Modules:
  - health:          /health, /health/live, /health/ready, /metrics, /routing/stats
  - interventions:   /v1/interventions, /v1/interventions/delegations, /v1/interventions/stream, /v1/interventions/{id}/resolve
  - memory:          /v1/memory/*, /v1/sync/*, /v1/feedback, /v1/knowledge/*, /v1/rules
  - notifications:   /v1/notifications/*, /v1/autonomy/status
  - personalization: /v1/personalization/profile
  - chat:            /v1/chat, /v1/chat/stream, /v1/chat/ws (remains in api.py)
  - completions:     /v1/chat/completions (OpenAI compat, remains in api.py)
"""

from hbllm.serving.routes.evidence import router as evidence_router
from hbllm.serving.routes.evidence_ui import router as evidence_ui_router
from hbllm.serving.routes.health import router as health_router
from hbllm.serving.routes.interventions import router as interventions_router
from hbllm.serving.routes.memory import router as memory_router
from hbllm.serving.routes.notifications import router as notification_router
from hbllm.serving.routes.personalization import router as personalization_router

__all__ = [
    "evidence_router",
    "evidence_ui_router",
    "health_router",
    "interventions_router",
    "memory_router",
    "notification_router",
    "personalization_router",
]
