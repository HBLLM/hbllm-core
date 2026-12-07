"""
Studio Sub-Router Package.

Aggregates all modular studio endpoint routers into a single router that is
mounted on the FastAPI app.

Usage in api.py::

    from hbllm.serving.studio import router as studio_router
    app.include_router(studio_router)
"""

from __future__ import annotations

from fastapi import APIRouter

# Import sub-routers
from hbllm.serving.studio.canvas import router as canvas_router
from hbllm.serving.studio.cognitive import router as cognitive_router
from hbllm.serving.studio.emotion import router as emotion_router
from hbllm.serving.studio.hcir_epistemics import router as hcir_epistemics_router
from hbllm.serving.studio.knowledge_graph import router as knowledge_graph_router
from hbllm.serving.studio.learning import router as learning_router
from hbllm.serving.studio.memory import router as memory_router
from hbllm.serving.studio.motion import router as motion_router
from hbllm.serving.studio.multimodal import router as multimodal_router
from hbllm.serving.studio.perception import router as perception_router
from hbllm.serving.studio.persona import router as persona_router
from hbllm.serving.studio.plugins import router as plugins_router
from hbllm.serving.studio.rbac import router as rbac_router
from hbllm.serving.studio.sensory import router as sensory_router
from hbllm.serving.studio.snn import router as snn_router
from hbllm.serving.studio.soundscape import router as soundscape_router
from hbllm.serving.studio.voice import router as voice_router

# Aggregate router
router = APIRouter()

# Modular sub-routers
router.include_router(emotion_router, tags=["studio:emotion"])
router.include_router(persona_router, tags=["studio:persona"])
router.include_router(perception_router, tags=["studio:perception"])
router.include_router(cognitive_router, tags=["studio:cognitive"])
router.include_router(hcir_epistemics_router, tags=["studio:hcir_epistemics"])
router.include_router(snn_router, tags=["studio:snn"])
router.include_router(memory_router, tags=["studio:memory"])
router.include_router(knowledge_graph_router, tags=["studio:knowledge_graph"])
router.include_router(learning_router, tags=["studio:learning"])
router.include_router(voice_router, tags=["studio:voice"])
router.include_router(plugins_router, tags=["studio:plugins"])
router.include_router(rbac_router, tags=["studio:rbac"])
router.include_router(canvas_router, tags=["studio:canvas"])
router.include_router(soundscape_router, tags=["studio:audio"])
router.include_router(sensory_router, tags=["studio:sensory"])
router.include_router(motion_router, tags=["studio:motion"])
router.include_router(multimodal_router, tags=["studio:multimodal"])
