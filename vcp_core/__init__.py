"""Core modules for astrbot_plugin_vcp."""

from .config import (
    FileWatchRule,
    VcpPluginConfig,
    is_endpoint_allowed,
    mask_secret,
    redact_secrets,
    sanitize_agent_name,
)
from .client import (
    ExtractedImage,
    VcpAsyncClient,
    VcpClientError,
    extract_base64_images,
    unwrap_tool_payload,
)
from .persona import (
    CleanedPersona,
    PersonaCache,
    clean_vcp_persona,
    extract_bound_diaries,
    override_system_prompt,
    sync_to_astrbot_persona_manager,
    unbind_from_astrbot_persona_manager,
)
from .memory_guard import (
    StateDeltaTracker,
    TurnToolTrajectory,
    build_recall_query,
    dedup_native_rag_text,
    filter_onering_delta,
    fold_long_code_blocks,
    normalize_path_key,
    summarize_for_onering,
)
from .session_store import SessionRecord, SessionStore
from .companion_bridge import CompanionMemoryBridge
from .file_watcher import SilentFileWatcher

__all__ = [
    "CleanedPersona",
    "CompanionMemoryBridge",
    "ExtractedImage",
    "FileWatchRule",
    "PersonaCache",
    "SessionRecord",
    "SessionStore",
    "SilentFileWatcher",
    "StateDeltaTracker",
    "TurnToolTrajectory",
    "VcpAsyncClient",
    "VcpClientError",
    "VcpPluginConfig",
    "clean_vcp_persona",
    "dedup_native_rag_text",
    "extract_base64_images",
    "extract_bound_diaries",
    "filter_onering_delta",
    "fold_long_code_blocks",
    "is_endpoint_allowed",
    "mask_secret",
    "normalize_path_key",
    "override_system_prompt",
    "redact_secrets",
    "sanitize_agent_name",
    "summarize_for_onering",
    "sync_to_astrbot_persona_manager",
    "unwrap_tool_payload",
]
