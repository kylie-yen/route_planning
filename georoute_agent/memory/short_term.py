"""
Short-term memory using Redis.

Stores:
    - Session preferences (accumulated across dialogue turns)
    - Dialogue history (full conversation log)

TTL: 24 hours (configurable).

Graceful degradation: if Redis is unavailable, falls back to
in-memory dict storage (not shared across processes).
"""

import json
import logging
from datetime import datetime
from typing import Any, Optional

from georoute_agent.config import config

logger = logging.getLogger(__name__)

# --- In-memory fallback when Redis is unavailable ---
_fallback_store: dict[str, dict[str, Any]] = {}


def _get_redis():
    """Get Redis client or None if unavailable."""
    try:
        import redis
        client = redis.from_url(
            config.redis_url,
            socket_connect_timeout=2,
            socket_timeout=2,
        )
        client.ping()
        return client
    except Exception as e:
        logger.debug("Redis not available, using in-memory fallback: %s", e)
        return None


def _redis_key(session_id: str, suffix: str) -> str:
    """Build Redis key for a session."""
    return f"session:{session_id}:{suffix}"


# ============================================================
# Session Preferences
# ============================================================

def get_session_prefs(session_id: str) -> dict:
    """
    Get accumulated preferences for the current session.

    Args:
        session_id: Session identifier.

    Returns:
        Dict of preference key-value pairs (empty dict if none stored).
    """
    key = _redis_key(session_id, "prefs")
    redis_client = _get_redis()

    if redis_client:
        try:
            raw = redis_client.get(key)
            if raw:
                return json.loads(raw)
        except Exception as e:
            logger.warning("Failed to read prefs from Redis: %s", e)

    # Fallback
    return _fallback_store.get(key, {})


def set_session_prefs(session_id: str, prefs: dict) -> None:
    """
    Store or update session preferences.

    Args:
        session_id: Session identifier.
        prefs: Dict of preference key-value pairs to merge/update.
    """
    existing = get_session_prefs(session_id)
    existing.update(prefs)

    key = _redis_key(session_id, "prefs")
    raw = json.dumps(existing, ensure_ascii=False)

    redis_client = _get_redis()
    if redis_client:
        try:
            redis_client.setex(key, config.redis_ttl_seconds, raw)
            logger.debug("Stored prefs for session %s in Redis", session_id)
            return
        except Exception as e:
            logger.warning("Failed to store prefs in Redis: %s", e)

    # Fallback
    _fallback_store[key] = existing
    logger.debug("Stored prefs for session %s in memory fallback", session_id)


def clear_session_prefs(session_id: str) -> None:
    """Clear all session preferences."""
    key = _redis_key(session_id, "prefs")
    redis_client = _get_redis()

    if redis_client:
        try:
            redis_client.delete(key)
        except Exception as e:
            logger.warning("Failed to clear prefs from Redis: %s", e)

    _fallback_store.pop(key, None)


# ============================================================
# Dialogue History
# ============================================================

def get_dialogue_history(session_id: str) -> list[dict]:
    """
    Get full dialogue history for the session.

    Returns:
        List of dialogue turns, each as {"role": str, "content": str, "timestamp": str}.
    """
    key = _redis_key(session_id, "history")
    redis_client = _get_redis()

    if redis_client:
        try:
            raw = redis_client.get(key)
            if raw:
                return json.loads(raw)
        except Exception as e:
            logger.warning("Failed to read history from Redis: %s", e)

    # Fallback
    return _fallback_store.get(key, [])


def append_dialogue(
    session_id: str, role: str, content: str
) -> list[dict]:
    """
    Append a dialogue turn to history.

    Args:
        session_id: Session identifier.
        role: "user" or "assistant".
        content: Message content.

    Returns:
        Updated dialogue history list.
    """
    history = get_dialogue_history(session_id)
    history.append({
        "role": role,
        "content": content,
        "timestamp": datetime.now().isoformat(),
    })

    key = _redis_key(session_id, "history")
    raw = json.dumps(history, ensure_ascii=False)

    redis_client = _get_redis()
    if redis_client:
        try:
            redis_client.setex(key, config.redis_ttl_seconds, raw)
        except Exception as e:
            logger.warning("Failed to store history in Redis: %s", e)

    # Fallback
    _fallback_store[key] = history
    return history


def clear_dialogue_history(session_id: str) -> None:
    """Clear all dialogue history for a session."""
    key = _redis_key(session_id, "history")
    redis_client = _get_redis()

    if redis_client:
        try:
            redis_client.delete(key)
        except Exception as e:
            logger.warning("Failed to clear history from Redis: %s", e)

    _fallback_store.pop(key, None)


def clear_session(session_id: str) -> None:
    """Clear all session data (prefs + history)."""
    clear_session_prefs(session_id)
    clear_dialogue_history(session_id)
