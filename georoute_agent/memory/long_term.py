"""
Long-term memory using PostgreSQL (+ PostGIS for spatial data).

Stores:
    - User profiles (preferences, common origin, favorite route types)
    - Historical routes (with spatial geometry for PostGIS queries)

Graceful degradation: if PostgreSQL is unavailable, falls back to
no-op storage and returns defaults.
"""

import json
import logging
from datetime import datetime
from typing import Any, Optional

from georoute_agent.config import config

logger = logging.getLogger(__name__)

# In-memory fallback for when PostgreSQL is not available
_fallback_profiles: dict[str, dict] = {}
_fallback_routes: list[dict] = []


def _get_connection():
    """
    Get a PostgreSQL connection or None if unavailable.
    Uses psycopg2 for compatibility with PostGIS.
    """
    try:
        import psycopg2
        conn = psycopg2.connect(
            config.database_url,
            connect_timeout=3,
        )
        return conn
    except Exception as e:
        logger.debug("PostgreSQL not available, using in-memory fallback: %s", e)
        return None


def _ensure_tables(conn) -> None:
    """Create tables if they don't exist."""
    try:
        cur = conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS user_profiles (
                user_id VARCHAR(255) PRIMARY KEY,
                preferences JSONB DEFAULT '{}',
                common_origin VARCHAR(255),
                common_destination VARCHAR(255),
                preferred_transport VARCHAR(50) DEFAULT 'driving',
                total_trips INTEGER DEFAULT 0,
                created_at TIMESTAMP DEFAULT NOW(),
                updated_at TIMESTAMP DEFAULT NOW()
            );
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS historical_routes (
                id SERIAL PRIMARY KEY,
                user_id VARCHAR(255),
                session_id VARCHAR(255),
                origin VARCHAR(255),
                destination VARCHAR(255),
                waypoints JSONB DEFAULT '[]',
                distance_meters INTEGER,
                duration_seconds INTEGER,
                score FLOAT,
                constraints JSONB DEFAULT '{}',
                created_at TIMESTAMP DEFAULT NOW()
            );
        """)
        # Try to create PostGIS geometry column (non-fatal if PostGIS not installed)
        try:
            cur.execute("""
                DO $$
                BEGIN
                    IF NOT EXISTS (
                        SELECT 1 FROM information_schema.columns
                        WHERE table_name = 'historical_routes' AND column_name = 'geom'
                    ) THEN
                        PERFORM AddGeometryColumn('historical_routes', 'geom', 4326, 'LINESTRING', 2);
                    END IF;
                END $$;
            """)
        except Exception:
            logger.debug("PostGIS not available, skipping geometry column")
            conn.rollback()
        else:
            conn.commit()

        conn.commit()
        cur.close()
    except Exception as e:
        logger.warning("Failed to ensure tables: %s", e)
        try:
            conn.rollback()
        except Exception:
            pass


# ============================================================
# User Profile
# ============================================================

def get_user_profile(user_id: str) -> dict:
    """
    Get user profile from long-term storage.

    Args:
        user_id: User identifier.

    Returns:
        User profile dict with preferences, common_origin, etc.
        Returns defaults if user not found or DB unavailable.
    """
    conn = _get_connection()
    if conn:
        try:
            _ensure_tables(conn)
            cur = conn.cursor()
            cur.execute(
                "SELECT * FROM user_profiles WHERE user_id = %s",
                (user_id,),
            )
            row = cur.fetchone()
            cur.close()
            conn.close()

            if row:
                return {
                    "user_id": row[0],
                    "preferences": row[1] if isinstance(row[1], dict) else json.loads(row[1] or "{}"),
                    "common_origin": row[2] or "",
                    "common_destination": row[3] or "",
                    "preferred_transport": row[4] or "driving",
                    "total_trips": row[5] or 0,
                }
        except Exception as e:
            logger.warning("Failed to read user profile: %s", e)

    # Fallback: return from memory or defaults
    if user_id in _fallback_profiles:
        return _fallback_profiles[user_id]

    return {
        "user_id": user_id,
        "preferences": {},
        "common_origin": "",
        "common_destination": "",
        "preferred_transport": "driving",
        "total_trips": 0,
    }


def update_user_profile(
    user_id: str,
    preferences: Optional[dict] = None,
    origin: Optional[str] = None,
    destination: Optional[str] = None,
    transport: Optional[str] = None,
) -> dict:
    """
    Update user profile, merging in new data.

    Args:
        user_id: User identifier.
        preferences: Dict of preferences to merge.
        origin: Common origin address/coordinates.
        destination: Common destination address/coordinates.
        transport: Preferred transport mode.

    Returns:
        Updated user profile dict.
    """
    profile = get_user_profile(user_id)

    if preferences:
        profile["preferences"].update(preferences)
    if origin:
        profile["common_origin"] = origin
    if destination:
        profile["common_destination"] = destination
    if transport:
        profile["preferred_transport"] = transport
    profile["total_trips"] += 1

    conn = _get_connection()
    if conn:
        try:
            _ensure_tables(conn)
            cur = conn.cursor()
            cur.execute(
                """
                INSERT INTO user_profiles (user_id, preferences, common_origin,
                    common_destination, preferred_transport, total_trips, updated_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (user_id) DO UPDATE SET
                    preferences = EXCLUDED.preferences,
                    common_origin = COALESCE(NULLIF(EXCLUDED.common_origin, ''), user_profiles.common_origin),
                    common_destination = COALESCE(NULLIF(EXCLUDED.common_destination, ''), user_profiles.common_destination),
                    preferred_transport = EXCLUDED.preferred_transport,
                    total_trips = user_profiles.total_trips + 1,
                    updated_at = EXCLUDED.updated_at;
                """,
                (
                    user_id,
                    json.dumps(profile["preferences"], ensure_ascii=False),
                    profile["common_origin"],
                    profile["common_destination"],
                    profile["preferred_transport"],
                    profile["total_trips"],
                    datetime.now(),
                ),
            )
            conn.commit()
            cur.close()
            conn.close()
            logger.info("Updated profile for user %s in PostgreSQL", user_id)
        except Exception as e:
            logger.warning("Failed to update user profile in PostgreSQL: %s", e)

    # Always update fallback
    _fallback_profiles[user_id] = profile
    return profile


# ============================================================
# Historical Routes
# ============================================================

def save_route(
    user_id: str,
    session_id: str,
    origin: str,
    destination: str,
    waypoints: list,
    distance_meters: int,
    duration_seconds: int,
    score: float,
    constraints: dict,
) -> None:
    """
    Save a planned route to historical records.

    Args:
        user_id: User identifier.
        session_id: Session identifier.
        origin: Start coordinate.
        destination: End coordinate.
        waypoints: List of waypoint coordinates.
        distance_meters: Total distance.
        duration_seconds: Estimated duration.
        score: Route quality score [0,1].
        constraints: The constraints used for this route.
    """
    record = {
        "user_id": user_id,
        "session_id": session_id,
        "origin": origin,
        "destination": destination,
        "waypoints": waypoints,
        "distance_meters": distance_meters,
        "duration_seconds": duration_seconds,
        "score": score,
        "constraints": constraints,
        "created_at": datetime.now().isoformat(),
    }

    conn = _get_connection()
    if conn:
        try:
            _ensure_tables(conn)
            cur = conn.cursor()
            cur.execute(
                """
                INSERT INTO historical_routes
                    (user_id, session_id, origin, destination, waypoints,
                     distance_meters, duration_seconds, score, constraints)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s);
                """,
                (
                    user_id, session_id, origin, destination,
                    json.dumps(waypoints),
                    distance_meters, duration_seconds, score,
                    json.dumps(constraints, ensure_ascii=False),
                ),
            )
            conn.commit()
            cur.close()
            conn.close()
            logger.info("Saved route for user %s to PostgreSQL", user_id)
        except Exception as e:
            logger.warning("Failed to save route to PostgreSQL: %s", e)

    # Fallback
    _fallback_routes.append(record)


def get_recent_routes(user_id: str, limit: int = 5) -> list[dict]:
    """Get recent routes for a user."""
    conn = _get_connection()
    if conn:
        try:
            _ensure_tables(conn)
            cur = conn.cursor()
            cur.execute(
                """
                SELECT origin, destination, waypoints, distance_meters,
                       duration_seconds, score, constraints, created_at
                FROM historical_routes
                WHERE user_id = %s
                ORDER BY created_at DESC
                LIMIT %s;
                """,
                (user_id, limit),
            )
            rows = cur.fetchall()
            cur.close()
            conn.close()
            return [
                {
                    "origin": r[0], "destination": r[1],
                    "waypoints": json.loads(r[2] or "[]"),
                    "distance_meters": r[3], "duration_seconds": r[4],
                    "score": r[5],
                    "constraints": r[6] if isinstance(r[6], dict) else json.loads(r[6] or "{}"),
                    "created_at": str(r[7]),
                }
                for r in rows
            ]
        except Exception as e:
            logger.warning("Failed to read routes from PostgreSQL: %s", e)

    # Fallback
    user_routes = [r for r in _fallback_routes if r["user_id"] == user_id]
    return sorted(
        user_routes, key=lambda r: r.get("created_at", ""), reverse=True
    )[:limit]
