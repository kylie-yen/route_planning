"""
Configuration module for GeoRoute Agent.

All secrets and environment-specific values are loaded from environment variables.
Copy .env.example to .env and fill in your keys before running.
"""

import os
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Config:
    """Central configuration for GeoRoute Agent."""

    # --- Amap (高德) API ---
    amap_api_key: str = field(
        default_factory=lambda: os.getenv("AMAP_API_KEY", "")
    )
    amap_base_url: str = "https://restapi.amap.com/v3"

    # --- LLM ---
    llm_model: str = field(
        default_factory=lambda: os.getenv("LLM_MODEL", "gpt-4o")
    )
    llm_api_key: str = field(
        default_factory=lambda: os.getenv("LLM_API_KEY", "")
    )
    llm_base_url: Optional[str] = field(
        default_factory=lambda: os.getenv("LLM_BASE_URL", None)
    )
    llm_temperature: float = 0.1

    # --- Redis (短期记忆) ---
    redis_url: str = field(
        default_factory=lambda: os.getenv("REDIS_URL", "redis://localhost:6379/0")
    )
    redis_ttl_seconds: int = 86400  # 24 hours

    # --- PostgreSQL (长期记忆) ---
    database_url: str = field(
        default_factory=lambda: os.getenv(
            "DATABASE_URL", "postgresql://localhost:5432/georoute"
        )
    )

    # --- Route Planning ---
    max_retries: int = 3
    score_threshold: float = 0.7
    max_candidate_routes: int = 3
    default_city: str = "北京"
    default_search_radius: int = 5000  # meters

    # --- Constraints ---
    # Mapping from user constraint keywords to Amap POI type codes
    constraint_to_poi_types: dict = field(default_factory=lambda: {
        "toilet": "200300|200301",       # 公共厕所
        "lawn": "110101|110102",          # 公园/绿地
        "parking": "150900|150901",       # 停车场
        "restaurant": "050000",           # 餐饮
        "child_restaurant": "050000",     # 餐饮（含儿童设施）
        "cafe": "050300",                 # 咖啡厅
        "gas_station": "010100",          # 加油站
        "convenience": "060200",          # 便利店
        "scenic": "110000",               # 风景名胜
        "hotel": "100000",                # 酒店
        "hospital": "090100",             # 医院
        "playground": "110103",           # 游乐场
    })

    # Constraint categories for scoring
    hard_constraint_poi_map: dict = field(default_factory=lambda: {
        "toilet": "toilet",
        "lawn": "lawn",
        "parking": "parking",
        "restaurant": "restaurant",
        "child_restaurant": "restaurant",
        "rest_stop": "parking",
    })

    # Default user location (Beijing center) when no location is provided
    default_location: str = "116.397428,39.90923"


# Singleton config instance
config = Config()
