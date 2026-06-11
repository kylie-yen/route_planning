"""
Command-line interface for GeoRoute Agent.

Provides an interactive REPL for route planning with
multi-turn conversation support.

Usage:
    python -m georoute_agent.cli
    python -m georoute_agent.cli --session-id my-session
"""

import argparse
import logging
import sys
import uuid
from typing import Optional

# Configure logging for CLI usage
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("georoute.cli")


def print_banner():
    """Print welcome banner."""
    print("""
╔══════════════════════════════════════════════╗
║        🚗 GeoRoute Agent v1.0.0              ║
║   智能自驾路线规划系统                          ║
║   Powered by LLM Multi-Agent Framework        ║
╚══════════════════════════════════════════════╝

输入您的出行需求开始规划，例如：
  "周末带娃自驾，要有草坪和厕所，最好不堵车"
  "从三里屯到颐和园，途经咖啡馆，避开拥堵"

多轮对话命令：
  输入反馈调整路线："太远了" / "换安静的" / "风景好一点"
  特殊命令：
    /help    — 查看帮助
    /clear   — 清除当前会话记忆
    /session — 查看当前会话ID
    /quit    — 退出

""")


def print_help():
    """Print help message."""
    print("""
📖 使用帮助
═══════════════

【规划路线】
  直接输入自然语言需求，例如：
    "周末带娃自驾，要有草坪和厕所"
    "从朝阳大悦城到奥森公园，不要走高速"
    "骑行路线，沿途有补给站和风景好的地方"

【调整路线】
  在看到路线结果后，输入反馈进行调整：
    "太远了"       → 缩短距离20%
    "太堵了"       → 强化避开拥堵
    "换安静的"     → 加入安静偏好
    "风景好一点"   → 加入风景偏好
    "换一条"       → 切换到备选路线
    "重新规划"     → 清除状态重新开始
    "忽略我说的"   → 清除之前的偏好设置

【特殊命令】
    /help          → 显示此帮助
    /clear         → 清除当前会话记忆
    /session       → 显示当前会话ID
    /quit 或 /exit → 退出程序
""")


def print_route_result(result: dict):
    """Pretty-print route planning result."""
    print("\n" + "=" * 60)

    # Natural language response
    natural = result.get("natural_response", "")
    if natural:
        print(natural)
    else:
        # Fallback formatting
        score = result.get("best_score", 0)
        print(f"\n📊 综合评分: {score:.2f}")

        routes = result.get("candidate_routes", [])
        for i, route in enumerate(routes, 1):
            print(f"\n--- 路线{i}: {route.get('name', 'N/A')} ---")
            print(f"  描述: {route.get('description', 'N/A')}")
            print(f"  距离: {route.get('estimated_distance_km', '?')} km")
            print(f"  耗时: {route.get('estimated_duration_min', '?')} 分钟")
            print(f"  拥堵风险: {route.get('congestion_risk', 0)*100:.0f}%")
            met = route.get("constraints_met", [])
            if met:
                print(f"  ✅ {', '.join(met)}")
            missed = route.get("constraints_missed", [])
            if missed:
                print(f"  ❌ {', '.join(missed)}")

    print("=" * 60)

    # Check if system is waiting for feedback
    feedback = result.get("feedback_detected", {})
    if feedback.get("has_feedback"):
        fb_type = feedback.get("feedback_type", "unknown")
        print(f"\n💬 已检测到反馈: {fb_type}")
        print("系统已根据您的反馈调整路线。")

    if result.get("has_feedback"):
        return


def run_interactive(session_id: Optional[str] = None, user_id: Optional[str] = None):
    """
    Run the interactive CLI loop.

    Args:
        session_id: Session identifier for memory.
        user_id: User identifier for long-term memory.
    """
    if not session_id:
        session_id = str(uuid.uuid4())[:8]

    from georoute_agent.graph.graph_builder import route_agent

    print_banner()
    print(f"会话ID: {session_id}\n")

    is_first_turn = True

    while True:
        try:
            # Prompt
            if is_first_turn:
                prompt = "🗺️  请输入您的出行需求: "
            else:
                prompt = "💬 请输入反馈或新需求: "

            user_input = input(prompt).strip()

            # Handle empty input
            if not user_input:
                continue

            # Handle special commands
            if user_input.startswith("/"):
                cmd = user_input.lower()
                if cmd in ("/quit", "/exit", "/q"):
                    print("\n👋 再见！祝您旅途愉快！")
                    break
                elif cmd == "/help":
                    print_help()
                    continue
                elif cmd == "/clear":
                    from georoute_agent.memory.short_term import clear_session
                    clear_session(session_id)
                    print("🧹 会话记忆已清除\n")
                    is_first_turn = True
                    continue
                elif cmd == "/session":
                    print(f"当前会话ID: {session_id}\n")
                    continue
                else:
                    print(f"未知命令: {user_input}，输入 /help 查看帮助\n")
                    continue

            # Process with agent
            print("\n⏳ 正在规划路线...\n")

            if is_first_turn:
                result = route_agent.plan(
                    user_input=user_input,
                    session_id=session_id,
                    user_id=user_id,
                )
                is_first_turn = False
            else:
                result = route_agent.feedback(
                    user_input=user_input,
                    session_id=session_id,
                    user_id=user_id,
                )

            print_route_result(result)

        except KeyboardInterrupt:
            print("\n\n👋 再见！")
            break
        except Exception as e:
            logger.error("Error processing input: %s", e, exc_info=True)
            print(f"\n❌ 处理出错: {e}")
            print("请重试或输入 /quit 退出\n")


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="GeoRoute Agent — 智能自驾路线规划系统 CLI",
    )
    parser.add_argument(
        "--session-id", "-s",
        type=str,
        default=None,
        help="会话ID（用于多轮对话记忆）",
    )
    parser.add_argument(
        "--user-id", "-u",
        type=str,
        default=None,
        help="用户ID（用于长期画像记忆）",
    )
    parser.add_argument(
        "--input", "-i",
        type=str,
        default=None,
        help="直接输入需求文本（非交互模式，单次规划）",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="显示详细日志",
    )

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    else:
        logging.getLogger().setLevel(logging.WARNING)

    # Non-interactive mode
    if args.input:
        session_id = args.session_id or str(uuid.uuid4())[:8]
        from georoute_agent.graph.graph_builder import route_agent

        print(f"会话ID: {session_id}")
        print(f"需求: {args.input}\n")
        print("⏳ 正在规划路线...\n")

        result = route_agent.plan(
            user_input=args.input,
            session_id=session_id,
            user_id=args.user_id,
        )
        print_route_result(result)
        return

    # Interactive mode
    run_interactive(
        session_id=args.session_id,
        user_id=args.user_id,
    )


if __name__ == "__main__":
    main()
