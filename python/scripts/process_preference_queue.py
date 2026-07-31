from __future__ import annotations

import argparse

from langgraph_travel.preferences import build_preference_service_from_env


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=100)
    args = parser.parse_args()
    service = build_preference_service_from_env()
    processed = service.process_pending(limit=max(1, args.limit))
    refreshed = service.refresh_pending_cache(limit=max(1, args.limit))
    print(f"processed={processed} cache_refreshed={refreshed}")


if __name__ == "__main__":
    main()
