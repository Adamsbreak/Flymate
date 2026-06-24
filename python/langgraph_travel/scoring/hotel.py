from __future__ import annotations

from models.schemas import Hotel


def score_hotel(hotel: Hotel, nightly_budget: float | None, preferences: dict | None = None) -> dict:
    preferences = preferences or {}
    requirement = preferences.get("hotel_requirement") or {}
    ranking = requirement.get("ranking") or {}
    nightly_budget = nightly_budget or max(hotel.price_per_night, 1)
    price = _price_score(hotel.price_per_night, nightly_budget)
    rating = min(100.0, max(0.0, hotel.user_rating * 10))
    location = max(20.0, 100.0 - hotel.distance_to_center_km * 12.0)
    flexibility = 80.0 if "交通便利" in hotel.amenities or hotel.distance_to_center_km <= 3 else 60.0
    if preferences.get("hotel_preference") and str(preferences["hotel_preference"]) in (hotel.district + hotel.address + hotel.name):
        location += 8.0
    if preferences.get("price_sensitivity") == "high":
        weights = {"location": 0.32, "price": 0.38, "rating": 0.20, "flexibility": 0.10}
    elif (requirement.get("filters") or {}).get("max_anchor_distance_km") or (requirement.get("api_search") or {}).get("poi_name"):
        weights = {"location": 0.58, "price": 0.12, "rating": 0.20, "flexibility": 0.10}
    else:
        weights = {"location": 0.40, "price": 0.25, "rating": 0.25, "flexibility": 0.10}
    final = (
        min(location, 100) * weights["location"]
        + price * weights["price"]
        + rating * weights["rating"]
        + flexibility * weights["flexibility"]
    )
    soft_reasons: list[str] = []
    combined = _combined_hotel_text(hotel)
    if ranking.get("prefer_subway_access") and "地铁" in combined:
        final += 5.0
        soft_reasons.append("命中地铁相关信息")
    if ranking.get("prefer_new_hotel") and getattr(hotel, "renovation_year", None):
        final += 5.0
        soft_reasons.append(f"返回装修/开业年份 {hotel.renovation_year}")
    if ranking.get("prefer_quiet") and any(keyword in combined for keyword in ["安静", "隔音"]):
        final += 3.0
        soft_reasons.append("命中安静/隔音关键词")
    if ranking.get("avoid_remote_area") and hotel.distance_to_center_km > 6:
        final -= 8.0
        soft_reasons.append("距离中心区域偏远")
    return {
        "location": round(min(location, 100), 2),
        "price": round(price, 2),
        "rating": round(rating, 2),
        "flexibility": round(flexibility, 2),
        "soft_reasons": soft_reasons,
        "final_score": round(max(0.0, min(final, 100.0)), 2),
    }


def rank_hotels(
    hotels: list[Hotel],
    nightly_budget: float | None,
    preferences: dict | None = None,
    return_rejected: bool = False,
) -> list[dict] | tuple[list[dict], list[dict]]:
    ranked = []
    rejected = []
    for hotel in hotels:
        checks = _constraint_checks(hotel, preferences or {}, nightly_budget)
        status = _candidate_status(hotel, checks, preferences or {}, nightly_budget)
        failed = [check for check in checks if not check["passed"] and check["severity"] == "hard"]
        if failed:
            rejected.append(
                {
                    "hotel": hotel.model_dump(),
                    "candidate_status": status,
                    "geo_verified": status != "flyai_geo_unverified",
                    "price_verified": hotel.price_per_night > 0,
                    "name_match_confidence": _name_match_confidence(hotel, preferences or {}),
                    "distance_to_anchor_km": hotel.distance_to_center_km,
                    "checks": checks,
                    "rejected_reason": "；".join(check["reason"] for check in failed),
                }
            )
            continue
        breakdown = score_hotel(hotel, nightly_budget, preferences)
        soft_reasons = list(breakdown.pop("soft_reasons", []))
        ranked.append(
            {
                "hotel_id": f"hotel_{len(ranked) + 1:03d}",
                "hotel": hotel.model_dump(),
                "candidate_status": status,
                "geo_verified": status not in {"flyai_geo_unverified", "no_verified_match"},
                "price_verified": hotel.price_per_night > 0,
                "name_match_confidence": _name_match_confidence(hotel, preferences or {}),
                "distance_to_anchor_km": hotel.distance_to_center_km,
                "data_confidence": _data_confidence(status),
                "score_breakdown": {key: value for key, value in breakdown.items() if key != "final_score"},
                "final_score": breakdown["final_score"],
                "constraint_checks": checks,
                "pros": ["位置、价格和评分综合较好"] + soft_reasons,
                "cons": [] if hotel.provider not in {"mock", "mock_fallback"} else ["实时价格需要复核"],
            }
        )
    sorted_ranked = sorted(ranked, key=lambda item: item["final_score"], reverse=True)
    return (sorted_ranked, rejected) if return_rejected else sorted_ranked


def _candidate_status(hotel: Hotel, checks: list[dict], preferences: dict, nightly_budget: float | None) -> str:
    failed_hard = [check for check in checks if not check["passed"] and check["severity"] == "hard"]
    failed_constraints = {check["constraint"] for check in failed_hard}
    requirement = preferences.get("hotel_requirement") or {}
    filters = requirement.get("filters") or {}
    has_location_hard = bool(filters.get("max_anchor_distance_km") or (requirement.get("api_search") or {}).get("poi_name"))
    if "max_anchor_distance_km" in failed_constraints:
        return "rejected_geo_mismatch"
    if has_location_hard and hotel.latitude is None and hotel.longitude is None and hotel.distance_to_center_km <= 0:
        return "flyai_geo_unverified"
    if hotel.price_per_night <= 0:
        return "geo_verified_price_missing"
    if failed_constraints:
        return "no_verified_match"
    if hotel.provider == "amap_geo_only":
        return "geo_verified_price_missing"
    if hotel.provider == "amap_flyai_enriched":
        return "geo_verified_price_enriched"
    if _name_match_confidence(hotel, preferences) < 0.70 and filters.get("require_brand_match"):
        return "weak_name_match"
    return "verified_recommendable"


def _name_match_confidence(hotel: Hotel, preferences: dict) -> float:
    aliases = ((preferences.get("hotel_requirement") or {}).get("filters") or {}).get("brand_aliases") or []
    if not aliases:
        return 1.0
    combined = _combined_hotel_text(hotel)
    return 1.0 if any(str(alias).lower() in combined for alias in aliases) else 0.0


def _data_confidence(status: str) -> float:
    mapping = {
        "verified_recommendable": 92.0,
        "geo_verified_price_enriched": 90.0,
        "weak_name_match": 65.0,
        "geo_verified_price_missing": 50.0,
        "flyai_geo_unverified": 40.0,
        "rejected_geo_mismatch": 20.0,
        "no_verified_match": 20.0,
    }
    return mapping.get(status, 50.0)


def _price_score(price_per_night: float, nightly_budget: float) -> float:
    if nightly_budget <= 0:
        return 50.0
    ratio = price_per_night / nightly_budget
    if 0.65 <= ratio <= 1.1:
        return 100.0
    if ratio < 0.65:
        return max(65.0, 100.0 - (0.65 - ratio) * 70)
    return max(20.0, 100.0 - (ratio - 1.1) * 90)


def _constraint_checks(hotel: Hotel, preferences: dict, nightly_budget: float | None) -> list[dict]:
    requirement = preferences.get("hotel_requirement") or {}
    filters = requirement.get("filters") or {}
    checks: list[dict] = []
    combined = _combined_hotel_text(hotel)

    aliases = [str(item) for item in filters.get("brand_aliases", []) if str(item).strip()]
    if filters.get("require_brand_match") and aliases:
        matched = any(alias.lower() in combined for alias in aliases)
        checks.append({
            "passed": matched,
            "constraint": "brand_match",
            "reason": "品牌匹配" if matched else f"未命中指定品牌/集团：{', '.join(aliases[:6])}",
            "severity": "hard",
        })

    max_price = filters.get("max_price_per_night") or nightly_budget
    if max_price:
        passed = hotel.price_per_night <= float(max_price) * 1.05
        checks.append({
            "passed": passed,
            "constraint": "max_price_per_night",
            "reason": f"每晚价格 {hotel.price_per_night:.0f} 元，预算上限 {float(max_price):.0f} 元",
            "severity": "hard" if filters.get("max_price_per_night") else "soft",
        })

    min_rating = filters.get("min_user_rating")
    if min_rating:
        required = float(min_rating) * 2 if float(min_rating) <= 5 else float(min_rating)
        passed = hotel.user_rating >= required
        checks.append({
            "passed": passed,
            "constraint": "min_user_rating",
            "reason": f"用户评分 {hotel.user_rating:.1f}，要求不低于 {required:.1f}",
            "severity": "hard",
        })

    required_amenities = [str(item) for item in filters.get("required_amenities", []) if str(item).strip()]
    for amenity in required_amenities:
        matched = amenity.lower() in combined
        checks.append({
            "passed": matched,
            "constraint": f"amenity:{amenity}",
            "reason": f"包含{amenity}" if matched else f"未返回{amenity}信息",
            "severity": "hard",
        })

    max_anchor_distance = filters.get("max_anchor_distance_km")
    if max_anchor_distance:
        distance = hotel.distance_to_center_km
        passed = distance > 0 and distance <= float(max_anchor_distance)
        checks.append({
            "passed": passed,
            "constraint": "max_anchor_distance_km",
            "reason": f"距位置锚点约 {distance:.1f} km，要求不超过 {float(max_anchor_distance):.1f} km" if distance else "缺少酒店坐标或锚点距离，不能确认位置约束",
            "severity": "hard",
        })

    year = filters.get("renovated_after") or filters.get("opened_after")
    if year:
        hotel_year = getattr(hotel, "renovation_year", None)
        passed = bool(hotel_year and int(hotel_year) >= int(year))
        checks.append({
            "passed": passed,
            "constraint": "opened_or_renovated_after",
            "reason": f"返回年份 {hotel_year}，要求 {year} 年以后" if hotel_year else f"API 未返回开业/装修年份，不能确认满足 {year} 年以后",
            "severity": "hard",
        })

    return checks


def _combined_hotel_text(hotel: Hotel) -> str:
    return " ".join(
        [
            hotel.name,
            hotel.brand_name,
            hotel.address,
            hotel.district,
            " ".join(hotel.amenities),
        ]
    ).lower()
