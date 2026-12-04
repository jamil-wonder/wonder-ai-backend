""""Delete my account" (Settings): removes the owner's records for good.

Only ever matches on this user's id, their businesses' ids or, for sign-in codes, their email.
AI usage records (our cost log) are left in place."""
from __future__ import annotations

# collections whose rows carry the owner's user_id and/or one of their business ids
OWNED = [
    "weekly_plans_col", "phase5_jobs_col", "scan_runs_col", "notifications_col", "google_integrations_col",
    "weekly_blog_suggestions_col", "generated_content_pages_col", "competitor_tracking_runs_col",
    "manual_run_requests_col", "analytics_snapshots_col", "user_history_meta_col", "urls_col",
    "quote_enquiries_col", "password_resets_col", "email_verifications_col", "auth_handoffs_col",
]


def owner_filter(user_id: str, business_ids: list[str]) -> dict:
    either = [{"user_id": user_id}]
    if business_ids:
        either.append({"business_id": {"$in": business_ids}})
    return {"$or": either}


async def delete_account(collections: dict, user_id: str, user_key) -> None:
    """`collections` maps the names above (plus users_col, businesses_col) to collections.
    The user record goes last, so a failure part way leaves an account that can try again."""
    if not user_id:
        raise ValueError("no user id")
    businesses = collections["businesses_col"]
    ids = [str(doc["_id"]) async for doc in businesses.find({"user_id": user_id}, {"_id": 1})]
    for name in OWNED:
        if collections.get(name) is not None:
            await collections[name].delete_many(owner_filter(user_id, ids))
    await businesses.delete_many({"user_id": user_id})
    await collections["users_col"].delete_one({"_id": user_key})
