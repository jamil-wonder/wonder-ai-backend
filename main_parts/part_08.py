# Generated from the former backend/main.py lines 3000-3376.
from models import UserStatusUpdateRequest


def _admin_pagination(total: int, page: int, page_size: int) -> dict:
    total_pages = max(1, (total + page_size - 1) // page_size)
    return {
        "page": page,
        "page_size": page_size,
        "total": total,
        "total_pages": total_pages,
        "has_next": page < total_pages,
        "has_prev": page > 1,
    }


@app.get("/api/admin/stats")
async def admin_get_stats(admin: dict = Depends(get_current_admin_user)):
    """Overview counters for the admin dashboard landing page — kept as one
    cheap endpoint (count_documents, not full scans) rather than making the
    UI stitch this together from several list endpoints itself."""
    try:
        now = datetime.utcnow()
        today_iso = now.strftime("%Y-%m-%d")
        week_ago_iso = (now - timedelta(days=7)).isoformat()

        total_users = await users_col.count_documents({})
        admin_count = await users_col.count_documents({"role": "admin"})
        banned_count = await users_col.count_documents({"status": "banned"})
        verified_count = await users_col.count_documents({"email_verified": True})

        total_businesses = await businesses_col.count_documents({}) if businesses_col is not None else 0

        scans_this_week = 0
        if urls_col is not None:
            scans_this_week = await urls_col.count_documents({"timestamp": {"$gte": week_ago_iso}})

        ai_calls_today = 0
        ai_calls_week = 0
        if ai_usage_col is not None:
            async for doc in ai_usage_col.find(
                {"timestamp": {"$gte": week_ago_iso}},
                {"ai_calls_estimate": 1, "timestamp": 1},
            ):
                calls = int(doc.get("ai_calls_estimate", 0) or 0)
                ai_calls_week += calls
                ts = str(doc.get("timestamp") or "")
                if ts.startswith(today_iso):
                    ai_calls_today += calls

        return {
            "success": True,
            "stats": {
                "total_users": total_users,
                "admin_count": admin_count,
                "banned_count": banned_count,
                "verified_count": verified_count,
                "total_businesses": total_businesses,
                "scans_this_week": scans_this_week,
                "ai_calls_today": ai_calls_today,
                "ai_calls_this_week": ai_calls_week,
            },
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/admin/users")
async def admin_get_users(
    page: int = 1,
    page_size: int = 20,
    q: str = "",
    role: str = "",
    status: str = "",
    admin: dict = Depends(get_current_admin_user),
):
    try:
        safe_page = max(1, page)
        safe_page_size = max(1, min(100, page_size))

        query: dict = {}
        search = q.strip()
        if search:
            query["$or"] = [
                {"name": {"$regex": search, "$options": "i"}},
                {"email": {"$regex": search, "$options": "i"}},
            ]
        if role.strip():
            query["role"] = role.strip()
        if status.strip():
            query["status"] = status.strip()

        total = await users_col.count_documents(query)
        cursor = (
            users_col.find(query)
            .sort("created_at", -1)
            .skip((safe_page - 1) * safe_page_size)
            .limit(safe_page_size)
        )
        docs = await cursor.to_list(length=safe_page_size)

        # One grouped aggregation for the whole page of user_ids, instead of
        # a businesses_col query per row — keeps this endpoint's cost flat
        # regardless of page_size.
        user_ids = [str(u["_id"]) for u in docs]
        business_counts: dict[str, int] = {}
        if businesses_col is not None and user_ids:
            async for row in businesses_col.aggregate([
                {"$match": {"user_id": {"$in": user_ids}}},
                {"$group": {"_id": "$user_id", "count": {"$sum": 1}}},
            ]):
                business_counts[row["_id"]] = row["count"]

        users = []
        for u in docs:
            uid = str(u["_id"])
            users.append({
                "id": uid,
                "name": u.get("name"),
                "email": u.get("email"),
                "role": u.get("role", "user"),
                "status": u.get("status", "active"),
                "email_verified": bool(u.get("email_verified")),
                "notify_scan_complete": u.get("notify_scan_complete", True),
                "created_at": u.get("created_at"),
                "businesses_count": business_counts.get(uid, 0),
            })

        return {
            "success": True,
            "users": users,
            "pagination": _admin_pagination(total, safe_page, safe_page_size),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.put("/api/admin/users/{user_id}/role")
async def admin_update_user_role(user_id: str, request: UserRoleUpdateRequest, admin: dict = Depends(get_current_admin_user)):
    try:
        if admin["id"] == user_id:
            raise HTTPException(status_code=400, detail="Admins cannot change their own role")
        if request.role not in ("user", "admin"):
            raise HTTPException(status_code=400, detail="Role must be 'user' or 'admin'")

        upd = await users_col.update_one(
            {"_id": ObjectId(user_id)},
            {"$set": {"role": request.role}}
        )
        if upd.matched_count == 0:
            raise HTTPException(status_code=404, detail="User not found")
        return {"success": True, "role": request.role}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.put("/api/admin/users/{user_id}/status")
async def admin_update_user_status(user_id: str, request: UserStatusUpdateRequest, admin: dict = Depends(get_current_admin_user)):
    """The privilege control that was missing entirely — user.status has
    always supported "banned" (every login/OTP/Google path already checks
    it) but nothing could ever set it. This is that switch."""
    try:
        if admin["id"] == user_id:
            raise HTTPException(status_code=400, detail="Admins cannot change their own status")
        if request.status not in ("active", "banned"):
            raise HTTPException(status_code=400, detail="Status must be 'active' or 'banned'")

        upd = await users_col.update_one(
            {"_id": ObjectId(user_id)},
            {"$set": {"status": request.status}}
        )
        if upd.matched_count == 0:
            raise HTTPException(status_code=404, detail="User not found")
        return {"success": True, "status": request.status}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/api/admin/users/{user_id}")
async def admin_delete_user(user_id: str, admin: dict = Depends(get_current_admin_user)):
    try:
        if admin["id"] == user_id:
            raise HTTPException(status_code=400, detail="Admins cannot delete their own account")

        result = await users_col.delete_one({"_id": ObjectId(user_id)})
        if result.deleted_count == 0:
            raise HTTPException(status_code=404, detail="User not found")

        # Cascade — an orphaned business profile pointing at a deleted user
        # is dead data no page can ever legitimately show again.
        if businesses_col is not None:
            await businesses_col.delete_many({"user_id": user_id})

        return {"success": True, "deleted_user_id": user_id}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/admin/searches")
async def admin_get_searches(
    page: int = 1,
    page_size: int = 50,
    admin: dict = Depends(get_current_admin_user),
):
    try:
        safe_page = max(1, page)
        safe_page_size = max(1, min(200, page_size))

        total = await urls_col.count_documents({})
        cursor = (
            urls_col.find({})
            .sort("timestamp", -1)
            .skip((safe_page - 1) * safe_page_size)
            .limit(safe_page_size)
        )
        searches = []
        async for doc in cursor:
            searches.append({
                "id": str(doc["_id"]),
                "url": doc["url"],
                "phase": doc.get("phase", "unknown"),
                "timestamp": doc.get("timestamp"),
                "user_id": doc.get("user_id"),
                "user_email": doc.get("user_email")
            })
        return {
            "success": True,
            "searches": searches,
            "pagination": _admin_pagination(total, safe_page, safe_page_size),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/api/admin/searches")
async def admin_delete_searches(
    from_date: str | None = None,
    to_date: str | None = None,
    admin: dict = Depends(get_current_admin_user),
):
    try:
        if not from_date and not to_date:
            result = await urls_col.delete_many({})
            return {"success": True, "deleted_count": int(result.deleted_count)}

        from_dt = datetime.fromisoformat(from_date) if from_date else None
        to_dt = (datetime.fromisoformat(to_date) + timedelta(days=1)) if to_date else None

        def _parse_ts(value):
            if isinstance(value, datetime):
                return value
            if isinstance(value, str):
                try:
                    return datetime.fromisoformat(value)
                except Exception:
                    return None
            return None

        ids_to_delete = []
        async for doc in urls_col.find({}, {"_id": 1, "timestamp": 1}):
            ts = _parse_ts(doc.get("timestamp"))
            if ts is None:
                continue
            if from_dt and ts < from_dt:
                continue
            if to_dt and ts >= to_dt:
                continue
            ids_to_delete.append(doc.get("_id"))

        if not ids_to_delete:
            return {"success": True, "deleted_count": 0}

        result = await urls_col.delete_many({"_id": {"$in": ids_to_delete}})
        return {"success": True, "deleted_count": int(result.deleted_count)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/admin/wishlist-full")
async def admin_get_wishlist_full(
    page: int = 1,
    page_size: int = 50,
    admin: dict = Depends(get_current_admin_user),
):
    try:
        safe_page = max(1, page)
        safe_page_size = max(1, min(200, page_size))

        total = await wishlist_col.count_documents({})
        cursor = (
            wishlist_col.find({})
            .sort("timestamp", -1)
            .skip((safe_page - 1) * safe_page_size)
            .limit(safe_page_size)
        )
        emails = []
        async for doc in cursor:
            emails.append({
                "id": str(doc["_id"]),
                "email": doc["email"],
                "timestamp": doc.get("timestamp")
            })
        return {
            "success": True,
            "wishlist": emails,
            "pagination": _admin_pagination(total, safe_page, safe_page_size),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/admin/ai-usage")
async def admin_get_ai_usage(
    limit: int = 200,
    from_date: str | None = None,
    to_date: str | None = None,
    admin: dict = Depends(get_current_admin_user),
):
    try:
        if ai_usage_col is None:
            return {
                "success": True,
                "summary": {
                    "total_events": 0,
                    "total_ai_calls_estimate": 0,
                    "unique_users": 0,
                    "by_feature": {},
                    "by_model": {},
                },
                "recent": [],
            }

        bounded_limit = max(20, min(1000, int(limit)))
        from_dt = datetime.fromisoformat(from_date) if from_date else None
        to_dt = (datetime.fromisoformat(to_date) + timedelta(days=1)) if to_date else None

        def _parse_ts(value):
            if isinstance(value, datetime):
                return value
            if isinstance(value, str):
                try:
                    return datetime.fromisoformat(value)
                except Exception:
                    return None
            return None

        scan_limit = max(bounded_limit, 3000 if (from_dt or to_dt) else bounded_limit)

        events = []
        async for doc in ai_usage_col.find({}).sort("timestamp", -1).limit(scan_limit):
            event_ts = _parse_ts(doc.get("timestamp"))
            if from_dt and (event_ts is None or event_ts < from_dt):
                continue
            if to_dt and (event_ts is None or event_ts >= to_dt):
                continue
            events.append({
                "id": str(doc.get("_id")),
                "timestamp": (event_ts.isoformat() if event_ts else doc.get("timestamp_iso") or doc.get("timestamp")),
                "feature": doc.get("feature"),
                "endpoint": doc.get("endpoint"),
                "provider": doc.get("provider", "google"),
                "model_family": doc.get("model_family", "gemini"),
                "model_name": doc.get("model_name"),
                "user_id": doc.get("user_id"),
                "user_email": doc.get("user_email"),
                "url": doc.get("url"),
                "ai_calls_estimate": doc.get("ai_calls_estimate", 0),
                "details": doc.get("details", {}),
            })
            if len(events) >= bounded_limit:
                break

        total_events = len(events)
        total_ai_calls = sum(int(e.get("ai_calls_estimate", 0) or 0) for e in events)
        unique_users = len({e.get("user_email") for e in events if e.get("user_email")})

        by_feature = {}
        by_model = {}
        by_model_family = {}
        by_user = {}
        for e in events:
            feature = e.get("feature") or "unknown"
            model = e.get("model_name") or "unknown"
            model_family = e.get("model_family") or "unknown"
            user = e.get("user_email") or "anonymous"
            calls = int(e.get("ai_calls_estimate", 0) or 0)

            by_feature[feature] = by_feature.get(feature, 0) + calls
            by_model[model] = by_model.get(model, 0) + calls
            by_model_family[model_family] = by_model_family.get(model_family, 0) + calls
            by_user[user] = by_user.get(user, 0) + calls

        top_users = [
            {"user_email": k, "ai_calls_estimate": v}
            for k, v in sorted(by_user.items(), key=lambda kv: kv[1], reverse=True)[:20]
        ]

        return {
            "success": True,
            "summary": {
                "total_events": total_events,
                "total_ai_calls_estimate": total_ai_calls,
                "unique_users": unique_users,
                "by_feature": by_feature,
                "by_model": by_model,
                "by_model_family": by_model_family,
                "top_users": top_users,
            },
            "recent": events,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/api/admin/ai-usage")
async def admin_clear_ai_usage(admin: dict = Depends(get_current_admin_user)):
    try:
        if ai_usage_col is None:
            return {"success": True, "deleted_count": 0}
        result = await ai_usage_col.delete_many({})
        return {"success": True, "deleted_count": int(result.deleted_count)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ==============================================================================
# PHASE 5 ROUTES
# ==============================================================================
@app.post("/api/phase5/generate-questions", response_model=Phase5QuestionsResponse)
async def api_phase5_generate_questions(
    req: Phase5QuestionsRequest,
    current_user: dict = Depends(get_current_user_optional),
):
    try:
        business_doc = None
        if current_user and businesses_col is not None:
            if req.business_id:
                try:
                    business_doc = await businesses_col.find_one({
                        "_id": ObjectId(req.business_id),
                        "user_id": current_user["id"],
                    })
                except Exception:
                    business_doc = None
            if business_doc is None and req.url:
                # business_id is frequently absent here (a stale/empty
                # activeBusiness.id on the frontend at call time — e.g. right
                # after switching businesses), even though the business is
                # genuinely already saved. Without this fallback, a saved
                # business with real category/location on file gets treated
                # as brand new and question generation fails outright asking
                # for context that already exists in the DB.
                normalized_domain = _normalize_site(req.url)
                if normalized_domain:
                    try:
                        business_doc = await businesses_col.find_one({
                            "user_id": current_user["id"],
                            "normalized_domain": normalized_domain,
                        })
                    except Exception:
                        business_doc = None

        def _first_text(*values):
            for value in values:
                text = str(value or "").strip()
                if text:
                    return text
            return ""

        business_context = {
            "name": _first_text(
                req.businessName,
                business_doc.get("businessName") if business_doc else "",
                business_doc.get("name") if business_doc else "",
                business_doc.get("normalized_domain") if business_doc else "",
            ),
            "category": _first_text(
                req.category,
                business_doc.get("category") if business_doc else "",
            ),
            "location": _first_text(
                req.location,
                business_doc.get("location") if business_doc else "",
            ),
            "description": _first_text(
                req.description,
                business_doc.get("businessDescription") if business_doc else "",
                business_doc.get("aiDescription") if business_doc else "",
                business_doc.get("description") if business_doc else "",
            ),
            "services": (
                req.services
                or (business_doc.get("services") if business_doc else [])
                or []
            ),
            "avoidQuestions": req.avoidQuestions or [],
            # G4: other places the business is tracked in - the local questions are split across them
            "extraLocations": (business_doc.get("extraLocations") if business_doc else None) or [],
            # L2: the kind of business and who it serves shape the questions
            "sub_type": _first_text(business_doc.get("sub_type") if business_doc else ""),
            "target_audience": _first_text(business_doc.get("target_audience") if business_doc else ""),
        }
        question_generation = _normalize_question_generation_settings(
            req.questionGeneration
            or (business_doc.get("questionGeneration") if business_doc else None)
        )
        print(
            "[Phase5] generate-questions requested mix "
            f"branded={question_generation['branded']} "
            f"non_branded={question_generation['nonBranded']} "
            f"local_seo={question_generation['localSeo']} "
            f"broad_seo={question_generation['broadSeo']}"
        )

        question_result = await generate_brand_questions(
            req.url,
            business_context=business_context,
            question_counts=question_generation,
            return_groups=True,
        )
        if isinstance(question_result, dict):
            questions = question_result.get("questions") or []
            question_groups = question_result.get("questionGroups") or {}
        else:
            questions = question_result or []
            question_groups = {}
        print(
            "[Phase5] generate-questions output groups "
            f"branded={len(question_groups.get('branded') or [])} "
            f"non_branded={len(question_groups.get('nonBranded') or [])} "
            f"local_seo={len(question_groups.get('localSeo') or [])} "
            f"broad_seo={len(question_groups.get('broadSeo') or [])} "
            f"total={len(questions or [])}"
        )
        configured_model = (os.getenv("PERPLEXITY_MODEL_PHASE5") or "sonar-pro").strip() or None
        await _log_ai_usage_event({
            "feature": "phase5_generate_questions",
            "endpoint": "/api/phase5/generate-questions",
            "url": req.url,
            "user_id": current_user.get("id") if current_user else None,
            "user_email": current_user.get("email") if current_user else None,
            "model_name": configured_model,
            "model_provider": "perplexity",
            "ai_calls_estimate": 1,
            "details": {
                "questions_count": len(questions or []),
                "branded_questions_count": question_generation["branded"],
                "non_branded_questions_count": question_generation["nonBranded"],
                "local_seo_questions_count": question_generation["localSeo"],
                "broad_seo_questions_count": question_generation["broadSeo"],
                "business_id": req.business_id,
                "has_saved_business_context": bool(business_doc),
                "has_category": bool(business_context.get("category")),
                "has_location": bool(business_context.get("location")),
            },
        })
        return {"questions": questions, "questionGroups": question_groups}
    except ValueError as e:
        # A real, fixable validation problem (e.g. missing saved category/
        # location) — 422, not 503. 503 means "the service itself is down,"
        # which this is not, and previously collapsed this into the exact
        # same status code as an actual AI-provider outage below, making
        # the two indistinguishable from the client side alone.
        print(f"[Phase5] generate-questions validation failed: {str(e)}")
        raise HTTPException(
            status_code=422,
            detail=str(e),
        )
    except Exception as e:
        # An unexpected failure (AI provider timeout/rate-limit, a parsing
        # bug, a DB hiccup, etc.) — genuinely 500, and logged with enough
        # detail to diagnose from server logs alone without re-reading this
        # source file after the fact.
        print(f"[Phase5] generate-questions unexpected failure for url={req.url!r}: {type(e).__name__}: {e}")
        traceback.print_exc()
        raise HTTPException(
            status_code=500,
            detail="Questions cannot be generated at this moment. Please try again.",
        )

@app.post("/api/phase5/analyze", response_model=Phase5AnalyzeResponse)
async def api_phase5_analyze(req: Phase5AnalyzeRequest, current_user: dict = Depends(get_current_user_optional)):
    try:
        # q.model_dump() turns the pydantic model into a dictionary
        questions_dicts = [q.model_dump() for q in req.questions]
        tasks = [_run_with_backoff(req.url, q, model_provider="perplexity") for q in questions_dicts]
        response_items = await asyncio.gather(*tasks)
        results = {
            item["id"]: item
            for item in response_items
            if isinstance(item, dict) and isinstance(item.get("id"), str)
        }
        configured_model = (os.getenv("PERPLEXITY_MODEL_PHASE5") or "sonar-pro").strip() or None
        await _log_ai_usage_event({
            "feature": "phase5_analyze_direct",
            "endpoint": "/api/phase5/analyze",
            "url": req.url,
            "user_id": current_user.get("id") if current_user else None,
            "user_email": current_user.get("email") if current_user else None,
            "model_name": configured_model,
            "model_provider": "perplexity",
            "ai_calls_estimate": max(1, len(questions_dicts)),
            "details": {
                "questions_count": len(questions_dicts),
            },
        })
        return {"results": results}
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/phase5/analyze-single", response_model=Phase5AnalyzeSingleResponse)
async def api_phase5_analyze_single(req: Phase5AnalyzeSingleRequest, current_user: dict = Depends(get_current_user_optional)):
    try:
        result = await analyze_single_question(req.url, req.question.model_dump(), model_provider="perplexity")
        configured_model = (os.getenv("PERPLEXITY_MODEL_PHASE5") or "sonar-pro").strip() or None
        await _log_ai_usage_event({
            "feature": "phase5_analyze_single",
            "endpoint": "/api/phase5/analyze-single",
            "url": req.url,
            "user_id": current_user.get("id") if current_user else None,
            "user_email": current_user.get("email") if current_user else None,
            "model_name": configured_model,
            "model_provider": "perplexity",
            "ai_calls_estimate": 1,
            "details": {
                "question_id": req.question.id,
            },
        })
        return result
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/phase5/rewrite-question")
async def api_phase5_rewrite_question(
    req: Phase5RewriteRequest,
    current_user: dict = Depends(get_current_user),
):
    """J8: rewrite one question in a more human tone. `rewritten` is None when the AI could not do it safely."""
    question = (req.question or "").strip()
    if not question or len(question) > 300:
        raise HTTPException(status_code=400, detail="Give one question to rewrite")
    rewritten = await rewrite_question_human(
        question,
        brand_name=req.businessName or "",
        category=req.category or "",
        location=req.location or "",
        branded=bool(req.branded),
    )
    return {"success": True, "rewritten": rewritten}


@app.post("/api/phase5/suggest-questions")
async def api_phase5_suggest_questions(
    req: Phase5SuggestRequest,
    current_user: dict = Depends(get_current_user),
):
    """J8: a handful of extra candidate questions in one quick call (not the full retry-heavy generation)."""
    if businesses_col is None:
        raise HTTPException(status_code=503, detail="business storage unavailable")
    try:
        business = await businesses_col.find_one({"_id": ObjectId(req.business_id), "user_id": current_user["id"]})
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid business ID format")
    if not business:
        raise HTTPException(status_code=404, detail="Business not found")
    context = {
        "name": business.get("businessName") or "",
        "category": business.get("category") or "",
        "sub_type": business.get("sub_type") or business.get("subType") or "",
        "location": business.get("location") or "",
        "description": business.get("businessDescription") or business.get("ai_description") or "",
        "services": business.get("services") if isinstance(business.get("services"), list) else [],
        "target_audience": business.get("target_audience") or business.get("targetAudience") or "",
    }
    questions = await suggest_extra_questions(context, [str(q)[:300] for q in req.existing[:60]], count=6)
    return {"success": True, "questions": questions}


# ---------------------------------------------------------------------------
# Admin: are the four AI models working, and in what condition?
# ---------------------------------------------------------------------------
_MODEL_CHECK_MIN_GAP_SECONDS = 20
_model_check_last_at = 0.0


async def _model_health_payload(live_by_provider: dict | None) -> dict:
    from utils import model_health as mh

    jobs = []
    if phase5_jobs_col is not None:
        cutoff = (datetime.utcnow() - timedelta(days=7)).isoformat() + "Z"
        cursor = phase5_jobs_col.find(
            {"job_type": "core", "model": "multi", "status": {"$in": ["completed", "incomplete"]}, "created_at": {"$gte": cutoff}},
            {"results": 1, "created_at": 1, "updated_at": 1},
        ).sort("created_at", -1).limit(30)
        jobs = await cursor.to_list(length=30)
    cards = [mh.build_card(p, (live_by_provider or {}).get(p), jobs) for p in mh.PROVIDERS]
    return {"success": True, "checked_jobs": len(jobs), "window_days": 7, "models": cards}


async def _stored_live_checks() -> dict:
    if model_health_col is None:
        return {}
    out = {}
    async for doc in model_health_col.find({}):
        doc.pop("_id", None)
        out[doc.get("provider")] = doc
    return out


@app.get("/api/admin/model-health")
async def admin_model_health(admin: dict = Depends(get_current_admin_user)):
    """The last live check (if any) plus how the real answers have gone in the last 7 days. Makes no AI calls."""
    return await _model_health_payload(await _stored_live_checks())


@app.post("/api/admin/model-health/check")
async def admin_model_health_check(admin: dict = Depends(get_current_admin_user)):
    """Run a live check now: a few tiny real calls to each model. At most one every 20 seconds."""
    global _model_check_last_at
    import time as _time
    from utils import model_health as mh

    now = _time.time()
    if now - _model_check_last_at < _MODEL_CHECK_MIN_GAP_SECONDS:
        return {**(await _model_health_payload(await _stored_live_checks())), "throttled": True}
    _model_check_last_at = now
    live = await mh.live_check_all()
    if model_health_col is not None:
        for provider, doc in live.items():
            try:
                await model_health_col.replace_one({"provider": provider}, doc, upsert=True)
            except Exception as e:
                print(f"[ModelHealth] could not store the check for {provider}: {e}")
    return await _model_health_payload(live)
