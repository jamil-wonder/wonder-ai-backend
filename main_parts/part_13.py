# This week's plan: the saved weekly jobs (agents/plan). A plan belongs to one completed check; the
# next check makes the next plan, carrying unfinished jobs over and never repeating ticked ones.
from agents.phase5.providers import _call_openai_chat_json as _plan_ask
from agents.plan.build import build_jobs as build_plan_jobs
from agents.plan.build import build_next as build_next_job
from agents.plan.quote import quote_email
from agents.plan.engine import TYPE_LABELS as PLAN_TYPE_LABELS
from agents.plan.monday import build_email as build_monday_email
from agents.plan.home import summary as home_summary, with_owner_addresses as home_addresses

_plan_locks: dict[str, asyncio.Lock] = {}


class PlanBuildRequest(BaseModel):
    retry: bool = False  # build again when the last attempt came out short


class PlanJobRequest(BaseModel):
    job_id: str
    done: bool | None = None
    draft_body: str | None = None
    part: str = "draft"  # which draft is being edited: "draft" or "social"


class PlanNextRequest(BaseModel):
    key: str


class PlanQuoteRequest(BaseModel):
    job_id: str
    name: str
    email: str
    phone: str = ""
    note: str = ""
    all_jobs: bool = False


async def _plan_business(business_id: str, current_user: dict) -> dict:
    if businesses_col is None or weekly_plans_col is None or phase5_jobs_col is None:
        raise HTTPException(status_code=503, detail="plan storage unavailable")
    try:
        oid = ObjectId(business_id)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid business ID format")
    business = await businesses_col.find_one({"_id": oid, "user_id": current_user["id"]})
    if not business:
        raise HTTPException(status_code=404, detail="Business not found")
    return business


async def _plan_latest_check(business_id: str) -> dict | None:
    return await phase5_jobs_col.find_one(
        {"business_id": business_id, "job_type": "core", "model": "multi", "status": "completed"},
        sort=[("created_at", -1)],
    )


async def _plan_latest(business_id: str) -> dict | None:
    return await weekly_plans_col.find_one({"business_id": business_id}, sort=[("created_at", -1)])


def _public_plan(doc: dict | None) -> dict | None:
    if not doc:
        return None
    jobs = [{**j, "type_label": PLAN_TYPE_LABELS.get(j.get("type"), "")} for j in doc.get("jobs") or []]
    return {
        "week_id": doc.get("week_id"),
        "created_at": doc.get("created_at"),
        "total_lost": doc.get("total_lost") or 0,
        "minutes": sum(int(j.get("minutes") or 0) for j in jobs),
        "done": sum(1 for j in jobs if j.get("done_at")),
        "jobs": jobs,
        "coming": [{"key": c.get("key"), "type": c.get("type"), "title": c.get("title")} for c in doc.get("coming") or []],
    }


async def _plan_state(business_id: str) -> dict:
    check = await _plan_latest_check(business_id)
    doc = await _plan_latest(business_id)
    lock = _plan_locks.get(business_id)
    if lock is not None and lock.locked():
        return {"status": "building", "plan": None}
    if check is None:
        return {"status": "ready" if doc else "no_check", "plan": _public_plan(doc)}
    if doc is None or doc.get("check_job_id") != check.get("job_id"):
        # a newer check than the plan: the old plan is still shown until the new one is built
        return {"status": "not_built", "plan": _public_plan(doc)}
    return {"status": "ready", "plan": _public_plan(doc)}


@app.get("/api/user/businesses/{business_id}/home")
async def api_home(business_id: str, current_user: dict = Depends(get_current_user)):
    """What Home shows: the score and the three numbers, and on a weekly check what moved."""
    business = await _plan_business(business_id, current_user)
    await _ensure_wonder_scores([business])
    history = [h for h in business.get("wonder_scores") or [] if isinstance(h, dict)]

    async def check_for(point: dict | None) -> dict | None:
        job_id = (point or {}).get("tracker_job_id")
        return await phase5_jobs_col.find_one({"job_id": job_id}) if job_id else None

    check = await check_for(history[-1] if history else None) or await _plan_latest_check(business_id)
    previous = await check_for(history[-2] if len(history) > 1 else None)
    finished = await _plan_finished_since(business_id, previous.get("created_at")) if previous else []
    out = home_summary(history, check, previous, finished, datetime.utcnow())
    if out is not None:
        out["market"] = _run_market_place(check.get("market_ladder"))
        out["ranking"] = home_addresses(out["ranking"], business.get("systemCompetitors"))
    return {"summary": out}


@app.get("/api/user/businesses/{business_id}/plan")
async def api_plan_get(business_id: str, current_user: dict = Depends(get_current_user)):
    await _plan_business(business_id, current_user)
    return await _plan_state(business_id)


async def _ensure_weekly_plan(business: dict, user: dict, retry: bool = False) -> dict | None:
    """The plan for the business's latest completed check, built if it isn't there yet
    (the Plan page, setup and the weekly run all come through here)."""
    business_id = str(business["_id"])
    lock = _plan_locks.setdefault(business_id, asyncio.Lock())
    async with lock:
        check = await _plan_latest_check(business_id)
        if check is None:
            return None
        previous = await _plan_latest(business_id)
        current = previous is not None and previous.get("check_job_id") == check.get("job_id")
        if current and not (retry and len(previous.get("jobs") or []) < 3):
            return previous
        done_ids: set[str] = set()
        done_questions: set[str] = set()
        async for old in weekly_plans_col.find({"business_id": business_id}, {"jobs": 1}):
            for job in old.get("jobs") or []:
                if job.get("done_at"):
                    done_ids.add(job.get("id"))
                    if job.get("type") == "content":
                        done_questions |= {t.get("id") for t in job.get("targets") or []}
        built = await build_plan_jobs(
            business, check, (previous or {}).get("jobs") or [], done_ids, done_questions, _plan_ask,
        )
        await weekly_plans_col.insert_one({
            "business_id": business_id, "user_id": user.get("id"), "week_id": _blog_week_id(datetime.now()),
            "check_job_id": check.get("job_id"), "total_lost": built["total_lost"], "jobs": built["jobs"],
            "coming": built.get("coming") or [],
            "created_at": datetime.utcnow().isoformat() + "Z",
        })
        print(f"[Plan] business={business_id} jobs={[j['id'] for j in built['jobs']]}")
        await _log_ai_usage_event({
            "feature": "weekly_plan", "endpoint": "/api/user/businesses/plan", "user_id": user.get("id"),
            "user_email": user.get("email"), "model_provider": "chatgpt",
            "ai_calls_estimate": sum(1 for j in built["jobs"] if j.get("draft") and j["type"] != "website"),
            "details": {"business_id": business_id, "jobs": len(built["jobs"])},
        })
        return await _plan_latest(business_id)


async def _plan_finished_since(business_id: str, since: str) -> list[dict]:
    """Jobs ticked off after `since` (the last check): the ones this email can report on."""
    finished: dict[str, dict] = {}
    async for doc in weekly_plans_col.find({"business_id": business_id}, {"jobs": 1}):
        for job in doc.get("jobs") or []:
            # stored times end in "Z" or not depending on the writer; compare without it
            if job.get("done_at") and str(job["done_at"]).rstrip("Z") > str(since or "").rstrip("Z"):
                finished[job["id"]] = job
    return sorted(finished.values(), key=lambda j: str(j["done_at"]))


async def send_monday_email(*, business: dict, user_doc: dict, scan_run_id: str, check: dict, previous_check: dict | None) -> bool | None:
    """The weekly email for a COMPLETE check. Returns None (nothing sent) when there is no
    finished score to report: the brief says never to send a partial email."""
    business_id = str(business["_id"])
    run = await scan_runs_col.find_one({"run_id": scan_run_id}) if scan_runs_col is not None else None
    score = (run or {}).get("wonder_score")
    to_email = str(user_doc.get("email") or business.get("user_email") or "")
    if not isinstance(score, (int, float)) or not to_email:
        return None
    fresh = await businesses_col.find_one({"_id": business["_id"]}) or business
    # the score the customer saw last: the history point before this run's
    earlier = [h for h in fresh.get("wonder_scores") or [] if h.get("run_id") != scan_run_id]
    previous_score = earlier[-1].get("score") if earlier and previous_check else None
    plan = None
    user = {"id": str(fresh.get("user_id") or ""), "email": to_email}
    for attempt in (1, 2):
        try:
            plan = await asyncio.wait_for(_ensure_weekly_plan(fresh, user), timeout=240)
            break
        except Exception as error:
            print(f"[Plan] weekly build failed (attempt {attempt}) business={business_id}: {type(error).__name__}: {error}")
    if plan is not None and plan.get("check_job_id") != check.get("job_id"):
        plan = None
    finished = await _plan_finished_since(business_id, (previous_check or {}).get("created_at")) if previous_check else []
    frontend_url = (os.getenv("FRONTEND_APP_URL") or "http://localhost:3000").rstrip("/")
    subject, html_body, text_body = build_monday_email(
        name=user_doc.get("name", ""), business_name=fresh.get("businessName") or "", score=float(score),
        previous_score=float(previous_score) if isinstance(previous_score, (int, float)) else None,
        current=check, previous=previous_check, jobs=(plan or {}).get("jobs") or [], finished=finished,
        plan_url=f"{frontend_url}/plan?business={business_id}", settings_url=f"{frontend_url}/settings?tab=account",
    )
    return await send_email(to_email, subject, html_body, text_body)


@app.post("/api/user/businesses/{business_id}/plan")
async def api_plan_build(business_id: str, request: PlanBuildRequest, current_user: dict = Depends(get_current_user)):
    business = await _plan_business(business_id, current_user)
    if await _plan_latest_check(business_id) is None:
        raise HTTPException(status_code=409, detail="Your first check needs to finish before we can write your plan.")
    await _ensure_weekly_plan(business, current_user, retry=request.retry)
    return await _plan_state(business_id)


@app.post("/api/user/businesses/{business_id}/plan/job")
async def api_plan_job(business_id: str, request: PlanJobRequest, current_user: dict = Depends(get_current_user)):
    """Tick a job off (or undo it), or save the owner's edit of its draft."""
    await _plan_business(business_id, current_user)
    doc = await _plan_latest(business_id)
    jobs = (doc or {}).get("jobs") or []
    job = next((j for j in jobs if j.get("id") == request.job_id), None)
    if job is None:
        raise HTTPException(status_code=404, detail="That job isn't in your current plan.")
    now_iso = datetime.utcnow().isoformat() + "Z"
    part = "social" if request.part == "social" else "draft"
    if request.draft_body is not None and job.get(part):
        body = request.draft_body.strip()[:20000]
        if not body:
            raise HTTPException(status_code=422, detail="The draft can't be empty.")
        job[part] = {**job[part], "body": body, "fill_in": plan_placeholders(body)}
    if request.done is not None:
        job["done_at"] = now_iso if request.done else None
    await weekly_plans_col.update_one({"_id": doc["_id"]}, {"$set": {"jobs": jobs, "updated_at": now_iso}})
    if request.done:
        # the same record the weekly email uses to say what a finished job did
        await api_business_action_complete(
            business_id, ActionCompleteRequest(action_id=job["id"], title=job["instruction"], category=job["type"]), current_user,
        )
    elif request.done is False:
        await businesses_col.update_one({"_id": ObjectId(business_id)}, {"$pull": {"completedActions": {"action_id": job["id"]}}})
    return await _plan_state(business_id)


@app.post("/api/user/businesses/{business_id}/plan/next")
async def api_plan_next(business_id: str, request: PlanNextRequest, current_user: dict = Depends(get_current_user)):
    """"Want to get ahead?": once this week's jobs are all done, write one of next week's now."""
    await _plan_business(business_id, current_user)
    lock = _plan_locks.setdefault(business_id, asyncio.Lock())
    async with lock:
        business = await _plan_business(business_id, current_user)
        doc = await _plan_latest(business_id)
        jobs = (doc or {}).get("jobs") or []
        item = next((c for c in (doc or {}).get("coming") or [] if c.get("key") == request.key), None)
        if item is None:
            raise HTTPException(status_code=404, detail="That job isn't coming up any more.")
        if any(not j.get("done_at") for j in jobs):
            raise HTTPException(status_code=409, detail="Finish this week's jobs first.")
        check = await _plan_latest_check(business_id)
        done_ids = {j["id"] for j in jobs if j.get("done_at")}
        job = await build_next_job(business, check, item, jobs, done_ids, _plan_ask) if check else None
        if job is None:
            raise HTTPException(status_code=502, detail="We couldn't write that job just now. Please try again.")
        await weekly_plans_col.update_one({"_id": doc["_id"]}, {"$set": {
            "jobs": jobs + [job], "coming": [c for c in doc["coming"] if c.get("key") != request.key],
            "updated_at": datetime.utcnow().isoformat() + "Z",
        }})
    return await _plan_state(business_id)


QUOTES_PER_DAY = 5


@app.post("/api/user/businesses/{business_id}/plan/quote")
async def api_plan_quote(business_id: str, request: PlanQuoteRequest, current_user: dict = Depends(get_current_user)):
    """"Rather we did this for you?": the enquiry is saved and emailed to the agency team.
    "We've got it" is only said when that email really went."""
    business = await _plan_business(business_id, current_user)
    if quote_enquiries_col is None:
        raise HTTPException(status_code=503, detail="enquiry storage unavailable")
    jobs = (await _plan_latest(business_id) or {}).get("jobs") or []
    job = next((j for j in jobs if j.get("id") == request.job_id), None)
    if job is None:
        raise HTTPException(status_code=404, detail="That job isn't in your current plan.")
    name = " ".join(request.name.split())[:120]
    email = request.email.strip().lower()[:200]
    if not name:
        raise HTTPException(status_code=422, detail="Please add your name.")
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        raise HTTPException(status_code=422, detail="Please check your email address.")
    since = (datetime.utcnow() - timedelta(days=1)).isoformat()
    if await quote_enquiries_col.count_documents({"business_id": business_id, "created_at": {"$gt": since}}) >= QUOTES_PER_DAY:
        raise HTTPException(status_code=429, detail="We've already had a few enquiries from you today. We'll be in touch.")
    wanted = [job] + ([j for j in jobs if j is not job and not j.get("done_at")] if request.all_jobs else [])
    enquiry = {
        "business_id": business_id, "user_id": current_user["id"], "business_name": business.get("businessName"),
        "website": business.get("url"), "name": name, "email": email, "phone": " ".join(request.phone.split())[:60],
        "note": request.note.strip()[:2000], "jobs": [{"id": j["id"], "instruction": j["instruction"]} for j in wanted],
        "emailed": False, "created_at": datetime.utcnow().isoformat(),
    }
    saved = await quote_enquiries_col.insert_one(enquiry)
    sent = False
    if CONTACT_NOTIFY_EMAIL:
        subject, html_body, text_body = quote_email(enquiry)
        sent = await send_email(CONTACT_NOTIFY_EMAIL, subject, html_body, text_body, reply_to=email)
    if not sent:
        raise HTTPException(status_code=502, detail="We couldn't send your enquiry just now. Please try again, or use Help to send us a message.")
    await quote_enquiries_col.update_one({"_id": saved.inserted_id}, {"$set": {"emailed": True}})
    return {"success": True}

