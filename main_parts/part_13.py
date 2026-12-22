# This week's plan: the saved weekly jobs (agents/plan). A plan belongs to one completed check; the
# next check makes the next plan, carrying unfinished jobs over and never repeating ticked ones.
from agents.phase5.providers import _call_openai_chat_json as _plan_ask
from agents.plan.build import build_jobs as build_plan_jobs
from agents.plan.build import build_next as build_next_job
from agents.plan.quote import quote_email
from agents.plan.build import rival_names as plan_rival_names
from agents.plan import questions_view
from agents import account_delete
from agents.plan import website_view
from agents.phase5.held import late_note as held_late_note, left_out as held_left_out
from agents.plan import past as plan_past
from agents.plan import standings as plan_standings
from agents.plan.standings import named_ladder as plan_named_ladder
from agents.plan.score_email import build as build_score_email
from agents.plan.engine import host as plan_host
from agents.plan.engine import TYPE_LABELS as PLAN_TYPE_LABELS, retitled as plan_retitled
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
    jobs = [{**plan_retitled(j, [(j.get("draft") or {}).get("body") or ""]), "type_label": PLAN_TYPE_LABELS.get(j.get("type"), "")}
            for j in doc.get("jobs") or []]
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
        out["market"] = _run_market_place(plan_named_ladder(check))
        latest_health = website_view.view(business.get("latest_scrape_result"), [], [], business.get("category") or "", business.get("sub_type") or "")["health"]
        if latest_health is not None:
            out["health"] = latest_health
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
        late_note=" ".join(x for x in (
            (held_left_out(check.get("run_health")) or {}).get("message", ""),
            held_late_note((run or {}).get("held_for"), (run or {}).get("created_at"), (run or {}).get("completed_at")),
        ) if x),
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


async def _shown_check(business: dict) -> dict | None:
    """The check Home is showing: the one behind the latest score, else the latest completed one."""
    history = [h for h in business.get("wonder_scores") or [] if isinstance(h, dict)]
    job_id = history[-1].get("tracker_job_id") if history else None
    check = await phase5_jobs_col.find_one({"job_id": job_id}) if job_id else None
    return check or await _plan_latest_check(str(business["_id"]))


@app.get("/api/user/businesses/{business_id}/questions")
async def api_questions(business_id: str, current_user: dict = Depends(get_current_user)):
    business = await _plan_business(business_id, current_user)
    check = await _shown_check(business)
    if check is None:
        return {"checked_at": None, "questions": [], "named": 0, "total": 0, "planned": False}
    out = questions_view.question_list(check, business.get("trackedQuestions") or [])
    jobs = (await _plan_latest(business_id) or {}).get("jobs") or []
    missed = {q["id"] for q in out["questions"] if not q["named_by"]}
    # "Your plan goes after these" is only said when a job really targets a missed question
    out["planned"] = any(str(t.get("id")) in missed for j in jobs for t in j.get("targets") or [])
    for item in out["questions"]:
        changed = questions_view.saved_text(business.get("trackedQuestions") or [], item["id"])
        item["next_text"] = changed if changed and changed != item["text"] else ""
    out["checked_at"] = check.get("updated_at") or check.get("created_at")
    return out


@app.get("/api/user/businesses/{business_id}/questions/{question_id}")
async def api_question_detail(business_id: str, question_id: str, current_user: dict = Depends(get_current_user)):
    business = await _plan_business(business_id, current_user)
    check = await _shown_check(business)
    names, _ = plan_rival_names(business, check) if check else ([], set())
    mine = str(business.get("businessName") or "").strip().lower()
    jobs = (await _plan_latest(business_id) or {}).get("jobs") or []
    out = questions_view.question_detail(
        check, business.get("trackedQuestions") or [], question_id, plan_host(business.get("url") or ""),
        [n for n in names if n.lower() != mine], [plan_retitled(j, []) for j in jobs],
    ) if check else None
    if out is None:
        raise HTTPException(status_code=404, detail="That question isn't in your latest check.")
    changed = questions_view.saved_text(business.get("trackedQuestions") or [], question_id)
    out["next_text"] = changed if changed and changed != out["text"] else ""
    out["saved_text"] = changed
    out["checked_at"] = check.get("updated_at") or check.get("created_at")
    return out



@app.get("/api/user/businesses/{business_id}/plan/weeks")
async def api_plan_weeks(business_id: str, current_user: dict = Depends(get_current_user)):
    """Past weeks: one plan per check (a rebuilt plan replaces the earlier one for the same check)."""
    business = await _plan_business(business_id, current_user)
    by_check: dict[str, dict] = {}
    async for doc in weekly_plans_col.find({"business_id": business_id}).sort("created_at", 1):
        by_check[doc.get("check_job_id")] = doc
    plans = sorted(by_check.values(), key=lambda d: str(d.get("created_at")))
    ids = [p.get("check_job_id") for p in plans if p.get("check_job_id")]
    checks = {c["job_id"]: c async for c in phase5_jobs_col.find({"job_id": {"$in": ids}}, {"job_id": 1, "created_at": 1, "questions": 1, "results": 1})}
    scores = {h.get("tracker_job_id"): h.get("score") for h in business.get("wonder_scores") or []
              if isinstance(h, dict) and h.get("tracker_job_id") and isinstance(h.get("score"), (int, float))}
    return {"weeks": plan_past.weeks(plans, checks, scores)}


async def send_first_score_email(*, user_doc: dict, business_id: str, business_name: str, score, check_job_id) -> bool:
    """'Your score is ready' (DEM1), after a business's first complete check. Waits for the plan so it
    can name the first job; without a plan it leaves that line out rather than guess."""
    to_email = (user_doc or {}).get("email") or ""
    check = await phase5_jobs_col.find_one({"job_id": check_job_id}) if check_job_id and phase5_jobs_col is not None else None
    if not to_email or check is None or not isinstance(score, (int, float)):
        return False
    from agents.plan.monday import _named_by
    asked = [r for r in (check.get("results") or {}).values() if _named_by(r)[0]]
    named = sum(1 for r in asked if _named_by(r)[1])
    first_job = ""
    try:
        business = await businesses_col.find_one({"_id": ObjectId(business_id)})
        user = {"id": str(user_doc.get("_id")), "email": to_email}
        plan = await asyncio.wait_for(_ensure_weekly_plan(business, user), timeout=240) if business else None
        if plan and plan.get("check_job_id") == check_job_id and plan.get("jobs"):
            first_job = plan_retitled(plan["jobs"][0], []).get("instruction") or ""
    except Exception as e:
        print(f"[Email] score-ready: no plan yet for {business_id}: {type(e).__name__}")
    frontend_url = (os.getenv("FRONTEND_APP_URL") or "http://localhost:3000").rstrip("/")
    subject, html_body, text_body = build_score_email(
        name=user_doc.get("name", ""), business_name=business_name, score=float(score), named=named, total=len(asked),
        first_job=first_job, plan_url=f"{frontend_url}/setup?ready={business_id}",
        settings_url=f"{frontend_url}/settings?tab=account",
        left_out_note=(held_left_out(check.get("run_health")) or {}).get("message", ""),
    )
    return await send_email(to_email, subject, html_body, text_body, reply_to=CONTACT_NOTIFY_EMAIL)


@app.get("/api/user/businesses/{business_id}/competitors")
async def api_competitors(business_id: str, current_user: dict = Depends(get_current_user)):
    """The Competitors page: who is named in how many questions, and where they are and you aren't."""
    business = await _plan_business(business_id, current_user)
    check = await _shown_check(business)
    ladder = plan_named_ladder(check)
    if not ladder["measured"]:
        return {"rows": [], "missed": [], "total": 0, "checked_at": (check or {}).get("created_at")}
    rows = home_addresses([{"domain": r.get("domain") or "", "name": r.get("name"), "is_user": bool(r.get("is_user")),
                            "named": r["named"]} for r in ladder["rows"]], business.get("systemCompetitors"))
    own = plan_host(business.get("url") or "")
    for row in rows:
        if row["is_user"]:
            row["name"] = business.get("businessName") or row["name"]
    jobs = (await _plan_latest(business_id) or {}).get("jobs") or []
    missed = plan_standings.missed_to_rivals(check, ladder["rows"], jobs)
    for item in missed:
        item["sources"] = [s["label"] for s in questions_view.sources_of({"sources": item.pop("raw_sources")}, own)][:3]
    return {"rows": rows, "missed": missed, "total": ladder["rows"][0]["total"], "checked_at": check.get("created_at")}


class AccountDeleteRequest(BaseModel):
    confirm_email: str


@app.delete("/api/user/account")
async def api_delete_account(request: AccountDeleteRequest, current_user: dict = Depends(get_current_user)):
    """Settings > Delete my account. The owner types their sign-in email to confirm."""
    if users_col is None or businesses_col is None:
        raise HTTPException(status_code=503, detail="account storage unavailable")
    if current_user.get("role") == "admin":
        raise HTTPException(status_code=403, detail="Admin accounts can't be deleted here.")
    email = str(current_user.get("email") or "").strip().lower()
    if not email or request.confirm_email.strip().lower() != email:
        raise HTTPException(status_code=400, detail="That isn't your sign-in email.")
    collections = {name: globals().get(name) for name in [*account_delete.OWNED, "users_col", "businesses_col"]}
    await account_delete.delete_account(collections, str(current_user["id"]), ObjectId(str(current_user["id"])))
    return {"deleted": True}


@app.get("/api/user/businesses/{business_id}/website")
async def api_website(business_id: str, current_user: dict = Depends(get_current_user)):
    """The Website page: health with the lines it is made of, and each AI's own description."""
    business = await _plan_business(business_id, current_user)
    plan = await _plan_latest(business_id) or {}
    out = website_view.view(business.get("latest_scrape_result"), plan.get("jobs") or [], plan.get("coming") or [], business.get("category") or "", business.get("sub_type") or "")
    insights = (business.get("latest_analysis") or {}).get("insights") or []
    out["descriptions"] = [i.get("raw") for i in insights if isinstance(i, dict) and isinstance(i.get("raw"), dict)]
    out["checked_at"] = business.get("latest_phase1_at")
    return out


class QuestionChangeRequest(BaseModel):
    text: str


@app.put("/api/user/businesses/{business_id}/questions/{question_id}")
async def api_change_question(business_id: str, question_id: str, request: QuestionChangeRequest, current_user: dict = Depends(get_current_user)):
    """"Change this question": rewords one saved question. The next check asks the new wording."""
    business = await _plan_business(business_id, current_user)
    tracked, problem = questions_view.change_question(business.get("trackedQuestions") or [], question_id, request.text)
    if problem:
        raise HTTPException(status_code=422, detail=problem)
    await businesses_col.update_one(
        {"_id": business["_id"], "user_id": current_user["id"]},
        {"$set": {"trackedQuestions": tracked, "updated_at": datetime.utcnow().isoformat() + "Z"}},
    )
    return {"saved_text": questions_view.saved_text(tracked, question_id)}

