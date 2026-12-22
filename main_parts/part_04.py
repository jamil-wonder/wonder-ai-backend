# Generated from the former backend/main.py lines 1271-1673.
#
# Neither signup nor login issues a token directly anymore. Both end the
# same way: an OTP gets emailed, and POST /api/auth/otp/verify is the only
# place a JWT actually gets minted. This means there is no such thing as an
# authenticated-but-unverified session — you cannot hold a valid token
# without having proven you can receive mail at that address, whether that
# proof happened at signup or (for 2FA purposes) on every subsequent login.
@app.post("/api/auth/signup", response_model=OtpRequiredResponse)
async def api_signup(user: UserCreate):
    try:
        # Reject disposable/throwaway providers and addresses whose domain
        # can't actually receive mail, on top of EmailStr's format-only check.
        normalized_email = validate_signup_email(user.email)
        # H4: same password rules as the reset flow (8+ characters, not only spaces, bcrypt's 72-byte limit)
        password_issue = pwreset.password_problem(user.password)
        if password_issue:
            raise HTTPException(status_code=422, detail=password_issue)

        existing_user = await users_col.find_one({"email": normalized_email})
        if existing_user:
            raise HTTPException(status_code=400, detail="Email already registered")

        total_users = await users_col.count_documents({})
        assigned_role = "admin" if total_users == 0 else "user"

        hashed_password = get_password_hash(user.password)
        new_user = {
            "name": user.name,
            "email": normalized_email,
            "hashed_password": hashed_password,
            "password_changed_at": datetime.utcnow().isoformat(),
            "role": assigned_role,
            "status": "active",
            "email_verified": False,
            "created_at": datetime.utcnow().isoformat()
        }

        result = await users_col.insert_one(new_user)
        user_id = str(result.inserted_id)

        sent = await send_verification_email(normalized_email, user.name, user_id, purpose="signup")
        if not sent:
            # Don't leave a stuck, unreachable account behind — if we can't
            # even send the first code, there's no way for them to ever get
            # in, so surface that clearly instead of a silent dead end.
            raise HTTPException(
                status_code=502,
                detail="Account created, but the verification email couldn't be sent. Try again shortly, or contact support.",
            )

        return OtpRequiredResponse(
            email=normalized_email,
            message="We sent a verification code to your email.",
        )

    except HTTPException:
        raise
    except Exception as e:
        print(f"[API] ERROR during signup: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail="Internal server error")


@app.post("/api/auth/login", response_model=OtpRequiredResponse)
async def api_login(request: LoginRequest):
    try:
        user = await users_col.find_one({"email": request.email})
        if not user:
            raise HTTPException(status_code=401, detail="Invalid email or password")

        if not verify_password(request.password, user["hashed_password"]):
            raise HTTPException(status_code=401, detail="Invalid email or password")

        if user.get("status") == "banned":
            raise HTTPException(status_code=403, detail="Your account has been restricted.")

        user_id = str(user["_id"])
        sent = await send_verification_email(user.get("email", ""), user.get("name", ""), user_id, purpose="login")
        if not sent:
            raise HTTPException(
                status_code=502,
                detail="Couldn't send a sign-in code right now. Try again shortly.",
            )

        return OtpRequiredResponse(
            email=user["email"],
            message="We sent a sign-in code to your email.",
        )

    except HTTPException:
        raise
    except Exception as e:
        print(f"[API] ERROR during login: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail="Internal server error")


@app.post("/api/auth/otp/verify", response_model=Token)
async def api_otp_verify(request: OtpVerifyRequest):
    if email_verifications_col is None:
        raise HTTPException(status_code=503, detail="Verification storage unavailable")

    email = (request.email or "").strip().lower()
    code = (request.code or "").strip()
    if not email or not code:
        raise HTTPException(status_code=400, detail="Email and code are required")

    user = await users_col.find_one({"email": email})
    if not user:
        raise HTTPException(status_code=400, detail="Incorrect code")
    user_id = str(user["_id"])

    now = datetime.utcnow()
    record = await email_verifications_col.find_one(
        {"user_id": user_id, "used_at": None, "expires_at": {"$gt": now}},
        sort=[("created_at", -1)],
    )
    if not record:
        raise HTTPException(status_code=400, detail="No pending code for this email — request a new one.")

    if record.get("attempts", 0) >= EMAIL_OTP_MAX_ATTEMPTS:
        await email_verifications_col.update_one({"_id": record["_id"]}, {"$set": {"used_at": now}})
        raise HTTPException(status_code=429, detail="Too many incorrect attempts — request a new code.")

    code_hash = hashlib.sha256(code.encode("utf-8")).hexdigest()
    if code_hash != record.get("code_hash"):
        updated = await email_verifications_col.find_one_and_update(
            {"_id": record["_id"]},
            {"$inc": {"attempts": 1}},
            return_document=ReturnDocument.AFTER,
        )
        remaining = max(0, EMAIL_OTP_MAX_ATTEMPTS - (updated.get("attempts", 0) if updated else EMAIL_OTP_MAX_ATTEMPTS))
        raise HTTPException(status_code=400, detail=f"Incorrect code. {remaining} attempt(s) left.")

    await email_verifications_col.update_one({"_id": record["_id"]}, {"$set": {"used_at": now}})

    if user.get("status") == "banned":
        raise HTTPException(status_code=403, detail="Your account has been restricted.")

    # Receiving and entering this code is proof of ownership regardless of
    # whether it was sent for signup or a routine login — mark verified
    # either way so an old unverified account gets cleared the first time
    # its owner successfully logs back in, not just at original signup.
    await users_col.update_one({"_id": ObjectId(user_id)}, {"$set": {"email_verified": True}})

    # Welcome email fires exactly once per account — only when the OTP
    # being verified was the one sent by signup, never on a routine login's
    # 2FA code (send_verification_email tags each record with its purpose
    # at send time; see api_signup). Fire-and-forget so a slow SMTP send
    # never delays the login response.
    if record.get("purpose") == "signup":
        asyncio.create_task(send_welcome_email(user["email"], user.get("name", "")))

    access_token_expires = timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    access_token = create_access_token(
        data={"sub": user["email"], "id": user_id}, expires_delta=access_token_expires
    )
    user_response = UserResponse(
        id=user_id,
        name=user.get("name", ""),
        email=user["email"],
        created_at=user.get("created_at", datetime.utcnow().isoformat()),
        role=user.get("role", "user"),
        status=user.get("status", "active"),
        email_verified=True,
        notify_scan_complete=user.get("notify_scan_complete", True),
    )
    return Token(access_token=access_token, token_type="bearer", user=user_response)


# C10 (decided 16 Dec): sign-up happens during the wait for the first score, not before the welcome
# screen. Setup runs on a guest account (no email yet); "Save your score and get your plan" turns that same
# account into a real one, so nothing collected is lost. A guest can't sign back in (it has no password
# anyone knows), so it is only ever a way to start.
GUEST_EMAIL_DOMAIN = "guest.wonderscore.invalid"
GUEST_PER_HOUR = int(os.getenv("GUEST_ACCOUNTS_PER_IP_PER_HOUR", "6"))
_guest_starts: dict = {}


def is_guest_email(email: str) -> bool:
    return str(email or "").lower().endswith("@" + GUEST_EMAIL_DOMAIN)


@app.post("/api/auth/guest", response_model=Token)
async def api_guest_start(request: Request):
    ip = _get_public_client_ip(request)
    now = time.time()
    recent = [t for t in _guest_starts.get(ip, []) if now - t < 3600]
    if len(recent) >= GUEST_PER_HOUR:
        raise HTTPException(status_code=429, detail="Too many new checks started from this connection. Please try again later.")
    _guest_starts[ip] = recent + [now]
    guest_id = uuid.uuid4().hex
    email = f"guest-{guest_id}@{GUEST_EMAIL_DOMAIN}"
    doc = {
        "name": "",
        "email": email,
        "hashed_password": get_password_hash(uuid.uuid4().hex + uuid.uuid4().hex),
        "role": "user",
        "status": "active",
        "email_verified": False,
        "is_guest": True,
        "created_at": datetime.utcnow().isoformat(),
    }
    result = await users_col.insert_one(doc)
    user_id = str(result.inserted_id)
    token = create_access_token(data={"sub": email, "id": user_id}, expires_delta=timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES))
    return Token(
        access_token=token, token_type="bearer",
        user=UserResponse(id=user_id, name="", email=email, created_at=doc["created_at"], role="user", status="active",
                          email_verified=False, is_guest=True),
    )


@app.post("/api/auth/claim", response_model=OtpRequiredResponse)
async def api_guest_claim(request: ClaimRequest, current_user: dict = Depends(get_current_user)):
    """A guest gives a name, email and password; a code is emailed, and /api/auth/otp/verify finishes it
    on the same account, so the business and the check already running are kept."""
    user_doc = await users_col.find_one({"_id": ObjectId(current_user["id"])})
    if not user_doc or not user_doc.get("is_guest"):
        raise HTTPException(status_code=400, detail="This account is already set up.")
    normalized_email = validate_signup_email(request.email)
    password_issue = pwreset.password_problem(request.password)
    if password_issue:
        raise HTTPException(status_code=422, detail=password_issue)
    if await users_col.find_one({"email": normalized_email}):
        raise HTTPException(status_code=400, detail="Email already registered")
    await users_col.update_one(
        {"_id": user_doc["_id"]},
        {"$set": {"name": request.name.strip(), "email": normalized_email, "hashed_password": get_password_hash(request.password),
                  "password_changed_at": datetime.utcnow().isoformat(), "email_verified": False, "is_guest": False,
                  "claimed_at": datetime.utcnow().isoformat()}},
    )
    if not await send_verification_email(normalized_email, request.name, current_user["id"], purpose="signup"):
        raise HTTPException(status_code=502, detail="We couldn't send the code just now. Try again shortly.")
    return OtpRequiredResponse(email=normalized_email, message="We sent a verification code to your email.")


@app.post("/api/auth/otp/resend")
async def api_otp_resend(request: OtpResendRequest):
    if email_verifications_col is None:
        raise HTTPException(status_code=503, detail="Verification storage unavailable")

    email = (request.email or "").strip().lower()
    if not email:
        raise HTTPException(status_code=400, detail="Email is required")

    user = await users_col.find_one({"email": email})
    if not user:
        # Don't reveal whether this email has an account — same response
        # shape either way.
        return {"success": True, "message": "If that email has a pending code, a new one was sent."}

    user_id = str(user["_id"])
    cooldown_cutoff = datetime.utcnow() - timedelta(seconds=EMAIL_VERIFICATION_RESEND_COOLDOWN_SECONDS)
    recent = await email_verifications_col.find_one({
        "user_id": user_id,
        "created_at": {"$gt": cooldown_cutoff},
    })
    if recent:
        raise HTTPException(status_code=429, detail="Please wait a bit before requesting another code")

    sent = await send_verification_email(email, user.get("name", ""), user_id, purpose="resend")
    if not sent:
        raise HTTPException(
            status_code=502,
            detail="Couldn't send the code — the mail server rejected it or isn't configured. Try again shortly.",
        )
    return {"success": True, "message": "A new code was sent"}


@app.post("/api/auth/handoff")
async def api_auth_handoff(current_user: dict = Depends(get_current_user)):
    if auth_handoffs_col is None:
        raise HTTPException(status_code=503, detail="Auth handoff storage unavailable")

    code = secrets.token_urlsafe(48)
    code_hash = hashlib.sha256(code.encode("utf-8")).hexdigest()
    now = datetime.utcnow()
    expires_at = now + timedelta(minutes=5)
    await auth_handoffs_col.insert_one({
        "code_hash": code_hash,
        "user_id": current_user["id"],
        "user_email": current_user.get("email"),
        "created_at": now,
        "expires_at": expires_at,
        "used_at": None,
    })
    return {
        "code": code,
        "expires_at": expires_at.isoformat() + "Z",
    }


@app.post("/api/auth/handoff/exchange", response_model=Token)
async def api_auth_handoff_exchange(request: AuthHandoffExchangeRequest):
    if auth_handoffs_col is None:
        raise HTTPException(status_code=503, detail="Auth handoff storage unavailable")

    code = (request.code or "").strip()
    if not code:
        raise HTTPException(status_code=400, detail="Missing handoff code")

    code_hash = hashlib.sha256(code.encode("utf-8")).hexdigest()
    now = datetime.utcnow()
    handoff = await auth_handoffs_col.find_one_and_update(
        {
            "code_hash": code_hash,
            "used_at": None,
            "expires_at": {"$gt": now},
        },
        {"$set": {"used_at": now}},
        return_document=ReturnDocument.AFTER,
    )
    if not handoff:
        raise HTTPException(status_code=401, detail="Invalid or expired handoff code")

    try:
        user = await users_col.find_one({"_id": ObjectId(handoff["user_id"])})
    except Exception:
        user = None
    if not user:
        raise HTTPException(status_code=401, detail="User for handoff no longer exists")
    if user.get("status") == "banned":
        raise HTTPException(status_code=403, detail="Your account has been restricted.")

    user_id = str(user["_id"])
    access_token_expires = timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    access_token = create_access_token(
        data={"sub": user["email"], "id": user_id}, expires_delta=access_token_expires
    )
    user_response = UserResponse(
        id=user_id,
        name=user.get("name", ""),
        email=user["email"],
        created_at=user.get("created_at", datetime.utcnow().isoformat()),
        role=user.get("role", "user"),
        status=user.get("status", "active"),
        notify_scan_complete=user.get("notify_scan_complete", True),
    )
    return Token(access_token=access_token, token_type="bearer", user=user_response)


@app.get("/api/user/profile", response_model=UserResponse)
async def api_user_profile(current_user: dict = Depends(get_current_user)):
    user = await users_col.find_one({"_id": ObjectId(current_user["id"])})
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    # Sliding expiration: there's no separate refresh-token flow, so instead
    # every successful profile check (the frontend calls this on every app
    # load/tab reopen) quietly re-mints a fresh 7-day token. An actively
    # used session effectively never hits the hard expiry and never gets
    # bounced to OTP — only someone who doesn't open the app at all for 7
    # straight days does. The frontend swaps this in when present.
    fresh_token = create_access_token(
        data={"sub": user["email"], "id": str(user["_id"])},
        expires_delta=timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES),
    )

    return UserResponse(
        id=str(user["_id"]),
        name=user.get("name", ""),
        email=user.get("email", ""),
        created_at=user.get("created_at", datetime.utcnow().isoformat()),
        role=user.get("role", "user"),
        status=user.get("status", "active"),
        email_verified=user.get("email_verified", False),
        is_guest=bool(user.get("is_guest")),
        notify_scan_complete=user.get("notify_scan_complete", True),
        password_changed_at=str(user.get("password_changed_at") or "") or None,
        access_token=fresh_token,
    )


@app.put("/api/user/profile", response_model=UserResponse)
async def api_user_profile_update(request: UserProfileUpdateRequest, current_user: dict = Depends(get_current_user)):
    name = (request.name or "").strip()
    email = (request.email or "").strip().lower()

    if not name:
        raise HTTPException(status_code=400, detail="Name is required")
    if not email:
        raise HTTPException(status_code=400, detail="Email is required")

    current = await users_col.find_one({"_id": ObjectId(current_user["id"])})
    email_changed = bool(current) and current.get("email") != email

    # Only run the (network-cost) deliverability/disposable-domain check
    # when the email is actually changing — no need to re-validate an
    # address that was already accepted, on every unrelated profile save.
    if email_changed:
        email = validate_signup_email(email)

    existing = await users_col.find_one({"email": email})
    if existing and str(existing.get("_id")) != current_user["id"]:
        raise HTTPException(status_code=400, detail="Email already in use")

    update_fields = {
        "name": name,
        "email": email,
        "updated_at": datetime.utcnow().isoformat(),
    }
    if email_changed:
        update_fields["email_verified"] = False

    updated = await users_col.find_one_and_update(
        {"_id": ObjectId(current_user["id"])},
        {"$set": update_fields},
        return_document=ReturnDocument.AFTER,
    )

    if not updated:
        raise HTTPException(status_code=404, detail="User not found")

    if email_changed:
        try:
            await send_verification_email(email, name, current_user["id"])
        except Exception as e:
            print(f"[API] Failed to send verification email to {email}: {e}")

    return UserResponse(
        id=str(updated["_id"]),
        name=updated.get("name", ""),
        email=updated.get("email", ""),
        created_at=updated.get("created_at", datetime.utcnow().isoformat()),
        role=updated.get("role", "user"),
        status=updated.get("status", "active"),
        email_verified=updated.get("email_verified", False),
        notify_scan_complete=updated.get("notify_scan_complete", True),
    )


@app.put("/api/user/notification-preferences", response_model=UserResponse)
async def api_update_notification_preferences(
    request: NotificationPreferencesUpdateRequest,
    current_user: dict = Depends(get_current_user),
):
    updated = await users_col.find_one_and_update(
        {"_id": ObjectId(current_user["id"])},
        {"$set": {"notify_scan_complete": bool(request.notify_scan_complete)}},
        return_document=ReturnDocument.AFTER,
    )
    if not updated:
        raise HTTPException(status_code=404, detail="User not found")

    return UserResponse(
        id=str(updated["_id"]),
        name=updated.get("name", ""),
        email=updated.get("email", ""),
        created_at=updated.get("created_at", datetime.utcnow().isoformat()),
        role=updated.get("role", "user"),
        status=updated.get("status", "active"),
        email_verified=updated.get("email_verified", False),
        notify_scan_complete=updated.get("notify_scan_complete", True),
    )


@app.put("/api/user/password")
async def api_user_change_password(request: UserPasswordChangeRequest, current_user: dict = Depends(get_current_user)):
    if not request.current_password or not request.new_password:
        raise HTTPException(status_code=400, detail="Both current and new passwords are required")
    if len(request.new_password) < 8:
        raise HTTPException(status_code=400, detail="New password must be at least 8 characters")

    user = await users_col.find_one({"_id": ObjectId(current_user["id"])})
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    if not verify_password(request.current_password, user.get("hashed_password", "")):
        raise HTTPException(status_code=401, detail="Current password is incorrect")
    new_password_issue = pwreset.password_problem(request.new_password)
    if new_password_issue:
        raise HTTPException(status_code=422, detail=new_password_issue)

    await users_col.update_one(
        {"_id": ObjectId(current_user["id"])},
        {
            "$set": {
                "hashed_password": get_password_hash(request.new_password),
                "password_changed_at": datetime.utcnow().isoformat(),
                "updated_at": datetime.utcnow().isoformat(),
            }
        },
    )
    return {"message": "Password updated successfully"}


@app.get("/api/user/businesses", response_model=list[BusinessResponse])
async def api_user_businesses(current_user: dict = Depends(get_current_user)):
    if businesses_col is None:
        raise HTTPException(status_code=503, detail="business storage unavailable")

    cursor = businesses_col.find({"user_id": current_user["id"]}).sort("updated_at", -1).limit(100)
    docs = await cursor.to_list(length=100)
    await _ensure_wonder_scores(docs)
    active_runs = await _scan_run_active_for([str(d.get("_id")) for d in docs])
    last_problems = await _scan_run_last_problem_for([str(d.get("_id")) for d in docs])
    out = []
    for doc in docs:
        public = _public_business_doc(doc)
        if public:
            public["scan_run_active"] = active_runs.get(str(doc.get("_id")))
            public["scan_run_last_problem"] = last_problems.get(str(doc.get("_id")))
            out.append(public)
    return out


@app.post("/api/user/businesses", response_model=BusinessResponse)
async def api_user_business_upsert(
    request: BusinessUpsertRequest,
    current_user: dict = Depends(get_current_user),
):
    if businesses_col is None:
        raise HTTPException(status_code=503, detail="business storage unavailable")

    normalized_domain = _normalize_site(request.url)
    if not normalized_domain:
        raise HTTPException(status_code=400, detail="A valid business URL is required")

    existing = await businesses_col.find_one({
        "user_id": current_user["id"],
        "normalized_domain": normalized_domain,
    })
    if not existing and not request.business_id:
        current_count = await businesses_col.count_documents({"user_id": current_user["id"]})
        if current_count >= 3:
            raise HTTPException(status_code=400, detail="You can save up to 3 business profiles for now")

    # G3: a NEW location must be a city/area. A location that is merely being
    # re-sent unchanged (the Analyzer saves the whole profile) is not re-judged here:
    # saving must not fail over an old value; _upsert_user_business keeps the last good one.
    new_location_problem = location_input_problem(request.location) if _clean_optional_text(request.location) else ""
    if new_location_problem and _clean_optional_text(request.location) != _clean_optional_text((existing or {}).get("location")):
        raise HTTPException(status_code=422, detail=new_location_problem)

    # A manual scan (Analyser page) saves its result here via
    # latest_scrape_result, but this endpoint never used to forward its
    # score into latest_phase1_score/weekly_scores — only the Sunday
    # scheduler did. That meant a manual scan's score only ever lived in
    # the browser's localStorage cache, so it vanished on logout or a
    # different device. Deriving it here (not trusting a client-sent
    # score field) makes every save — manual or scheduled — update the
    # same persisted score history.
    phase1_score = None
    scrape_scores = (request.latest_scrape_result or {}).get("scores")
    if isinstance(scrape_scores, dict) and isinstance(scrape_scores.get("total"), (int, float)) and not _fetch_failure(request.latest_scrape_result):
        phase1_score = int(scrape_scores["total"])

    business = await _upsert_user_business(
        current_user=current_user,
        url=request.url,
        category=request.category,
        sub_type=request.subType,
        location=request.location,
        location_postcode=request.locationPostcode,
        business_name=request.businessName,
        logo_url=request.logoUrl,
        business_description=request.businessDescription,
        ai_description=request.aiDescription,
        services=request.services,
        target_audience=request.targetAudience,
        question_generation=request.questionGeneration,
        tracked_questions=request.trackedQuestions,
        competitors=request.competitors,
        system_competitors=request.systemCompetitors,
        tracked_pages=request.trackedPages,
        business_id=request.business_id,
        scrape_result=request.latest_scrape_result,
        analysis=request.latest_analysis,
        phase1_score=phase1_score,
        # naming a business_id means "update that one": if it's gone, don't make another
        allow_create=not request.business_id,
    )
    public = _public_business_doc(business)
    if not public:
        raise HTTPException(status_code=400, detail="Could not save business")
    # L3: blogs are never generated on their own - only when the owner presses Generate
    return public


@app.post("/api/user/businesses/{business_id}/lock-questions", response_model=BusinessResponse)
async def api_user_business_lock_questions(
    business_id: str,
    current_user: dict = Depends(get_current_user),
):
    # Locking the core 20 is what makes the Wonder Score comparable week to
    # week — same basis for every customer (Part 3 / Part 6 rule 3 of the
    # platform-flow spec). One-way from here: unlocking isn't exposed at
    # all, only editing-with-warning after the fact (frontend gates that).
    if businesses_col is None:
        raise HTTPException(status_code=503, detail="business storage unavailable")
    try:
        oid = ObjectId(business_id)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid business ID format")

    existing = await businesses_col.find_one({"_id": oid, "user_id": current_user["id"]})
    if not existing:
        raise HTTPException(status_code=404, detail="Business not found")
    if existing.get("questionsLocked"):
        return _public_business_doc(existing)

    now_iso = datetime.utcnow().isoformat() + "Z"
    await businesses_col.update_one(
        {"_id": oid, "user_id": current_user["id"]},
        {"$set": {"questionsLocked": True, "questionsLockedAt": now_iso, "updated_at": now_iso}},
    )
    updated = await businesses_col.find_one({"_id": oid, "user_id": current_user["id"]})
    public = _public_business_doc(updated)
    if not public:
        raise HTTPException(status_code=500, detail="Could not lock questions")
    return public


@app.post("/api/user/businesses/{business_id}/actions/complete")
async def api_business_action_complete(
    business_id: str,
    request: ActionCompleteRequest,
    current_user: dict = Depends(get_current_user),
):
    """Real server-side persistence for Plan's "Mark as done" — previously
    100% localStorage, so the server had no idea what was actually done,
    which is what blocked both the mid-week reminder ("only if tasks are
    undone") and the win email ("since you did X, you appear in N more
    answers") from ever being buildable honestly. Records a real baseline
    (today's real mention count) so a later real diff can prove a win
    instead of guessing one."""
    if businesses_col is None:
        raise HTTPException(status_code=503, detail="business storage unavailable")
    try:
        oid = ObjectId(business_id)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid business ID format")

    biz_doc = await businesses_col.find_one({"_id": oid, "user_id": current_user["id"]})
    if not biz_doc:
        raise HTTPException(status_code=404, detail="Business not found")

    existing_actions = biz_doc.get("completedActions") if isinstance(biz_doc.get("completedActions"), list) else []
    if any(a.get("action_id") == request.action_id for a in existing_actions if isinstance(a, dict)):
        return {"success": True, "alreadyMarked": True}

    baseline_mentions = None
    if phase5_jobs_col is not None:
        latest_job = await phase5_jobs_col.find_one(
            {"business_id": business_id, "job_type": "core", "model": "multi", "status": "completed"},
            sort=[("created_at", -1)],
        )
        if latest_job:
            baseline_mentions = _count_total_mentions(latest_job.get("results") or {})

    now_iso = datetime.utcnow().isoformat() + "Z"
    entry = {
        "action_id": request.action_id,
        "title": request.title,
        "category": request.category or "",
        "completed_at": now_iso,
        "week_id": _blog_week_id(datetime.now()),
        "baseline_mentions": baseline_mentions,
        "reported_win": False,
    }
    existing_actions.append(entry)
    if len(existing_actions) > 100:
        existing_actions = existing_actions[-100:]

    await businesses_col.update_one({"_id": oid}, {"$set": {"completedActions": existing_actions}})
    return {"success": True, "alreadyMarked": False}


@app.post("/api/user/businesses/{business_id}/run-now")
async def api_user_business_run_now(
    business_id: str,
    current_user: dict = Depends(get_current_user),
):
    """Part 5 of the flow spec: "No manual runs required (a 'run now'
    exists for the impatient)." Runs the exact same pipeline the Sunday
    scheduler runs for this one business (Phase 1 re-crawl, weekly blogs,
    and — if locked — the full Search Tracker re-run across all 4 models),
    then stamps it so this counts as the week's run (no separate Sunday
    duplicate). Rate-limited to once per day since each run is real AI
    spend, not a free refresh."""
    if businesses_col is None:
        raise HTTPException(status_code=503, detail="business storage unavailable")
    try:
        oid = ObjectId(business_id)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid business ID format")

    biz_doc = await businesses_col.find_one({"_id": oid, "user_id": current_user["id"]})
    if not biz_doc:
        raise HTTPException(status_code=404, detail="Business not found")

    last_run_now_at = biz_doc.get("last_run_now_at")
    if last_run_now_at:
        try:
            last_dt = datetime.fromisoformat(str(last_run_now_at).rstrip("Z"))
            elapsed = (datetime.utcnow() - last_dt).total_seconds()
            if elapsed < 86400:
                next_available = last_dt + timedelta(seconds=86400)
                raise HTTPException(
                    status_code=429,
                    detail={
                        "message": "You can run this once per day. Try again later.",
                        "nextAvailableAt": next_available.isoformat() + "Z",
                    },
                )
        except HTTPException:
            raise
        except Exception:
            pass

    now_iso = datetime.utcnow().isoformat() + "Z"
    await businesses_col.update_one({"_id": oid}, {"$set": {"last_run_now_at": now_iso}})

    # Enqueued for the separate worker process instead of run inline here —
    # running this (a real AI job, up to ~1hr) in the web process is exactly
    # the pattern docs/infra-diagnosis.html flagged: a web redeploy could
    # kill it mid-run. `_manual_run_worker_loop` in part_10.py (worker
    # process only) polls and claims this the same way the Phase5 queue
    # does. The frontend polls /api/phase5/latest-job the same way it
    # already does after a live Search Tracker run, so it doesn't need to
    # know this now runs out-of-process.
    # Same clock the scheduler itself uses for this computation
    # (datetime.now(), not utcnow()) — using a different one here risked
    # computing a different week_id than the scheduler would, which could
    # make the two disagree about whether this week is "done".
    week_id = _blog_week_id(datetime.now())
    if manual_run_requests_col is not None:
        await manual_run_requests_col.insert_one({
            "business_id": business_id,
            "week_id": week_id,
            "status": "queued",
            "worker_id": None,
            "error": None,
            "created_at": now_iso,
            "updated_at": now_iso,
        })

    return {
        "success": True,
        "started": True,
        "message": "Your update is running now — this can take a few minutes.",
    }


@app.delete("/api/user/businesses/{business_id}")
async def api_user_business_delete(
    business_id: str,
    current_user: dict = Depends(get_current_user),
):
    if businesses_col is None:
        raise HTTPException(status_code=503, detail="business storage unavailable")

    try:
        oid = ObjectId(business_id)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid business ID format")

    result = await businesses_col.delete_one({
        "_id": oid,
        "user_id": current_user["id"],
    })

    if result.deleted_count == 0:
        raise HTTPException(status_code=404, detail="Business profile not found")

    return {"message": "Business profile deleted successfully"}


# E3: a shared report link works for 30 days, and its owner can turn it off at any time.
REPORT_LINK_DAYS = 30


def _report_link_expiry(business: dict):
    """(expires_at datetime | None, expired bool). A link made before expiry existed has no
    start date: it is treated as valid and its 30 days start the first time it is used."""
    started = pick_report_start(business.get("report_share_token_created_at"))
    if started is None:
        return None, False
    expires = started + timedelta(days=REPORT_LINK_DAYS)
    return expires, datetime.utcnow() >= expires


def pick_report_start(value):
    try:
        return datetime.fromisoformat(str(value or "").replace("Z", "")).replace(tzinfo=None)
    except Exception:
        return None


def _report_link_payload(token: str, expires) -> dict:
    frontend_url = (os.getenv("FRONTEND_APP_URL") or "http://localhost:3000").rstrip("/")
    return {
        "token": token, "url": f"{frontend_url}/report/{token}",
        "expires_at": (expires.isoformat() + "Z") if expires else None,
    }


@app.get("/api/reports/share-link/{business_id}")
async def api_reports_share_link_status(business_id: str, current_user: dict = Depends(get_current_user)):
    """Is there a working share link for this business? (the Reports page shows it with its expiry)"""
    if businesses_col is None:
        raise HTTPException(status_code=503, detail="business storage unavailable")
    try:
        oid = ObjectId(business_id)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid business ID format")
    business = await businesses_col.find_one({"_id": oid, "user_id": current_user["id"]})
    if not business:
        raise HTTPException(status_code=404, detail="Business profile not found")
    token = business.get("report_share_token")
    expires, expired = _report_link_expiry(business)
    if not token or expired:
        return {"active": False}
    return {"active": True, **_report_link_payload(token, expires)}


@app.post("/api/reports/revoke-link")
async def api_reports_revoke_link(request: ReportShareLinkRequest, current_user: dict = Depends(get_current_user)):
    """Turn the share link off: the old address stops working at once."""
    if businesses_col is None:
        raise HTTPException(status_code=503, detail="business storage unavailable")
    try:
        oid = ObjectId(request.business_id)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid business ID format")
    result = await businesses_col.update_one(
        {"_id": oid, "user_id": current_user["id"]},
        {"$unset": {"report_share_token": "", "report_share_token_created_at": ""}},
    )
    if not getattr(result, "matched_count", 1):
        raise HTTPException(status_code=404, detail="Business profile not found")
    return {"active": False}


@app.post("/api/reports/share-link")
async def api_reports_share_link(
    request: ReportShareLinkRequest,
    current_user: dict = Depends(get_current_user),
):
    """The PDF spec's "Share report" (Part 4): a shareable weekly summary
    link, manager → owner or agency → client, that the recipient can open
    with no account. Generates a stable random token once per business (a
    second call for the same business returns the SAME link, not a new
    one) and stores it on the business doc — the public report endpoint
    below looks a business up by this token, nothing else."""
    if businesses_col is None:
        raise HTTPException(status_code=503, detail="business storage unavailable")

    try:
        oid = ObjectId(request.business_id)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid business ID format")

    business = await businesses_col.find_one({"_id": oid, "user_id": current_user["id"]})
    if not business:
        raise HTTPException(status_code=404, detail="Business profile not found")

    token = business.get("report_share_token")
    expires, expired = _report_link_expiry(business)
    if not token or expired:
        # no link yet, or the old one ran out: a fresh one with a fresh 30 days
        token = secrets.token_urlsafe(24)
        started = datetime.utcnow()
        await businesses_col.update_one(
            {"_id": oid},
            {"$set": {"report_share_token": token, "report_share_token_created_at": started.isoformat() + "Z"}},
        )
        expires = started + timedelta(days=REPORT_LINK_DAYS)
    elif expires is None:
        started = datetime.utcnow()
        await businesses_col.update_one({"_id": oid}, {"$set": {"report_share_token_created_at": started.isoformat() + "Z"}})
        expires = started + timedelta(days=REPORT_LINK_DAYS)
    return _report_link_payload(token, expires)


@app.get("/api/public/reports/{token}")
async def api_public_report(token: str):
    """No auth — this is the recipient's side of "Share report." Per the
    spec ("Dashboard — the weekly briefing... rank vs rivals... where AI
    sees you (per-model x/20)... what moved"), this is the real weekly
    briefing, not just the technical audit — score, grade, weekly change,
    rank vs named competitors, per-model appearance out of 20, real
    what-moved lines, and the technical breakdown underneath. Never the
    account email or billing details, since this link goes to someone with
    no account at all — but the actual AI-visibility performance is the
    entire point of sharing this with an owner or client, so it's included
    the same way the account owner already sees it on their own Dashboard."""
    if businesses_col is None:
        raise HTTPException(status_code=503, detail="report storage unavailable")

    business = await businesses_col.find_one({"report_share_token": token}) if token else None
    if not business:
        raise HTTPException(status_code=404, detail="This report link isn't available. It may have been turned off - ask the sender for a new one.")
    expires, expired = _report_link_expiry(business)
    if expired:
        raise HTTPException(status_code=410, detail="This report link has expired. Ask the sender for a new one.")
    if expires is None:
        # a link made before expiry existed: its 30 days start now
        await businesses_col.update_one({"_id": business["_id"]}, {"$set": {"report_share_token_created_at": datetime.utcnow().isoformat() + "Z"}})

    # J6/A1: the headline is the Wonder Score of the latest COMPLETE scan run -
    # the same stored number the dashboard shows - never a technical or
    # visibility fallback, so the report can't disagree with the app.
    wonder_score = business.get("latest_wonder_score")
    has_visibility_score = isinstance(wonder_score, (int, float))
    headline_score = wonder_score if has_visibility_score else None

    # E1: "vs last week" only against a COMPLETE run at least 6 days older than
    # the latest one - never just "the run before", which may be minutes ago.
    visibility_history = business.get("wonder_scores") or []
    latest_run_id = business.get("latest_wonder_run_id")
    latest_run_at = business.get("latest_wonder_at")
    previous_pick = pick_previous_score(visibility_history, latest_run_id, latest_run_at) if has_visibility_score else None
    previous_score = previous_pick["score"] if previous_pick else None

    # A2: only competitors scored from the same answers as the business are ranked; scores stored
    # before that (estimates) are not shown on a shared report
    system_competitors = [
        c for c in (business.get("systemCompetitors") or [])
        if isinstance(c, dict) and c.get("score_basis") == "measured"
    ]
    picked = {c["domain"] for c in chosen_competitors(business.get("competitors"), business.get("systemCompetitors")) if c["domain"]}
    if picked:
        system_competitors = [c for c in system_competitors if _normalize_site(str(c.get("domain") or "")) in picked]
    competitor_scores = [
        float(c.get("score")) for c in system_competitors
        if isinstance(c, dict) and isinstance(c.get("score"), (int, float))
    ]
    competitor_avg = (sum(competitor_scores) / len(competitor_scores)) if competitor_scores else None

    # Rank vs named competitors — real ranking, not just an average.
    named_competitors = sorted(
        [
            {"name": c.get("name") or c.get("domain"), "domain": c.get("domain"), "score": _round_half_up(float(c.get("score")))}
            for c in system_competitors
            if isinstance(c, dict) and c.get("domain") and isinstance(c.get("score"), (int, float))
        ],
        key=lambda c: c["score"],
        reverse=True,
    )[:5]
    rank = None
    if isinstance(headline_score, (int, float)) and named_competitors:
        rank = 1 + sum(1 for c in named_competitors if c["score"] > _round_half_up(headline_score))

    # Real Search Tracker data: per-model appearance and what-moved, from the
    # Search Tracker run THIS score was built from (E1) - the same stored run
    # the app shows - and, for "what moved", the tracker run of the previous
    # complete scan run. Never a guessed number, never a diff against a run
    # that was not complete.
    per_model: list[dict] = []
    what_moved: list[str] = []
    what_moved_available = False
    business_id = str(business.get("_id"))
    if phase5_jobs_col is not None:
        current_entry = next(
            (h for h in reversed(visibility_history) if isinstance(h, dict) and h.get("run_id") == latest_run_id),
            None,
        ) if isinstance(visibility_history, list) else None
        run_job_id = (current_entry or {}).get("tracker_job_id")
        latest_job = None
        if run_job_id:
            latest_job = await phase5_jobs_col.find_one({"job_id": run_job_id, "job_type": "core", "model": "multi", "status": "completed"})
        if latest_job is None:
            # older scores (before runs recorded their tracker run): the latest completed one
            latest_job = await phase5_jobs_col.find_one(
                {"business_id": business_id, "job_type": "core", "model": "multi", "status": "completed"},
                sort=[("created_at", -1)],
            )
        if latest_job:
            provider_scores = latest_job.get("provider_scores") or {}
            model_labels = {"chatgpt": "ChatGPT", "perplexity": "Perplexity", "claude": "Claude", "gemini": "Gemini"}
            for key, label in model_labels.items():
                stats = provider_scores.get(key)
                # A model that failed outright has no usable answers (A4):
                # leave it off the report rather than printing "0 of 0".
                if isinstance(stats, dict) and isinstance(stats.get("total"), (int, float)) and stats["total"] > 0:
                    per_model.append({"model": label, "mentioned": int(stats.get("mentioned") or 0), "total": int(stats["total"])})

            # "What moved" needs a SECOND complete run with its own tracker data
            previous_job_id = pick_previous_tracker_job_id(
                list(reversed(visibility_history)) if isinstance(visibility_history, list) else [],
                latest_run_id,
                latest_job.get("job_id"),
            )
            previous_job = None
            if previous_job_id:
                previous_job = await phase5_jobs_col.find_one(
                    {"job_id": previous_job_id, "job_type": "core", "model": "multi", "status": "completed"}
                )
            if previous_job:
                what_moved_available = True
                question_text_by_id = {str(q.get("id")): str(q.get("text") or "") for q in (latest_job.get("questions") or [])}
                what_moved, _ = _compute_weekly_diff(
                    current_results=latest_job.get("results") or {},
                    previous_results=previous_job.get("results") or {},
                    question_text_by_id=question_text_by_id,
                    target_domain=_normalize_domain(business.get("url") or ""),
                )
                # Strip the HTML entities/markup _compute_weekly_diff uses for
                # the email template — this is a plain-JSON API, the frontend
                # renders its own styling.
                what_moved = [re.sub(r"&#\d+;|&\w+;", "", m).strip() for m in what_moved[:3]]

    scrape = business.get("latest_scrape_result") or {}
    audit_areas = _compute_audit_areas(scrape) if scrape else []

    return {
        "businessName": business.get("businessName") or "",
        "domain": _normalize_site(business.get("url") or ""),
        # E2: what the report is branded with
        "logoUrl": business.get("logo_url") or business.get("logoUrl") or None,
        "websiteUrl": business.get("url") or None,
        "score": _round_half_up(headline_score) if isinstance(headline_score, (int, float)) else None,
        "grade": get_grade(_round_half_up(headline_score)) if isinstance(headline_score, (int, float)) else None,
        # False whenever the "score"/"grade" above are only ever the Phase 1
        # technical crawl (no Search Tracker run has completed yet) — the
        # frontend must not present that state as a tested AI-visibility
        # result to whoever this link was shared with.
        "visibilityVerified": has_visibility_score,
        # The three inputs behind the score, named exactly as in the app (A1)
        "scoreBreakdown": (business.get("latest_wonder_inputs") if has_visibility_score else None),
        "scoreExact": (wonder_score if has_visibility_score else None),
        "previousScore": _round_half_up(previous_score) if isinstance(previous_score, (int, float)) else None,
        # which complete run "vs last week" compares against (None = no run that old yet)
        "previousScoreAt": previous_pick["at"] if previous_pick else None,
        "whatMovedAvailable": what_moved_available,
        "competitorAverage": _round_half_up(competitor_avg) if isinstance(competitor_avg, (int, float)) else None,
        "rank": rank,
        "competitors": named_competitors,
        "perModel": per_model,
        "whatMoved": what_moved,
        "auditAreas": audit_areas,
        # when the run behind these numbers completed
        "updatedAt": (latest_run_at if has_visibility_score else None) or business.get("latest_phase5_at") or business.get("latest_phase1_at") or business.get("updated_at"),
    }


@app.get(
    "/api/user/businesses/{business_id}/competitor-tracking",
    response_model=CompetitorTrackingStatusResponse,
)
async def api_competitor_tracking_status(
    business_id: str,
    current_user: dict = Depends(get_current_user),
):
    if businesses_col is None or competitor_tracking_runs_col is None:
        raise HTTPException(status_code=503, detail="competitor tracking storage unavailable")
    try:
        oid = ObjectId(business_id)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid business ID format")

    business = await businesses_col.find_one({"_id": oid, "user_id": current_user["id"]})
    if not business:
        raise HTTPException(status_code=404, detail="Business profile not found")

    cursor = competitor_tracking_runs_col.find(
        {"business_id": business_id, "user_id": current_user["id"]},
        {"_id": 1, "run_id": 1, "business_id": 1, "status": 1, "url": 1, "target_domain": 1, "tracked_competitors": 1, "competitors": 1, "questions": 1, "created_at": 1, "completed_at": 1, "updated_at": 1, "error": 1},
    ).sort("created_at", -1).limit(10)
    docs = await cursor.to_list(length=10)
    public_docs = [_public_tracking_run_doc(doc) for doc in docs]
    public_docs = [doc for doc in public_docs if doc]
    return {
        "success": True,
        "latest": public_docs[0] if public_docs else None,
        "history": public_docs,
    }


@app.post(
    "/api/user/businesses/{business_id}/competitor-tracking/run",
    response_model=CompetitorTrackingRunResponse,
)
async def api_competitor_tracking_run(
    business_id: str,
    request: CompetitorTrackingRunRequest,
    current_user: dict = Depends(get_current_user),
):
    if businesses_col is None or competitor_tracking_runs_col is None:
        raise HTTPException(status_code=503, detail="competitor tracking storage unavailable")
    try:
        oid = ObjectId(business_id)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid business ID format")

    business = await businesses_col.find_one({"_id": oid, "user_id": current_user["id"]})
    if not business:
        raise HTTPException(status_code=404, detail="Business profile not found")

    if not request.force:
        running = await competitor_tracking_runs_col.find_one({
            "business_id": business_id,
            "user_id": current_user["id"],
            "status": "running",
        })
        if running:
            return {
                "success": True,
                "run": _public_tracking_run_doc(running),
                "business": _public_business_doc(business),
            }

    run = await _run_competitor_tracking_for_business(
        business_doc=business,
        current_user=current_user,
    )
    fresh_business = await businesses_col.find_one({"_id": oid, "user_id": current_user["id"]})
    return {
        "success": True,
        "run": run,
        "business": _public_business_doc(fresh_business),
    }



# ---------------------------------------------------------------------------
# H3: forgot / reset password. A link with a one-hour, one-time token is emailed;
# asking for it always gets the same answer, whether or not the email has an
# account. See password_reset.py for the rules.
# ---------------------------------------------------------------------------
async def _issue_password_reset(user: dict) -> bool:
    """Create a reset token for `user` and email the link. Never raises; True if an email went out."""
    try:
        if password_resets_col is None:
            return False
        user_id = str(user["_id"])
        now = datetime.utcnow()
        recent = await password_resets_col.count_documents(
            {"user_id": user_id, "created_at": {"$gte": now - timedelta(hours=1)}}
        )
        if recent >= pwreset.MAX_REQUESTS_PER_HOUR:
            print(f"[Auth] password reset rate limit hit for user {user_id}")
            return False
        token, token_hash = pwreset.new_token()
        # only the newest link works
        await password_resets_col.update_many({"user_id": user_id, "used_at": None}, {"$set": {"used_at": now}})
        await password_resets_col.insert_one({
            "user_id": user_id,
            "token_hash": token_hash,
            "created_at": now,
            "expires_at": now + timedelta(minutes=pwreset.RESET_TTL_MINUTES),
            "used_at": None,
        })
        frontend_url = (os.getenv("FRONTEND_APP_URL") or "http://localhost:3000").rstrip("/")
        html_body, text_body = pwreset.build_reset_email(user.get("name", ""), f"{frontend_url}/auth/reset?token={token}")
        return await send_email(user.get("email", ""), "Reset your Wonderscore password", html_body, text_body)
    except Exception as e:
        print(f"[Auth] could not issue password reset: {type(e).__name__}: {e}")
        return False


@app.post("/api/auth/forgot")
async def api_forgot_password(request: ForgotPasswordRequest):
    email = (request.email or "").strip().lower()
    if users_col is not None and "@" in email and len(email) <= 254:
        user = await users_col.find_one({"email": email})
        if user and user.get("status") != "banned" and user.get("hashed_password"):
            # in the background, so the answer takes the same time for every email
            asyncio.ensure_future(_issue_password_reset(user))
    return {"message": pwreset.GENERIC_MESSAGE}


@app.post("/api/auth/reset/check")
async def api_reset_check(request: ResetCheckRequest):
    if password_resets_col is None:
        raise HTTPException(status_code=503, detail="Password reset is unavailable right now. Please try again shortly.")
    doc = await password_resets_col.find_one({"token_hash": pwreset.hash_token(request.token)})
    return {"valid": pwreset.token_state(doc, datetime.utcnow()) == "ok"}


@app.post("/api/auth/reset")
async def api_reset_password(request: ResetPasswordRequest):
    if password_resets_col is None or users_col is None:
        raise HTTPException(status_code=503, detail="Password reset is unavailable right now. Please try again shortly.")
    problem = pwreset.password_problem(request.password)
    if problem:
        raise HTTPException(status_code=422, detail=problem)
    now = datetime.utcnow()
    doc = await password_resets_col.find_one({"token_hash": pwreset.hash_token(request.token)})
    if pwreset.token_state(doc, now) != "ok":
        raise HTTPException(status_code=400, detail=pwreset.INVALID_LINK_MESSAGE)
    # claim the token first: a second use of the same link (or a double click) must fail
    claimed = await password_resets_col.find_one_and_update(
        {"_id": doc["_id"], "used_at": None}, {"$set": {"used_at": now}}
    )
    if not claimed:
        raise HTTPException(status_code=400, detail=pwreset.INVALID_LINK_MESSAGE)
    user_id = doc["user_id"]
    try:
        oid = ObjectId(user_id)
    except Exception:
        raise HTTPException(status_code=400, detail=pwreset.INVALID_LINK_MESSAGE)
    result = await users_col.update_one(
        {"_id": oid}, {"$set": {"hashed_password": get_password_hash(request.password), "password_changed_at": now.isoformat()}}
    )
    if not getattr(result, "matched_count", 1):
        raise HTTPException(status_code=400, detail=pwreset.INVALID_LINK_MESSAGE)
    # any other link still outstanding for this account is now useless
    await password_resets_col.update_many({"user_id": user_id, "used_at": None}, {"$set": {"used_at": now}})
    return {"message": pwreset.DONE_MESSAGE}



# ---------------------------------------------------------------------------
# J10: notifications - the last 10, unread count for the bell badge, mark as read.
# ---------------------------------------------------------------------------
def _public_notification(doc: dict) -> dict:
    created = doc.get("created_at")
    return {
        "id": str(doc.get("_id")),
        "type": doc.get("type"),
        "title": doc.get("title") or "",
        "body": doc.get("body") or "",
        "link": doc.get("link") or "",
        "business_id": doc.get("business_id") or "",
        "created_at": (created.isoformat() + "Z") if isinstance(created, datetime) else created,
        "read": doc.get("read_at") is not None,
    }


@app.get("/api/notifications")
async def api_notifications(current_user: dict = Depends(get_current_user)):
    if notifications_col is None:
        return {"items": [], "unread": 0}
    user_id = str(current_user["id"])
    cursor = notifications_col.find({"user_id": user_id}).sort("created_at", -1).limit(notif.LIST_LIMIT)
    items = [_public_notification(d) async for d in cursor]
    unread = await notifications_col.count_documents({"user_id": user_id, "read_at": None})
    return {"items": items, "unread": unread}


class NotificationsReadRequest(BaseModel):
    ids: list[str] = Field(default_factory=list)
    all: bool = False


@app.post("/api/notifications/read")
async def api_notifications_read(request: NotificationsReadRequest, current_user: dict = Depends(get_current_user)):
    if notifications_col is None:
        return {"ok": True}
    user_id = str(current_user["id"])
    now = datetime.utcnow()
    if request.all:
        await notifications_col.update_many({"user_id": user_id, "read_at": None}, {"$set": {"read_at": now}})
    else:
        oids = []
        for i in request.ids[:50]:
            try:
                oids.append(ObjectId(i))
            except Exception:
                continue
        if oids:
            await notifications_col.update_many({"user_id": user_id, "_id": {"$in": oids}, "read_at": None}, {"$set": {"read_at": now}})
    return {"ok": True, "unread": await notifications_col.count_documents({"user_id": user_id, "read_at": None})}



# ---------------------------------------------------------------------------
# J5: the first run. ONE scan run (website scan + the AI questions) for a brand-new
# business, started from the "set up" flow, with a status endpoint the progress
# screen polls. The 20 questions are saved and locked here: the owner has just
# reviewed them on the screen before this is called.
# ---------------------------------------------------------------------------
class FirstRunQuestion(BaseModel):
    id: int
    type: str = "non-branded"
    label: str = ""
    query: str


class FirstRunRequest(BaseModel):
    questions: list[FirstRunQuestion] = Field(default_factory=list)


async def _first_run_background(run_id: str, business_doc: dict, user_mock: dict, questions: list[dict]) -> None:
    """Website scan, then queue the Search Tracker job on the same run. Never raises."""
    business_id = str(business_doc["_id"])
    url = business_doc.get("url") or ""
    try:
        await _scan_run_set_leg(run_id, "crawl", "running")
        try:
            result = await asyncio.wait_for(asyncio.to_thread(_run_scrape_worker, url), timeout=180)
        except Exception as e:
            await _scan_run_set_leg(run_id, "crawl", "failed", error=f"We couldn't scan the website ({type(e).__name__}).")
            await _scan_run_set_leg(run_id, "tracker", "skipped")
            await _scan_run_finalize(run_id)
            return
        failure = _fetch_failure(result) if isinstance(result, dict) else {"reason": "The website scan returned nothing.", "http_status": None}
        if isinstance(result, dict):
            await _record_last_crawl(business_id, result)
        if failure:
            await _scan_run_set_leg(run_id, "crawl", "failed", error=failure.get("reason"), http_status=failure.get("http_status"))
            await _scan_run_set_leg(run_id, "tracker", "skipped")
            await _scan_run_finalize(run_id)
            return
        scores = result.get("scores") if isinstance(result.get("scores"), dict) else {}
        await _upsert_user_business(
            current_user=user_mock, url=url, category=business_doc.get("category"), location=business_doc.get("location"),
            business_name=business_doc.get("businessName") or result.get("businessName"), logo_url=result.get("logoUrl"),
            phase1_score=_phase1_score_of(result), business_id=business_id, scrape_result=result,
        )
        await _scan_run_set_leg(run_id, "crawl", "ok", score=scores.get("total"), pages=result.get("pagesRead"))

        job_id = uuid.uuid4().hex
        now_iso = datetime.utcnow().isoformat() + "Z"
        await phase5_jobs_col.insert_one({
            "job_id": job_id, "job_type": "core", "model": "multi", "queue_priority": 0, "url": url,
            "user_id": user_mock["id"], "user_email": user_mock.get("email"), "business_id": business_id,
            "questions": questions, "seed_results": {}, "fresh": False, "status": "queued",
            "total": len(questions), "processed": 0, "current_question_id": None, "results": {},
            "deep_competitors": [], "brand_summary": None, "error": None,
            "scan_run_id": run_id, "scan_run_finalize": True,
            "created_at": now_iso, "updated_at": now_iso,
        })
        await _scan_run_set_leg(run_id, "tracker", "running", job_id=job_id)
    except Exception as e:
        print(f"[FirstRun] run={run_id} failed: {type(e).__name__}: {e}")
        await _scan_run_set_leg(run_id, "crawl", "failed", error="Something went wrong while starting the scan.")
        await _scan_run_set_leg(run_id, "tracker", "skipped")
        await _scan_run_finalize(run_id)


@app.post("/api/user/businesses/{business_id}/first-run")
async def api_user_business_first_run(business_id: str, request: FirstRunRequest, current_user: dict = Depends(get_current_user)):
    if businesses_col is None or phase5_jobs_col is None:
        raise HTTPException(status_code=503, detail="storage unavailable")
    try:
        oid = ObjectId(business_id)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid business ID format")
    business = await businesses_col.find_one({"_id": oid, "user_id": current_user["id"]})
    if not business:
        raise HTTPException(status_code=404, detail="Business not found")
    # H6: no first scan (and so no spend on AI calls) until the owner has confirmed their email
    try:
        user_key = ObjectId(current_user["id"])
    except Exception:
        user_key = current_user["id"]
    user_doc = await users_col.find_one({"_id": user_key}) if users_col is not None else None
    # a guest (C10) may run the first check; they confirm their email while they wait
    if not user_doc or not (user_doc.get("email_verified") or user_doc.get("is_guest")):
        raise HTTPException(status_code=403, detail="Please confirm your email address first - we sent you a code.")
    items = [q for q in request.questions if q.query.strip()]
    if not items:
        raise HTTPException(status_code=422, detail="Your questions are needed before the first scan.")
    active = (await _scan_run_active_for([business_id])).get(business_id)
    if active:
        return {"run_id": active["run_id"], "already_running": True}

    now_iso = datetime.utcnow().isoformat() + "Z"
    await businesses_col.update_one(
        {"_id": oid},
        {"$set": {
            "trackedQuestions": [{"id": q.id, "type": q.type, "label": q.label, "query": q.query.strip()} for q in items],
            "questionsLocked": True, "questionsLockedAt": now_iso, "updated_at": now_iso,
        }},
    )
    run_id = await _scan_run_create(
        business_id=business_id, user_id=current_user["id"], url=business.get("url") or "",
        trigger="first_run", legs=["crawl", "tracker"],
    )
    if not run_id:
        raise HTTPException(status_code=503, detail="Could not start the scan. Please try again.")
    job_questions = [{"id": f"q{q.id}", "text": q.query.strip(), "category": q.type or "non-branded"} for q in items]
    user_mock = {"id": current_user["id"], "email": current_user.get("email") or ""}
    asyncio.ensure_future(_first_run_background(run_id, business, user_mock, job_questions))
    return {"run_id": run_id, "already_running": False}


_LEG_LABELS = ("crawl", "tracker")


def _run_models_progress(results) -> dict:
    """J1: per AI model, how many questions it has answered so far and in how many of them the business was
    mentioned - for the progress screen's "Mentioned in 7 of 20" lines. Failed answers are left out (A4)."""
    out = {name: {"answered": 0, "mentioned": 0, "failed": 0} for name in ("chatgpt", "claude", "perplexity", "gemini")}
    for row in (results or {}).values():
        providers = row.get("providers") if isinstance(row, dict) else None
        if not isinstance(providers, dict):
            continue
        for name, bucket in out.items():
            pdata = providers.get(name)
            if not isinstance(pdata, dict):
                continue
            state = provider_result_state(pdata)
            if state == "failed":
                bucket["failed"] += 1
            elif state == "ok":
                bucket["answered"] += 1
                if pdata.get("mentioned") or str(pdata.get("status") or "") == "Mentioned":
                    bucket["mentioned"] += 1
    return out


def _run_question_answers(results) -> list:
    """Guided setup screen 8 ("Answers so far"): for each question that has answers, how many of the AIs
    answered and how many of those named the business. Failed answers are left out (A4)."""
    out = []
    for qid, row in (results or {}).items():
        providers = row.get("providers") if isinstance(row, dict) else None
        if not isinstance(providers, dict):
            continue
        answered = named = 0
        for name in ("chatgpt", "claude", "gemini", "perplexity"):
            pdata = providers.get(name)
            if not isinstance(pdata, dict) or provider_result_state(pdata) != "ok":
                continue
            answered += 1
            if pdata.get("mentioned") or str(pdata.get("status") or "") == "Mentioned":
                named += 1
        if answered:
            out.append({"id": str(qid), "answered_by": answered, "named_by": named})
    return out


def _run_market_place(ladder) -> dict | None:
    """Guided setup screen 9 ("You against 3 competitors: 2nd of 4"): the business's place on the measured
    ladder and who is named most. None until at least one competitor was measured (A2)."""
    if not isinstance(ladder, dict) or not ladder.get("measured"):
        return None
    rows = [r for r in (ladder.get("rows") or []) if isinstance(r, dict)]
    me = next((i for i, r in enumerate(rows) if r.get("is_user")), None)
    if me is None or len(rows) < 2:
        return None
    top = next((r for r in rows if not r.get("is_user")), None)
    return {
        "place": me + 1,
        "of": len(rows),
        "competitors": len(rows) - 1,
        "named_most": (top.get("name") or top.get("domain")) if top and rows[0] is top else None,
    }


@app.get("/api/scan-runs/{run_id}")
async def api_scan_run_status(run_id: str, current_user: dict = Depends(get_current_user)):
    """What the progress screen shows: each leg's state, the tracker's question count, the score."""
    if scan_runs_col is None:
        raise HTTPException(status_code=503, detail="storage unavailable")
    run = await scan_runs_col.find_one({"run_id": run_id, "user_id": str(current_user["id"])})
    if not run:
        raise HTTPException(status_code=404, detail="Scan not found")
    legs = run.get("legs") or {}
    tracker = legs.get("tracker") or {}
    progress = None
    models_progress = None
    answers = None
    market = None
    competitors_found = None
    if tracker.get("job_id") and phase5_jobs_col is not None:
        job = await phase5_jobs_col.find_one({"job_id": tracker["job_id"]}, projection={"processed": 1, "total": 1, "status": 1, "error": 1, "results": 1, "deep_competitors": 1, "market_ladder": 1})
        if job:
            progress = {"processed": job.get("processed") or 0, "total": job.get("total") or 0, "status": job.get("status"), "error": job.get("error")}
            models_progress = _run_models_progress(job.get("results"))
            answers = _run_question_answers(job.get("results"))
            market = _run_market_place(plan_named_ladder(job))
            competitors_found = len(job.get("deep_competitors") or [])
    return {
        "run_id": run_id,
        "status": run.get("status"),
        "held": await _held_info_for(legs),
        "left_out": held_left_out(tracker.get("health")),
        "created_at": run.get("created_at"),
        "completed_at": run.get("completed_at"),
        "legs": {n: {k: v for k, v in (legs.get(n) or {}).items() if k in ("status", "error", "http_status", "score", "pages")} for n in _LEG_LABELS if n in legs},
        "tracker_progress": progress,
        "models": models_progress,
        "answers": answers,
        "market": market,
        "competitors_found": competitors_found,
        "wonder_score": run.get("wonder_score"),
        "inputs": run.get("inputs"),
    }


@app.post("/api/user/businesses/{business_id}/locations")
async def api_business_extra_locations(
    business_id: str,
    request: BusinessExtraLocationsRequest,
    current_user: dict = Depends(get_current_user),
):
    """G4: the other places this business is tracked in (up to 4 besides its main location)."""
    if businesses_col is None:
        raise HTTPException(status_code=503, detail="business storage unavailable")
    try:
        oid = ObjectId(business_id)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid business ID format")
    biz = await businesses_col.find_one({"_id": oid, "user_id": current_user["id"]})
    if not biz:
        raise HTTPException(status_code=404, detail="Business not found")
    main = str(biz.get("location") or "").strip().lower()
    cleaned: list[str] = []
    for raw in request.locations or []:
        name = " ".join(str(raw or "").split())[:80]
        if name and name.lower() != main and name.lower() not in [c.lower() for c in cleaned]:
            cleaned.append(name)
    cleaned = cleaned[:4]
    await businesses_col.update_one({"_id": oid}, {"$set": {"extraLocations": cleaned, "updated_at": datetime.utcnow().isoformat() + "Z"}})
    return {"success": True, "extraLocations": cleaned}
