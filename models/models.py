from pydantic import BaseModel, EmailStr, Field
from typing import List, Dict, Any, Optional

class ScoreBreakdown(BaseModel):
    total: int
    businessName: Optional[int] = None
    description: Optional[int] = None
    logo: Optional[int] = None
    language: Optional[int] = None
    phone: Optional[int] = None
    email: Optional[int] = None
    address: Optional[int] = None
    hoursVisible: Optional[int] = None
    hoursStructured: Optional[int] = None
    socialLinks: Optional[int] = None
    booking: Optional[int] = None
    present: Optional[int] = None
    correctType: Optional[int] = None
    keyFields: Optional[int] = None
    # C3: the Schema area reports why it may be capped at 50%
    max: Optional[int] = None
    hasLocalBusinessType: Optional[bool] = None
    localBusinessTypes: Optional[List[str]] = None
    capped: Optional[bool] = None
    ssl: Optional[int] = None
    mobile: Optional[int] = None
    canonical: Optional[int] = None
    sitemap: Optional[int] = None
    robots: Optional[int] = None

class Scores(BaseModel):
    total: int
    grade: str
    coreIdentity: ScoreBreakdown
    contact: ScoreBreakdown
    operating: ScoreBreakdown
    trust: ScoreBreakdown
    schema: ScoreBreakdown  # 'schema' is a reserved word in some contexts, using alias if needed, but pydantic v2 handles it fine usually, or we just leave it
    technical: ScoreBreakdown

    class Config:
        populate_by_name = True

class ScrapeResult(BaseModel):
    url: str
    title: str
    businessName: str
    description: str
    emails: List[str]
    phones: List[str]
    addresses: List[str]
    locations: List[Dict[str, Any]] = Field(default_factory=list)
    isMultiLocation: bool = False
    locationConfidence: str = "none"
    category: Optional[str] = None
    categoryConfidence: str = "none"
    socialLinks: Dict[str, str]
    openingHours: List[str]
    logoUrl: Optional[str] = None
    language: str
    canonicalUrl: Optional[str] = None
    sitemapFound: bool
    robotsTxtFound: bool
    aiBotAccess: Dict[str, bool] = Field(default_factory=dict)
    hasSSL: bool
    hasMobileMeta: bool
    hasAnalytics: bool
    hasContactPath: bool = False
    pagesRead: int = 0
    contactPageUrl: str = ""
    aboutPageUrl: str = ""
    pageSpeedHints: List[str]
    schemas: List[Dict[str, Any]]
    scores: Dict[str, Any]
    rawMeta: Dict[str, str]
    warnings: List[str]
    fetch: Optional[Dict[str, Any]] = None
    seoInfo: Optional[Dict[str, Any]] = None
    technologies: List[str] = Field(default_factory=list)
    aiSuggestions: Dict[str, str] = Field(default_factory=dict)
    aiDebug: Optional[Dict[str, Any]] = None
    businessId: Optional[str] = None
    businessProfile: Optional[Dict[str, Any]] = None

class ScrapeRequest(BaseModel):
    url: str
    category: Optional[str] = None
    location: Optional[str] = None
    business_id: Optional[str] = None
    # False for a background/prefill crawl (e.g. onboarding autofilling
    # name/description from a URL before the user has even saved a
    # business) — the crawl still runs and its data is still returned to
    # the caller, but it must not be recorded as a completed Analyzer scan.
    # Defaults true so every existing caller (the real, user-triggered
    # Analyzer run) keeps behaving exactly as before.
    record_scan: bool = True

class AiModelInsight(BaseModel):
    modelName: str
    isKnown: bool
    summary: str
    sentiment: str
    platforms: List[str]
    evidence: List[str]
    # "failed" = the model could not be reached (A4); older callers omit it
    fetchStatus: str = "ok"

class AiInsightsRequest(BaseModel):
    url: str
    businessName: str

class AiInsightsResult(BaseModel):
    success: bool
    insights: List[AiModelInsight] = Field(default_factory=list)
    error: Optional[str] = None

class OnboardingSuggestionsRequest(BaseModel):
    url: str
    businessName: str
    category: Optional[str] = None
    location: Optional[str] = None
    scrapedDescription: Optional[str] = None

class OnboardingSuggestionsResult(BaseModel):
    success: bool
    businessDescription: str = ""
    aiDescription: str = ""
    services: List[str] = Field(default_factory=list)
    targetAudience: List[str] = Field(default_factory=list)
    error: Optional[str] = None

class WishlistRequest(BaseModel):
    email: str

class PublicScanUnlockRequest(BaseModel):
    email: str
    url: str
    score: Optional[int] = None

class TrackUrlRequest(BaseModel):
    url: str
    phase: str

class ContactFormRequest(BaseModel):
    name: str = ""
    email: str
    message: str

# Authentication Models
class UserCreate(BaseModel):
    name: str
    email: EmailStr
    password: str

class UserResponse(BaseModel):
    id: str
    name: str
    email: str
    created_at: str
    role: str = "user"
    status: str = "active"
    email_verified: bool = False
    # C10: a guest runs setup before signing up; signing up turns the same account into a real one
    is_guest: bool = False
    notify_scan_complete: bool = True
    # sent by GET /api/user/profile; None when we have no record of it
    password_changed_at: Optional[str] = None
    # Set only by GET /api/user/profile as a sliding-expiration renewal — a
    # fresh 7-day token issued on every successful profile check so an
    # actively-used session never hits the hard 7-day expiry. Absent
    # everywhere else UserResponse is returned (OTP verify/Google login
    # already hand back a token of their own via Token, not this model).
    access_token: Optional[str] = None

class UserRoleUpdateRequest(BaseModel):
    role: str

class UserStatusUpdateRequest(BaseModel):
    status: str

class SearchHistoryResponse(BaseModel):
    id: str
    user_id: Optional[str] = None
    user_email: Optional[str] = None
    url: str
    phase: str
    timestamp: Optional[str] = None

class Token(BaseModel):
    access_token: str
    token_type: str
    user: UserResponse

class ClaimRequest(BaseModel):
    name: str
    email: str
    password: str


class LoginRequest(BaseModel):
    email: str
    password: str


# H3: forgot / reset password
class ForgotPasswordRequest(BaseModel):
    email: str


class ResetCheckRequest(BaseModel):
    token: str


class ResetPasswordRequest(BaseModel):
    token: str
    password: str


class BusinessUpsertRequest(BaseModel):
    url: str
    business_id: Optional[str] = None
    category: Optional[str] = None
    # J4: the specific kind within the category (e.g. category "Restaurant",
    # subType "Indian"). Competitors must match both. "" clears it.
    subType: Optional[str] = None
    location: Optional[str] = None
    # G3: postcode of the chosen detected location (the wizard's chip), kept with the structured location
    locationPostcode: Optional[str] = None
    businessName: Optional[str] = None
    logoUrl: Optional[str] = None
    businessDescription: Optional[str] = None
    aiDescription: Optional[str] = None
    services: Optional[List[str]] = None
    targetAudience: Optional[str] = None
    blogVoice: Optional[str] = None
    blogKeywords: Optional[List[str]] = None
    questionGeneration: Optional[Dict[str, int]] = None
    # The actual 20 tracked questions (id/type/label/query only — no live
    # run results, those already live in phase5 job/query history). This is
    # the real "locked baseline" — questionsLocked alone only recorded THAT
    # a lock happened, not WHAT was locked, leaving the real question text
    # to live only in a 2-hour browser cache that could silently regenerate
    # a different set once it expired.
    trackedQuestions: Optional[List[Dict[str, Any]]] = None
    competitors: Optional[List[str]] = None
    systemCompetitors: Optional[List[Dict[str, Any]]] = None
    trackedPages: Optional[List[str]] = None
    latest_scrape_result: Optional[Dict[str, Any]] = None
    latest_analysis: Optional[Dict[str, Any]] = None


class BusinessResponse(BaseModel):
    id: str
    user_id: str
    url: str
    normalized_domain: str
    businessName: Optional[str] = None
    category: Optional[str] = None
    subType: Optional[str] = None
    location: Optional[str] = None
    # G3: {area, city, country, postcode} - None when the saved text is not a city/area
    locationData: Optional[Dict[str, Any]] = None
    locationProblem: Optional[str] = None
    logoUrl: Optional[str] = None
    businessDescription: Optional[str] = None
    aiDescription: Optional[str] = None
    services: List[str] = Field(default_factory=list)
    targetAudience: Optional[str] = None
    blogVoice: Optional[str] = None
    blogKeywords: List[str] = Field(default_factory=list)
    questionGeneration: Dict[str, int] = Field(
        default_factory=lambda: {"branded": 5, "nonBranded": 5, "localSeo": 5, "broadSeo": 5}
    )
    questionsLocked: bool = False
    questionsLockedAt: Optional[str] = None
    trackedQuestions: List[Dict[str, Any]] = Field(default_factory=list)
    competitors: List[str] = Field(default_factory=list)
    systemCompetitors: List[Dict[str, Any]] = Field(default_factory=list)
    trackedPages: List[str] = Field(default_factory=list)
    latest_phase1_score: Optional[int] = None
    latest_phase5_score: Optional[float] = None
    latest_phase1_at: Optional[str] = None
    latest_phase5_at: Optional[str] = None
    # The Wonder Score: only ever written when a scan run COMPLETES (J6/A1)
    latest_wonder_score: Optional[float] = None
    latest_wonder_at: Optional[str] = None
    latest_wonder_inputs: Optional[Dict[str, Any]] = None
    # A scan run in progress right now (header shows "Calculating…")
    scan_run_active: Optional[Dict[str, Any]] = None
    created_at: Optional[str] = None
    updated_at: Optional[str] = None
    latest_scrape_result: Optional[Dict[str, Any]] = None
    latest_analysis: Optional[Dict[str, Any]] = None
    scores_history: Optional[List[Dict[str, Any]]] = None


class ContentPageSection(BaseModel):
    heading: str
    body: str


class ContentPageFaq(BaseModel):
    question: str
    answer: str


class ContentPageGeneratorRequest(BaseModel):
    business_id: Optional[str] = None
    url: str
    businessName: Optional[str] = None
    category: Optional[str] = None
    location: Optional[str] = None
    businessDescription: Optional[str] = None
    aiDescription: Optional[str] = None
    services: List[str] = Field(default_factory=list)
    targetAudience: Optional[str] = None
    competitors: List[str] = Field(default_factory=list)
    scanData: Dict[str, Any] = Field(default_factory=dict)
    promptContext: Dict[str, Any] = Field(default_factory=dict)
    model: str = "claude"


class ContentPageGeneratorResponse(BaseModel):
    success: bool
    pageTitle: str
    metaTitle: str
    metaDescription: str
    sections: List[ContentPageSection] = Field(default_factory=list)
    faqs: List[ContentPageFaq] = Field(default_factory=list)
    factsUsed: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    outputText: str
    modelUsed: Optional[str] = None
    provider: Optional[str] = None
    generatedAt: str
    error: Optional[str] = None


class CompetitorTrackingRunRequest(BaseModel):
    force: bool = False


class CompetitorTrackingRunResponse(BaseModel):
    success: bool
    run: Dict[str, Any]
    business: Optional[BusinessResponse] = None


class CompetitorTrackingStatusResponse(BaseModel):
    success: bool
    latest: Optional[Dict[str, Any]] = None
    history: List[Dict[str, Any]] = Field(default_factory=list)


class BusinessExtraLocationsRequest(BaseModel):
    """G4: the other places a business is tracked in."""
    locations: List[str] = Field(default_factory=list)
