"""The email the agency team gets for "Rather we did this for you? Ask for a quote"."""
from __future__ import annotations

from html import escape


def quote_email(enquiry: dict) -> tuple[str, str, str]:
    """-> (subject, html, text). No price is mentioned: the team quotes each job."""
    business = str(enquiry.get("business_name") or enquiry.get("website") or "a customer")
    rows = [
        ("Business", business),
        ("Website", enquiry.get("website")),
        ("Name", enquiry.get("name")),
        ("Email", enquiry.get("email")),
        ("Phone", enquiry.get("phone") or "(not given)"),
        ("Note", enquiry.get("note") or "(none)"),
    ]
    jobs = [str(j.get("instruction") or "") for j in enquiry.get("jobs") or []]
    text = "\n".join([f"{k}: {v}" for k, v in rows] + ["", "Jobs to quote for:"] + [f"- {j}" for j in jobs])
    html = ("".join(f"<p><strong>{k}:</strong> {escape(str(v or ''))}</p>" for k, v in rows)
            + "<p><strong>Jobs to quote for:</strong></p><ul>" + "".join(f"<li>{escape(j)}</li>" for j in jobs) + "</ul>")
    # a subject is one line, whatever was typed
    return " ".join(f"Quote request: {business}".split())[:150], html, text
