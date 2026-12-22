""""Your score is ready" (canvas DEM1): the email after a business's FIRST complete check.
Later checks get the Monday email instead. Inline styles and tables only, so it holds up in mail apps."""
from __future__ import annotations

from html import escape

from .engine import clean


def build(*, name: str, business_name: str, score: float, named: int, total: int, first_job: str,
          plan_url: str, settings_url: str, left_out_note: str = "") -> tuple[str, str, str]:
    score = round(score)
    left = max(0, total - named)
    business = business_name or "your business"
    subject = f"Your Wonderscore is ready: {score} out of 100"
    named_line = f"AI named you in {named} of your {total} questions"
    left_line = (f"That leaves {left} where it sent customers somewhere else." if left
                 else "It named you in every one.")
    first = clean(first_job)
    first_line = f"The first thing to fix: {first[0].lower() + first[1:]}. It's first in your plan." if first else ""
    hello = f"Hi {name.split()[0]}," if (name or "").strip() else "Hi,"

    text = [
        hello, "",
        f"We asked ChatGPT, Claude, Gemini and Perplexity your {total} questions about {business}. Here's the short version.", "",
        f"Your Wonderscore: {score} out of 100",
        f"{named_line}. {left_line}", "",
    ]
    if left_out_note:
        text += [left_out_note, ""]
    if first_line:
        text += [first_line, ""]
    text += [f"See my score and plan: {plan_url}", "",
             "We'll check again every Monday and send you a new short plan.", "",
             f"You're getting this because you checked {business} on Wonderscore.",
             f"Change or stop these emails: {settings_url}"]

    p = 'style="margin:0 0 16px 0;font-size:16px;line-height:24px;color:#3F4D46;"'
    first_html = (f'<p {p}><strong style="color:#16302A;">The first thing to fix:</strong> '
                  f'{escape(first[0].lower() + first[1:])}. It&#39;s first in your plan.</p>') if first else ""
    left_out_html = f'<p {p}>{escape(left_out_note)}</p>' if left_out_note else ""
    html = f"""<div style="margin:0;padding:0;background:#E9E5DC;">
  <div style="max-width:600px;margin:0 auto;padding:20px 12px;font-family:'DM Sans',Arial,Helvetica,sans-serif;color:#1C2B25;">
    <div style="background:#F8F6F1;border-radius:16px;overflow:hidden;">
      <div style="padding:18px 28px;font-family:Georgia,'Newsreader',serif;font-size:20px;color:#24483C;">&#10022; Wonderscore</div>
      <div style="padding:0 28px 28px;">
        <h1 style="margin:0 0 16px 0;font-family:Georgia,'Newsreader',serif;font-weight:400;font-size:30px;line-height:34px;color:#16302A;">Your score is ready</h1>
        <p {p}>{escape(hello)}</p>
        <p {p}>We asked ChatGPT, Claude, Gemini and Perplexity your {total} questions about {escape(business)}. Here&#39;s the short version.</p>
        <table role="presentation" cellpadding="0" cellspacing="0" width="100%" style="background:#1F4034;border-radius:18px;margin:0 0 16px 0;">
          <tr>
            <td width="96" style="padding:20px 0 20px 20px;vertical-align:middle;">
              <div style="width:78px;height:78px;border-radius:50%;border:9px solid #C6DE7C;text-align:center;line-height:78px;font-family:Georgia,'Newsreader',serif;font-size:36px;color:#FFFFFF;">{score}</div>
            </td>
            <td style="padding:20px;vertical-align:middle;">
              <div style="font-size:17px;line-height:22px;font-weight:600;color:#FFFFFF;">{escape(named_line)}</div>
              <div style="margin-top:4px;font-size:14px;line-height:20px;color:#C9D6CD;">{escape(left_line)}</div>
            </td>
          </tr>
        </table>
        {left_out_html}
        {first_html}
        <a href="{escape(plan_url)}" style="display:inline-block;margin:0 0 16px 0;padding:15px 28px;border-radius:14px;background:#24483C;color:#FFFFFF;font-size:16px;font-weight:600;text-decoration:none;">See my score and plan</a>
        <p style="margin:0;font-size:16px;line-height:24px;color:#3F4D46;">We&#39;ll check again every Monday and send you a new short plan.</p>
      </div>
      <div style="padding:16px 28px;border-top:1px solid #E6E1D6;font-size:13px;line-height:20px;color:#5B6660;">
        You&#39;re getting this because you checked {escape(business)} on Wonderscore.
        <a href="{escape(settings_url)}" style="color:#24483C;">Change your emails</a> or <a href="{escape(settings_url)}" style="color:#24483C;">stop them</a>.
      </div>
    </div>
  </div>
</div>"""
    return subject, html, "\n".join(text)
