"""
code.py
Run: python code.py
Inputs:
 - dataset.csv  (must be in same directory)
Outputs:
 - processed_emails.csv
 - report.html (opens automatically)
Dependencies:
 pip install pandas nltk matplotlib openai python-dateutil

Notes:
 - If you want to use OpenAI for draft replies, set environment variable OPENAI_API_KEY
   e.g. (Linux/Mac): export OPENAI_API_KEY="sk-..."
   (Windows Powershell): $env:OPENAI_API_KEY="sk-..."
 - If OpenAI key is not set, the script will generate draft replies using a templated generator.
"""

import os
import re
import csv
import webbrowser
from collections import Counter
from datetime import datetime
from dateutil import parser as dateparser

import pandas as pd
import matplotlib.pyplot as plt

# Optional: openai (only used if OPENAI_API_KEY present)
try:
    import openai
except Exception:
    openai = None

# NLTK VADER for sentiment (rule-based, works offline)
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer

# Ensure resources
nltk_packages = ["vader_lexicon", "punkt"]
for pkg in nltk_packages:
    try:
        nltk.data.find(f"sentiment/{pkg}")
    except Exception:
        nltk.download(pkg)

# Initialize VADER
sid = SentimentIntensityAnalyzer()

# ---------- CONFIG ----------
INPUT_FILE = "dataset.csv"
PROCESSED_CSV = "processed_emails.csv"
REPORT_HTML = "report.html"

# Keywords to filter emails by subject
FILTER_KEYWORDS = ["support", "query", "request", "help", "issue", "support required", "urgent"]

# Priority keywords (if present -> urgent)
PRIORITY_KEYWORDS = [
    "immediately", "urgent", "asap", "cannot", "can't", "won't", "critical",
    "stuck", "unable", "not working", "blocked", "error", "fail", "failure"
]

# Phone regex (basic international + local formats)
PHONE_REGEX = re.compile(r'(\+?\d{1,3}[-.\s]?)?(\(?\d{2,4}\)?[-.\s]?)?\d{3,4}[-.\s]?\d{3,4}')

# Email regex for alternate emails
EMAIL_REGEX = re.compile(r'[\w\.-]+@[\w\.-]+\.\w+')

# A short list of product-like words often referenced (to include in replies)
PRODUCT_KEYWORDS = ["product", "subscription", "billing", "account", "login", "API", "integration", "payment", "plan"]

# ---------- Helper functions ----------

def safe_read_csv(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Input file not found: {path}")
    df = pd.read_csv(path)
    return df

def subject_matches(subject, keywords):
    if not isinstance(subject, str):
        return False
    s = subject.lower()
    return any(k.lower() in s for k in keywords)

def detect_priority(text):
    if not isinstance(text, str):
        return "Not urgent"
    t = text.lower()
    for kw in PRIORITY_KEYWORDS:
        if kw.lower() in t:
            return "Urgent"
    return "Not urgent"

def sentiment_label(text):
    if not isinstance(text, str) or not text.strip():
        return "Neutral", 0.0
    scores = sid.polarity_scores(text)
    compound = scores["compound"]
    if compound >= 0.05:
        return "Positive", compound
    elif compound <= -0.05:
        return "Negative", compound
    else:
        return "Neutral", compound

def extract_phone_numbers(text):
    if not isinstance(text, str):
        return []
    matches = PHONE_REGEX.findall(text)
    # PHONE_REGEX returns groups; rebuild cleaned numbers
    cleaned = set()
    for m in matches:
        combined = "".join(m)
        # remove spaces and punctuation
        cleaned_str = re.sub(r'[\s\-\.\(\)]', '', combined)
        if len(cleaned_str) >= 7:
            cleaned.add(cleaned_str)
    return list(cleaned)

def extract_emails(text, primary_sender=None):
    if not isinstance(text, str):
        return []
    emails = set(EMAIL_REGEX.findall(text))
    if primary_sender and primary_sender in emails:
        emails.discard(primary_sender)
    return list(emails)

def find_product_reference(text):
    if not isinstance(text, str):
        return None
    t = text.lower()
    for p in PRODUCT_KEYWORDS:
        if p.lower() in t:
            return p
    return None

def generate_templated_reply(row):
    """
    Generates a templated reply based on sender, subject, body, sentiment, priority.
    """
    sender = row.get("sender", "Customer")
    subject = row.get("subject", "")
    body = row.get("body", "")
    sentiment = row.get("sentiment", "Neutral")
    priority = row.get("priority", "Not urgent")
    prod = find_product_reference(body) or find_product_reference(subject)

    # Empathetic opening for negative sentiment
    if sentiment == "Negative":
        opener = f"Hi {extract_name_from_email(sender)},\n\nI'm really sorry to hear about this — I understand how frustrating this must be."
    elif sentiment == "Positive":
        opener = f"Hi {extract_name_from_email(sender)},\n\nThanks for reaching out — and thanks for your message!"
    else:
        opener = f"Hi {extract_name_from_email(sender)},\n\nThanks for contacting us."

    # Priority note
    if priority == "Urgent":
        priority_line = "I've marked this as urgent and will prioritize it right away."
    else:
        priority_line = "I'll look into this and get back to you shortly."

    # Product line
    if prod:
        product_line = f"I see this is about {prod}. I'll include details related to {prod} in my response."
    else:
        product_line = ""

    # Ask for missing details politely
    missing_info_prompt = ""
    phones = row.get("extracted_phones", [])
    alt_emails = row.get("extracted_emails", [])
    if not phones and not alt_emails:
        missing_info_prompt = "\n\nCould you please share a contact number or an alternate email (if available) so we can reach out if needed?"

    # Proposed reply body
    reply = (
        f"{opener}\n\n"
        f"{priority_line}\n\n"
        f"{product_line}\n\n"
        f"We will investigate the issue described below:\n\n"
        f"\"{(body[:300] + '...') if len(body) > 300 else body}\"\n\n"
        f"{missing_info_prompt}\n\n"
        f"If you can share any relevant screenshots, error messages, or steps to reproduce the problem, that would help us resolve the issue faster.\n\n"
        f"Best regards,\nSupport Team"
    )
    return reply

def extract_name_from_email(email):
    """
    Try to extract a friendly name from an email address like 'alice@example.com' -> 'Alice'
    """
    if not isinstance(email, str):
        return "Customer"
    local = email.split('@')[0]
    # common formats: first.last, first_last, firstname
    local_clean = re.split(r'[._\-]', local)[0]
    name = local_clean.capitalize()
    if not name:
        return "Customer"
    return name

def generate_openai_reply(api_key, row, model="gpt-3.5-turbo"):
    """
    Use OpenAI ChatCompletion to generate reply. Requires openai package and key.
    Returns text or raises Exception on failure.
    """
    if openai is None:
        raise RuntimeError("openai package not installed.")
    openai.api_key = api_key

    system = (
        "You are an empathetic, professional support assistant. "
        "Generate a short, friendly, context-aware reply to the customer email below. "
        "Acknowledge frustration if the sentiment is negative, reference any product if present, "
        "and include a concise request for missing details if needed."
    )
    prompt = (
        f"Sender: {row.get('sender')}\n"
        f"Subject: {row.get('subject')}\n"
        f"Email body: {row.get('body')}\n\n"
        f"Sentiment: {row.get('sentiment')}\n"
        f"Priority: {row.get('priority')}\n"
        f"Extracted phones: {row.get('extracted_phones')}\n"
        f"Extracted emails: {row.get('extracted_emails')}\n\n"
        "Write a reply in 6-12 sentences, professional, friendly, and concise."
    )

    # Make a call to OpenAI
    resp = openai.ChatCompletion.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": prompt}
        ],
        temperature=0.2,
        max_tokens=400
    )
    text = resp.choices[0].message.content.strip()
    return text

# ---------- Main processing ----------

def main():
    print("Loading dataset:", INPUT_FILE)
    df = safe_read_csv(INPUT_FILE)

    # Normalize columns if necessary - expect sender, subject, body, sent_date
    expected_cols = ["sender", "subject", "body", "sent_date"]
    for c in expected_cols:
        if c not in df.columns:
            raise ValueError(f"Required column '{c}' not found in {INPUT_FILE}. Columns found: {list(df.columns)}")

    # Parse dates
    try:
        df["sent_date_parsed"] = df["sent_date"].apply(lambda x: dateparser.parse(x) if pd.notnull(x) else None)
    except Exception:
        df["sent_date_parsed"] = df["sent_date"]

    # Filter rows by subject keywords
    df["subject_filtered"] = df["subject"].fillna("").apply(lambda s: subject_matches(s, FILTER_KEYWORDS))
    filtered_df = df[df["subject_filtered"]].copy()
    print(f"Total emails in file: {len(df)}")
    print(f"Filtered support-related emails: {len(filtered_df)}")

    # If zero filtered, still proceed on entire dataset as fallback
    if filtered_df.empty:
        print("No subjects matched filter keywords — proceeding with all emails as fallback.")
        filtered_df = df.copy()

    # Analyze each email
    processed_rows = []
    for idx, row in filtered_df.iterrows():
        body = row.get("body", "")
        subject = row.get("subject", "")
        sender = row.get("sender", "")

        priority = detect_priority(subject + " " + body)
        sentiment, sentiment_score = sentiment_label(body + " " + subject)
        phones = extract_phone_numbers(body)
        alt_emails = extract_emails(body, primary_sender=sender)
        product_ref = find_product_reference(subject + " " + body)

        processed = {
            "sender": sender,
            "subject": subject,
            "body": body,
            "sent_date": row.get("sent_date_parsed"),
            "priority": priority,
            "sentiment": sentiment,
            "sentiment_score": sentiment_score,
            "extracted_phones": ";".join(phones) if phones else "",
            "extracted_emails": ";".join(alt_emails) if alt_emails else "",
            "product_ref": product_ref or "",
        }
        processed_rows.append(processed)

    out_df = pd.DataFrame(processed_rows)

    # Sort by priority (Urgent first) then by date (most recent first if date present)
    def priority_sort_key(r):
        p = 0 if r["priority"] == "Urgent" else 1
        dt = r.get("sent_date")
        if isinstance(dt, datetime):
            t = dt.timestamp()
        else:
            t = 0
        return (p, -t)

    out_df["sort_key"] = out_df.apply(priority_sort_key, axis=1)
    out_df = out_df.sort_values("sort_key").drop(columns=["sort_key"])

    # Draft replies: try OpenAI if API key present else templated
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    use_openai = bool(api_key) and openai is not None
    if use_openai:
        print("OpenAI API key detected — using OpenAI to generate replies. If you did not intend this, unset OPENAI_API_KEY.")
    else:
        if api_key and openai is None:
            print("OPENAI_API_KEY set but openai package not available. Install openai package or remove the key.")
        print("Generating templated replies (no OpenAI).")

    replies = []
    for i, r in out_df.iterrows():
        try:
            if use_openai:
                reply = generate_openai_reply(api_key, r)
            else:
                reply = generate_templated_reply(r)
        except Exception as e:
            print(f"Error generating reply for {r.get('sender')}: {e}")
            reply = generate_templated_reply(r)
        replies.append(reply)

    out_df["draft_reply"] = replies

    # Save processed CSV
    print("Saving processed CSV:", PROCESSED_CSV)
    out_df.to_csv(PROCESSED_CSV, index=False)

    # Create basic analytics charts
    # Sentiment distribution
    sentiment_counts = out_df["sentiment"].value_counts().to_dict()
    priority_counts = out_df["priority"].value_counts().to_dict()

    fig1, ax1 = plt.subplots(figsize=(6,4))
    labels1 = list(sentiment_counts.keys())
    sizes1 = list(sentiment_counts.values())
    if sum(sizes1) == 0:
        labels1 = ["Neutral"]
        sizes1 = [1]
    ax1.pie(sizes1, labels=labels1, autopct='%1.1f%%', startangle=90)
    ax1.set_title("Sentiment Distribution")
    sent_chart = "sentiment_chart.png"
    fig1.savefig(sent_chart, bbox_inches="tight")
    plt.close(fig1)

    fig2, ax2 = plt.subplots(figsize=(6,4))
    labels2 = list(priority_counts.keys())
    sizes2 = list(priority_counts.values())
    if sum(sizes2) == 0:
        labels2 = ["Not urgent"]
        sizes2 = [1]
    ax2.bar(labels2, sizes2)
    ax2.set_title("Priority Counts")
    ax2.set_xlabel("Priority")
    ax2.set_ylabel("Number of emails")
    pri_chart = "priority_chart.png"
    fig2.savefig(pri_chart, bbox_inches="tight")
    plt.close(fig2)

    # Generate an HTML report
    print("Generating HTML report:", REPORT_HTML)
    html_parts = []
    html_parts.append("<html><head><meta charset='utf-8'><title>Processed Emails Report</title></head><body>")
    html_parts.append("<h1>Processed Support Emails Report</h1>")
    html_parts.append(f"<p>Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>")
    html_parts.append("<h2>Summary</h2>")
    html_parts.append("<ul>")
    html_parts.append(f"<li>Total emails in file: {len(df)}</li>")
    html_parts.append(f"<li>Filtered support-related emails processed: {len(out_df)}</li>")
    html_parts.append(f"<li>Urgent emails: {priority_counts.get('Urgent', 0)}</li>")
    html_parts.append(f"<li>Not urgent emails: {priority_counts.get('Not urgent', 0)}</li>")
    html_parts.append("</ul>")

    html_parts.append("<h2>Charts</h2>")
    html_parts.append(f"<img src='{sent_chart}' alt='Sentiment chart' style='max-width:600px;'><br>")
    html_parts.append(f"<img src='{pri_chart}' alt='Priority chart' style='max-width:600px;'><br>")

    html_parts.append("<h2>Processed Emails (Top 50 shown)</h2>")

    # Show top 50 rows in a table with key columns
    display_df = out_df.copy()
    # shorten body for display
    display_df["body_short"] = display_df["body"].apply(lambda b: (b[:150] + "...") if isinstance(b, str) and len(b) > 150 else b)
    display_df_small = display_df[["sender", "subject", "sent_date", "priority", "sentiment", "extracted_phones", "extracted_emails", "body_short", "draft_reply"]].head(50)
    html_table = display_df_small.to_html(classes="data", index=False, escape=True)
    html_parts.append(html_table)

    html_parts.append("<h3>How to use the draft replies</h3>")
    html_parts.append("<ol>")
    html_parts.append("<li>Open processed_emails.csv to see full draft replies for each message.</li>")
    html_parts.append("<li>Edit draft replies if needed and send via your email client (this script does not auto-send).</li>")
    html_parts.append("<li>If you want auto-send, I can provide an updated script using SMTP/Gmail API — let me know.</li>")
    html_parts.append("</ol>")

    html_parts.append("</body></html>")

    with open(REPORT_HTML, "w", encoding="utf-8") as f:
        f.write("\n".join(html_parts))

    # Open report in default browser
    path = os.path.abspath(REPORT_HTML)
    webbrowser.open(f"file://{path}")
    print("Report opened in your default browser.")
    print("Processing complete. Outputs:")
    print(" -", PROCESSED_CSV)
    print(" -", REPORT_HTML)

if __name__ == "__main__":
    main()
