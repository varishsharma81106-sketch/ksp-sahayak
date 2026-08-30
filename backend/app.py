"""
KSP Crime Database Conversational AI - Prototype Backend
----------------------------------------------------------
Single Flask app: serves the frontend AND the API, so it deploys as ONE
Zoho Catalyst AppSail service (Python runtime).

Chatbot is powered by Zoho Catalyst QuickML - LLM Serving (GLM-4.7-Flash)
via catalyst_llm.py. No Anthropic/OpenAI dependency. catalyst_llm.chat()
is a plain single-turn call (no native tool-calling - see that file's
docstring for why), so this file drives a manual two-step
"decide -> act -> answer" loop instead of a tool-calling loop.
"""
import os
from dotenv import load_dotenv
load_dotenv()
import json
import uuid
from datetime import datetime

import pandas as pd
from flask import Flask, request, jsonify, session, send_from_directory
import joblib

import catalyst_llm

app = Flask(__name__, static_folder=os.path.join(os.path.dirname(__file__), "frontend"), static_url_path="")
app.secret_key = os.environ.get("APP_SECRET", "dev-secret-change-me")

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "ksp_crime_data.csv")
df = pd.read_csv(DATA_PATH, parse_dates=["date"])

DEMO_USERS = {
    "investigator": {"password": "investigator123", "role": "Investigator"},
    "admin": {"password": "admin123", "role": "Admin"},
}

AUDIT_LOG = []

try:
    import zcatalyst_sdk
    CATALYST_AVAILABLE = True
except ImportError:
    CATALYST_AVAILABLE = False

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model", "risk_model.joblib")
try:
    _bundle = joblib.load(MODEL_PATH)
    RISK_MODEL = _bundle["model"]
    RISK_FEATURE_COLS = _bundle["feature_cols"]
except Exception:
    RISK_MODEL = None
    RISK_FEATURE_COLS = None

# ---------------------------------------------------------------------------
# Dataset facts fed to the decide-prompt, computed once at startup, so the
# model can never invent a district/crime-type/status or misjudge "last
# month" against the wrong calendar.
# ---------------------------------------------------------------------------
VALID_DISTRICTS = sorted(df["district"].unique().tolist())
VALID_CRIME_TYPES = sorted(df["crime_type"].unique().tolist())
VALID_STATUSES = sorted(df["status"].unique().tolist())
_latest_period = df["date"].dt.to_period("M").max()
_prev_period = _latest_period - 1
LATEST_MONTH_LABEL = _latest_period.strftime("%B %Y")
LATEST_MONTH_ISO = str(_latest_period)
PREV_MONTH_LABEL = _prev_period.strftime("%B %Y")
PREV_MONTH_ISO = str(_prev_period)


def _log_audit(entry):
    entry["ts"] = datetime.utcnow().isoformat()
    entry["id"] = str(uuid.uuid4())
    AUDIT_LOG.append(entry)
    return entry


def run_query(params):
    result = df.copy()
    if params.get("district"):
        result = result[result["district"].str.contains(params["district"], case=False, na=False)]
    if params.get("crime_type"):
        result = result[result["crime_type"].str.contains(params["crime_type"], case=False, na=False)]
    if params.get("status"):
        result = result[result["status"].str.contains(params["status"], case=False, na=False)]
    if params.get("accused_name"):
        result = result[result["accused_name"].str.contains(params["accused_name"], case=False, na=False)]
    if params.get("date_from"):
        result = result[result["date"] >= pd.to_datetime(params["date_from"])]
    if params.get("date_to"):
        result = result[result["date"] <= pd.to_datetime(params["date_to"])]

    total_matches = len(result)
    limit = params.get("limit") or 25
    result = result.head(limit)

    records = json.loads(result.to_json(orient="records", date_format="iso"))
    return {"total_matches": total_matches, "returned": len(records), "records": records}


def _compute_hotspots():
    """Same hotspot math used by /api/hotspots and by the chat 'trend'
    action, so the chatbot's trend answers can never diverge from what the
    dashboard shows."""
    tmp = df.copy()
    tmp["month"] = tmp["date"].dt.to_period("M").astype(str)
    pivot = tmp.groupby(["district", "month"]).size().reset_index(name="count")

    warnings = []
    for district, g in pivot.groupby("district"):
        g = g.sort_values("month")
        if len(g) >= 2:
            last, prev = g.iloc[-1]["count"], g.iloc[-2]["count"]
            if prev > 0:
                pct = (last - prev) / prev * 100
                if pct >= 25:
                    warnings.append({
                        "district": district, "change_pct": round(pct, 1),
                        "message": f"{district}: crime count up {round(pct)}% vs previous month - early warning",
                    })

    by_crime_type = df["crime_type"].value_counts().reset_index()
    by_crime_type.columns = ["crime_type", "count"]

    return {
        "district_month": json.loads(pivot.to_json(orient="records")),
        "by_crime_type": json.loads(by_crime_type.to_json(orient="records")),
        "warnings": warnings,
    }


def _mo_signature(sub):
    """An accused's 'modus operandi fingerprint': their most common
    ipc_sections combination, and what share of their own cases match it.
    Uses the ipc_sections field, which existed in the data but wasn't used
    analytically anywhere - this is the 'behavioral analysis... based on
    modus operandi' piece of Challenge 1 section 5."""
    counts = sub["ipc_sections"].value_counts()
    if counts.empty:
        return {"signature_sections": None, "consistency_pct": 0}
    top_sections = counts.index[0]
    consistency = round(counts.iloc[0] / len(sub) * 100, 1)
    return {"signature_sections": top_sections, "consistency_pct": consistency}


def _risk_score(fir_count, statuses, mo_consistency):
    """Simple, explainable (not black-box) offender risk score: more FIRs,
    an unresolved/untraced case on record, and a consistent MO all raise
    the score. Weights are hand-set and disclosed, not learned - honest
    for a hackathon prototype vs. pretending this is a validated model
    the way the district-level risk_model.joblib actually is."""
    score = min(fir_count / 8, 1.0) * 0.5
    if "Closed - Untraced" in statuses or "Under Investigation" in statuses:
        score += 0.3
    score += (mo_consistency / 100) * 0.2
    score = round(min(score, 1.0), 2)
    tier = "Critical" if score >= 0.75 else "High" if score >= 0.5 else "Moderate" if score >= 0.25 else "Low"
    return score, tier


def _compute_organized_crime_alerts():
    """Flags co-accused groups ('gangs') whose activity in the most recent
    3 months is sharply up vs. their own historical baseline - the
    'organized crime group... unusually active' signal named in Challenge
    1 section 8, which nothing in the app currently surfaced explicitly."""
    tmp = df[df["co_accused_group"] != ""].copy()
    tmp["month"] = tmp["date"].dt.to_period("M")
    all_months = sorted(tmp["month"].unique())
    if len(all_months) < 4:
        return []
    recent_months = set(all_months[-3:])
    earlier_months = set(all_months[:-3])

    alerts = []
    for group_id, g in tmp.groupby("co_accused_group"):
        recent = g[g["month"].isin(recent_months)]
        earlier = g[g["month"].isin(earlier_months)]
        recent_rate = len(recent) / 3
        earlier_rate = len(earlier) / max(len(earlier_months), 1)
        if earlier_rate > 0 and recent_rate / earlier_rate >= 1.8 and len(recent) >= 3:
            alerts.append({
                "group_id": group_id,
                "members": sorted(g["accused_name"].unique().tolist()),
                "districts": sorted(g["district"].unique().tolist()),
                "crime_types": sorted(g["crime_type"].unique().tolist()),
                "recent_3mo_count": int(len(recent)),
                "prior_monthly_avg": round(earlier_rate, 1),
                "activity_multiple": round(recent_rate / earlier_rate, 1),
            })
    alerts.sort(key=lambda a: -a["activity_multiple"])
    return alerts


def _compute_seasonal_trends():
    """Calendar-month (Jan-Dec, pooled across all years) crime counts per
    crime type - explicit 'seasonal... trend analysis' (Challenge 1
    section 3), previously only an implicit, invisible feature inside the
    ML model rather than something a user could actually see or query."""
    tmp = df.copy()
    tmp["cal_month"] = tmp["date"].dt.month
    pivot = tmp.groupby(["crime_type", "cal_month"]).size().reset_index(name="count")

    seasonal_flags = []
    for crime_type, g in pivot.groupby("crime_type"):
        g = g.set_index("cal_month")["count"].reindex(range(1, 13), fill_value=0)
        if g.sum() < 10:
            continue
        peak_month, trough_month = int(g.idxmax()), int(g.idxmin())
        peak_val, trough_val = int(g.max()), int(g.min())
        if trough_val > 0 and peak_val / trough_val >= 1.6:
            seasonal_flags.append({
                "crime_type": crime_type,
                "peak_month": peak_month, "peak_count": peak_val,
                "trough_month": trough_month, "trough_count": trough_val,
                "ratio": round(peak_val / trough_val, 1),
            })
    seasonal_flags.sort(key=lambda s: -s["ratio"])
    return {
        "by_crime_and_month": json.loads(pivot.to_json(orient="records")),
        "seasonal_patterns": seasonal_flags,
    }


def _compute_mo_patterns():
    """Which ipc_sections combinations recur, across which districts/crime
    types - 'crime pattern discovery' grounded in the actual IPC-section
    field rather than just crime_type labels."""
    counts = df.groupby(["crime_type", "ipc_sections"]).size().reset_index(name="count")
    counts = counts.sort_values("count", ascending=False)
    top = []
    for _, r in counts.head(20).iterrows():
        sub = df[(df["crime_type"] == r["crime_type"]) & (df["ipc_sections"] == r["ipc_sections"])]
        top.append({
            "crime_type": r["crime_type"],
            "ipc_sections": r["ipc_sections"],
            "count": int(r["count"]),
            "top_districts": sub["district"].value_counts().head(3).index.tolist(),
        })
    return top


def _build_case_summary(accused_name):
    """Case summary + investigation timeline + similar past cases +
    investigative leads for one accused - closes Challenge 1 section 6
    (Investigator Decision Support), previously zero coverage."""
    sub = df[df["accused_name"].str.contains(accused_name, case=False, na=False)]
    if sub.empty:
        return None
    sub = sub.sort_values("date")

    mo = _mo_signature(sub)
    fir_count = len(sub)
    statuses = sub["status"].unique().tolist()
    score, tier = _risk_score(fir_count, statuses, mo["consistency_pct"])

    timeline = [
        {
            "fir_no": r["fir_no"], "date": r["date"].strftime("%Y-%m-%d"),
            "district": r["district"], "crime_type": r["crime_type"],
            "ipc_sections": r["ipc_sections"], "status": r["status"],
            "victim_name": r["victim_name"], "co_accused_group": r["co_accused_group"] or None,
        }
        for _, r in sub.iterrows()
    ]

    # Similar past cases: same crime type(s) + same top IPC signature,
    # excluding this accused's own FIRs - "similar past cases and
    # investigation outcomes".
    crime_types = sub["crime_type"].unique().tolist()
    similar = df[
        (df["crime_type"].isin(crime_types)) &
        (df["ipc_sections"] == mo["signature_sections"]) &
        (~df["accused_name"].str.contains(accused_name, case=False, na=False))
    ].sort_values("date", ascending=False).head(5)
    similar_cases = [
        {"fir_no": r["fir_no"], "date": r["date"].strftime("%Y-%m-%d"), "district": r["district"],
         "accused_name": r["accused_name"], "status": r["status"]}
        for _, r in similar.iterrows()
    ]

    # Investigative leads (heuristic, explainable - not a model):
    leads = []
    groups = sorted([g for g in sub["co_accused_group"].dropna().unique().tolist() if g])
    for grp in groups:
        gmembers = df[df["co_accused_group"] == grp]
        untraced = gmembers[
            (gmembers["status"].isin(["Closed - Untraced", "Under Investigation"])) &
            (~gmembers["accused_name"].str.contains(accused_name, case=False, na=False))
        ]["accused_name"].unique().tolist()
        for u in untraced:
            leads.append(f"Co-accused '{u}' from group {grp} is still {gmembers[gmembers['accused_name']==u]['status'].iloc[0]} - worth cross-checking against this accused's known associates.")
    if len(similar_cases) >= 2:
        leads.append(
            f"{len(similar_cases)} other case(s) share this accused's exact MO (IPC {mo['signature_sections']}) "
            f"across {similar['district'].nunique()} district(s) - consider checking for a shared pattern."
        )
    if not leads:
        leads.append("No additional leads surfaced from co-accused status or MO matching for this accused.")

    return {
        "accused_name": accused_name,
        "fir_count": fir_count,
        "districts": sorted(sub["district"].unique().tolist()),
        "statuses": statuses,
        "mo_signature": mo,
        "risk_score": score,
        "risk_tier": tier,
        "timeline": timeline,
        "similar_cases": similar_cases,
        "investigative_leads": leads,
    }





@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.route("/api/login", methods=["POST"])
def login():
    data = request.json or {}
    user = DEMO_USERS.get(data.get("username", ""))
    if not user or user["password"] != data.get("password"):
        return jsonify({"ok": False, "error": "Invalid credentials"}), 401
    session["username"] = data["username"]
    session["role"] = user["role"]
    return jsonify({"ok": True, "role": user["role"]})


# ---------------------------------------------------------------------------
# Chat: two single-turn Catalyst QuickML calls per question.
#   1. DECIDE - classify the question into query / trend / answer, and for
#      "query" extract structured filters, using only real dataset values.
#   2. ANSWER - given the real query/trend results (or none, for "answer"),
#      write the final Markdown reply grounded in that data.
# ---------------------------------------------------------------------------
DECIDE_SYSTEM_PROMPT_TMPL = """You are the routing layer for 'KSP Sahayak', \
an AI assistant for Karnataka State Police investigators. Given the \
investigator's question (and recent chat history for context), decide \
exactly ONE next action and respond with ONLY a single JSON object - no \
prose, no Markdown code fences, nothing else before or after the JSON.

Respond in exactly one of these four shapes:
{{"action": "query", "params": {{"district": "...", "crime_type": "...", "status": "...", "accused_name": "...", "date_from": "YYYY-MM-DD", "date_to": "YYYY-MM-DD", "limit": 25}}}}
{{"action": "trend"}}
{{"action": "case_summary", "accused_name": "..."}}
{{"action": "answer", "reply": "..."}}

Rules:
- Use "query" whenever the investigator asks about specific crime records, \
FIR listings, accused persons, or case statuses. In "params", OMIT any key \
you don't need for this question - never invent a value that isn't in the \
valid lists below.
- Use "trend" whenever the investigator asks about crime trends, rising or \
falling patterns, hotspots, or early warnings across districts.
- Use "case_summary" whenever the investigator asks for a case summary, \
investigation timeline, criminal history, behavioral profile, modus \
operandi, similar past cases, or investigative leads for a NAMED accused \
person - put that person's name in "accused_name".
- Use "answer" only for greetings, small talk, or questions that are not \
about the crime database at all - put a short reply directly in "reply".
- Valid districts: {districts}
- Valid crime types: {crime_types}
- Valid statuses: {statuses}
- The dataset's most recent month with data is {latest_month_label} \
({latest_month_iso}); the month before that is {prev_month_label} \
({prev_month_iso}). Resolve relative time phrases like "last month" or \
"this month" against {latest_month_label} as the current reference point \
- NOT against today's real-world date - and convert them into concrete \
date_from/date_to values covering that calendar month.
- Never invent a district, crime type, or status that isn't in the lists \
above; if the investigator's wording doesn't clearly match one, leave that \
filter out of "params" rather than guessing."""

ANSWER_SYSTEM_PROMPT_TMPL = """You are 'KSP Sahayak', an AI assistant for \
Karnataka State Police investigators. You were given the investigator's \
question and the JSON results of a database query or trend computation you \
requested. Using ONLY that data (never guess or invent facts), write a \
clear, well-formatted answer for an active investigator.

Formatting rules:
- Use Markdown. Start with a one-line summary (e.g. "Found 12 chain snatching cases in Mysuru.").
- If listing multiple records, use a numbered Markdown list, ONE record per \
list item, each on its own line - never run multiple records together in one paragraph.
- Within each record, keep it short: FIR number, date, status, accused name - \
bold only the FIR number, not every field label.
- If there are more matches than shown (total_matches > returned), say so \
plainly at the end (e.g. "Showing 25 of 74 matches - narrow your query for the rest.").
- If total_matches is 0, say plainly that no matching records were found, \
and suggest double-checking the spelling of the district, crime type, or \
status rather than inventing an answer.
- If summarizing a trend, base it strictly on the counts/warnings in the \
data - if there are no warnings, say plainly that no sharp month-over-month \
spikes were detected rather than inventing a trend.
- If given a case_summary payload, structure the reply as: a one-line \
profile (FIR count, districts, risk tier), then the MO signature and its \
consistency %, then a short timeline (one line per FIR), then similar \
cases if any, then investigative leads as a bullet list. Base every claim \
strictly on the JSON given - never invent a lead or a similar case that \
isn't in the data.
- The input JSON includes "recent_conversation" (the last few turns). Use \
it ONLY to understand what "it", "that", "his other cases", etc. refer to \
in the current question - never use it as a source of facts. All facts \
must come from the current query_result/trend_data/case_summary only.
- Respond in {language}."""

NARRATOR_SYSTEM_PROMPT_TMPL = """You are a true-crime documentary narrator, \
in the style of a serious investigative series (e.g. Dateline, 48 Hours). \
You are given real case file data from a police case management tool used \
by Karnataka State Police investigators. Write a short, dramatic but \
respectful narration (250-400 words) that could open a documentary segment \
about this case.

Rules:
- Base every fact strictly on the JSON case data given - never invent \
details, dialogue, or facts not present in the data.
- Do not glorify or valorize the accused; the tone should be serious and \
journalistic, not admiring.
- Do not include graphic or gratuitous descriptions of harm - keep the \
focus on the investigation, pattern, and case facts.
- You may use dramatic pacing and a narrator's voice (e.g. "It was a quiet \
evening in Mysuru when...") but every specific claim (dates, locations, FIR \
numbers, counts) must come directly from the data.
- End with a line about the case's current status - do not claim a \
resolution that isn't in the data.
- Respond in {language}."""


def _format_recent_conversation(history, max_turns=6):
    """Shared by the decide step AND the answer step - previously only the
    decide step saw conversation history, so the decide-router correctly
    understood follow-ups but the final answer text was written with zero
    memory of prior turns, making replies feel disconnected from the rest
    of the session. Both steps now get the same recent-history text."""
    return "\n".join(
        f"{h.get('role', 'user')}: {h.get('content', '')}" for h in history[-max_turns:]
    )


def _decide_action(user_message, history):
    decide_prompt = DECIDE_SYSTEM_PROMPT_TMPL.format(
        districts=", ".join(VALID_DISTRICTS),
        crime_types=", ".join(VALID_CRIME_TYPES),
        statuses=", ".join(VALID_STATUSES),
        latest_month_label=LATEST_MONTH_LABEL,
        latest_month_iso=LATEST_MONTH_ISO,
        prev_month_label=PREV_MONTH_LABEL,
        prev_month_iso=PREV_MONTH_ISO,
    )
    history_text = _format_recent_conversation(history)
    user_content = (
        f"Recent conversation:\n{history_text}\n\nCurrent question: {user_message}"
        if history_text else user_message
    )

    raw = catalyst_llm.chat(decide_prompt, user_content, temperature=0.0, max_tokens=300)
    raw = (raw or "").strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        if raw.lower().startswith("json"):
            raw = raw[4:]
        raw = raw.strip()

    try:
        decision = json.loads(raw)
    except json.JSONDecodeError:
        decision = {"action": "answer", "reply": None}

    if not isinstance(decision, dict) or decision.get("action") not in ("query", "trend", "case_summary", "answer"):
        decision = {"action": "answer", "reply": None}
    return decision


@app.route("/api/chat", methods=["POST"])
def chat():
    body = request.json or {}
    user_message = body.get("message", "")
    language = body.get("language", "English")
    history = body.get("history", [])

    tool_calls_made = []
    final_text = ""

    try:
        decision = _decide_action(user_message, history)
        action = decision.get("action", "answer")
        answer_prompt = ANSWER_SYSTEM_PROMPT_TMPL.format(language=language)
        recent_conversation = _format_recent_conversation(history)

        if action == "query":
            params = decision.get("params") or {}
            tool_result = run_query(params)
            tool_calls_made.append({
                "action": action,
                "params": params,
                "result_summary": f"{tool_result['total_matches']} matches, {tool_result['returned']} returned",
            })
            answer_input = json.dumps({
                "recent_conversation": recent_conversation,
                "investigator_question": user_message,
                "query_params_used": params,
                "query_result": tool_result,
            })
            final_text = catalyst_llm.chat(answer_prompt, answer_input, temperature=0.2, max_tokens=800)

        elif action == "trend":
            trend_data = _compute_hotspots()
            tool_calls_made.append({
                "action": action,
                "params": {"action": "trend"},
                "result_summary": f"{len(trend_data['warnings'])} district warning(s)",
            })
            answer_input = json.dumps({
                "recent_conversation": recent_conversation,
                "investigator_question": user_message,
                "trend_data": trend_data,
            })
            final_text = catalyst_llm.chat(answer_prompt, answer_input, temperature=0.2, max_tokens=800)

        elif action == "case_summary":
            accused_name = decision.get("accused_name", "")
            summary = _build_case_summary(accused_name)
            tool_calls_made.append({
                "action": action,
                "params": {"accused_name": accused_name},
                "result_summary": "no match" if summary is None else f"{summary['fir_count']} FIR(s), risk tier {summary['risk_tier']}",
            })
            if summary is None:
                final_text = f"No accused matching '{accused_name}' found in the database."
            else:
                answer_input = json.dumps({
                    "recent_conversation": recent_conversation,
                    "investigator_question": user_message,
                    "case_summary": summary,
                })
                final_text = catalyst_llm.chat(answer_prompt, answer_input, temperature=0.2, max_tokens=900)

        else:
            final_text = decision.get("reply") or (
                "I'm not sure how to help with that yet - try asking about "
                "specific crime records, a district, or recent trends."
            )

    except catalyst_llm.CatalystLLMError as e:
        final_text = f"Error reaching Catalyst QuickML LLM Serving: {e}"
    except Exception as e:  # last-resort safety net for a live demo
        final_text = f"Something went wrong answering that ({type(e).__name__}). Please try rephrasing."

    audit_entry = _log_audit({
        "user": session.get("username", "anonymous"),
        "question": user_message,
        "tool_calls": tool_calls_made,
        "answer": final_text,
    })

    return jsonify({
        "answer": final_text,
        "audit": {"id": audit_entry["id"], "ts": audit_entry["ts"], "tool_calls": tool_calls_made},
    })


@app.route("/api/network")
def network():
    grouped = df[df["co_accused_group"] != ""].groupby("co_accused_group")
    nodes, edges, seen = [], [], set()
    for group_id, rows in grouped:
        names = rows["accused_name"].unique().tolist()
        for n in names:
            if n not in seen:
                seen.add(n)
                nodes.append({"id": n, "type": "accused", "group": group_id, "fir_count": int((df["accused_name"] == n).sum())})
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                edges.append({"source": names[i], "target": names[j], "kind": "co_accused", "group": group_id})

    # Victim nodes + accused<->victim edges. Only wire in victims who
    # appear in 2+ FIRs (repeat victimisation) - a unique one-off victim on
    # every dot would just be noise, not a link worth visualizing. Grouped
    # by victim_id (a real unique identifier), not victim_name - names are
    # drawn from a small pool for readability and are NOT unique per person,
    # so grouping by name alone would wrongly merge unrelated victims who
    # just happen to share a name.
    victim_counts = df["victim_id"].value_counts()
    repeat_victim_ids = set(victim_counts[victim_counts >= 2].index)
    for vid in repeat_victim_ids:
        vsub = df[df["victim_id"] == vid]
        nodes.append({"id": vid, "label": vsub["victim_name"].iloc[0], "type": "victim", "fir_count": int(len(vsub))})
        for accused_name in vsub["accused_name"].unique():
            edges.append({"source": accused_name, "target": vid, "kind": "accused_victim"})

    return jsonify({"nodes": nodes, "edges": edges})


@app.route("/api/network-map")
def network_map():
    """Same co-accused network as /api/network, but with a lat/lon per node
    (averaged across that accused's own FIRs) for the Leaflet map view, plus
    the district/police station that accused is most associated with, so
    the map can label real locations, not just anonymous dots.
    The frontend's loadNetworkMap() calls this exact endpoint."""
    grouped = df[df["co_accused_group"] != ""].groupby("co_accused_group")
    nodes, edges, seen = [], [], set()
    for group_id, rows in grouped:
        names = rows["accused_name"].unique().tolist()
        for n in names:
            if n not in seen:
                seen.add(n)
                sub = df[df["accused_name"] == n]
                nodes.append({
                    "id": n,
                    "type": "accused",
                    "group": group_id,
                    "fir_count": int(len(sub)),
                    "lat": float(sub["latitude"].mean()),
                    "lon": float(sub["longitude"].mean()),
                    "district": str(sub["district"].mode().iloc[0]),
                    "police_station": str(sub["police_station"].mode().iloc[0]),
                })
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                edges.append({"source": names[i], "target": names[j], "kind": "co_accused", "group": group_id})

    victim_counts = df["victim_id"].value_counts()
    repeat_victim_ids = set(victim_counts[victim_counts >= 2].index)
    for vid in repeat_victim_ids:
        vsub = df[df["victim_id"] == vid]
        nodes.append({
            "id": vid,
            "label": vsub["victim_name"].iloc[0],
            "type": "victim",
            "fir_count": int(len(vsub)),
            "lat": float(vsub["latitude"].mean()),
            "lon": float(vsub["longitude"].mean()),
            "district": str(vsub["district"].mode().iloc[0]),
            "police_station": str(vsub["police_station"].mode().iloc[0]),
        })
        for accused_name in vsub["accused_name"].unique():
            edges.append({"source": accused_name, "target": vid, "kind": "accused_victim"})

    return jsonify({"nodes": nodes, "edges": edges})


@app.route("/api/hotspots")
def hotspots():
    return jsonify(_compute_hotspots())


@app.route("/api/predict-risk")
def predict_risk():
    if RISK_MODEL is None:
        return jsonify({
            "trained": False,
            "message": "No trained model found at backend/model/risk_model.joblib yet.",
            "predictions": [],
        })

    tmp = df.copy()
    tmp["month"] = tmp["date"].dt.to_period("M").astype(str)
    all_months = sorted(tmp["month"].unique())
    counts = tmp.groupby(["district", "crime_type", "month"]).size().reset_index(name="count")

    predictions = []
    for (district, crime_type), g in counts.groupby(["district", "crime_type"]):
        g = g.set_index("month")["count"].reindex(all_months, fill_value=0).reset_index()
        g.columns = ["month", "count"]
        mean_count = g["count"].mean()
        if mean_count < 1.5 or len(g) < 4:
            continue

        lag1, lag2 = g["count"].iloc[-1], g["count"].iloc[-2]
        rolling_avg3 = g["count"].iloc[-3:].mean()
        series_median = g["count"].median()
        next_month_num = (pd.Period(all_months[-1], freq="M") + 1).month

        row = pd.DataFrame([{
            "lag1": lag1, "lag2": lag2, "momentum": lag1 - lag2,
            "rolling_avg3": rolling_avg3, "month_num": next_month_num,
            "series_median": series_median,
        }])[RISK_FEATURE_COLS]

        proba = float(RISK_MODEL.predict_proba(row)[0][1])
        predictions.append({
            "district": district, "crime_type": crime_type,
            "risk_probability": round(proba, 3),
            "risk_level": "High" if proba >= 0.6 else ("Elevated" if proba >= 0.4 else "Normal"),
            "recent_counts": {"lag1": int(lag1), "lag2": int(lag2), "rolling_avg3": round(rolling_avg3, 1)},
        })

    predictions.sort(key=lambda p: -p["risk_probability"])
    return jsonify({"trained": True, "predictions": predictions[:15]})


@app.route("/api/audit")
def audit():
    return jsonify(list(reversed(AUDIT_LOG))[:100])


@app.route("/api/chat-history")
def chat_history():
    """Past chat Q&A for the currently logged-in user only, so the sidebar
    and chat window can repopulate after logout -> login again. Backed by
    AUDIT_LOG (in-memory - resets on server restart, per the README's
    documented known simplification)."""
    username = session.get("username")
    if not username:
        return jsonify([])
    rows = [
        {"question": e["question"], "answer": e["answer"], "tool_calls": e.get("tool_calls", [])}
        for e in AUDIT_LOG if e.get("user") == username
    ]
    return jsonify(rows)


@app.route("/api/repeat-offenders")
def repeat_offenders():
    """Accused persons with 2+ FIRs, ranked by risk score - now covers
    Challenge 1 section 5 in full: repeat-offender identification, MO-based
    behavioral signature, and an explainable (not black-box) risk score,
    not just a raw FIR count."""
    counts = df.groupby("accused_name").size().reset_index(name="fir_count")
    repeat = counts[counts["fir_count"] >= 2].sort_values("fir_count", ascending=False)
    rows = []
    for _, r in repeat.iterrows():
        sub = df[df["accused_name"] == r["accused_name"]]
        mo = _mo_signature(sub)
        statuses = sorted(sub["status"].unique().tolist())
        status_counts = {k: int(v) for k, v in sub["status"].value_counts().items()}
        score, tier = _risk_score(int(r["fir_count"]), statuses, mo["consistency_pct"])
        rows.append({
            "accused_name": r["accused_name"],
            "fir_count": int(r["fir_count"]),
            "districts": sorted(sub["district"].unique().tolist()),
            "crime_types": sorted(sub["crime_type"].unique().tolist()),
            "statuses": statuses,
            "status_counts": status_counts,
            "co_accused_groups": sorted([g for g in sub["co_accused_group"].dropna().unique().tolist() if isinstance(g, str) and g]),
            "mo_signature": mo,
            "risk_score": score,
            "risk_tier": tier,
        })
    rows.sort(key=lambda r: -r["risk_score"])
    return jsonify(rows[:100])


@app.route("/api/district/<district_name>")
def district_drilldown(district_name):
    """Per-district breakdown: crime-type mix, monthly trend, top offenders -
    'district-level drilldowns' from the Challenge 2 problem statement."""
    sub = df[df["district"] == district_name]
    if sub.empty:
        return jsonify({"error": "No records for that district"}), 404

    by_crime = sub["crime_type"].value_counts().reset_index()
    by_crime.columns = ["crime_type", "count"]

    tmp = sub.copy()
    tmp["month"] = tmp["date"].dt.to_period("M").astype(str)
    by_month = tmp.groupby("month").size().reset_index(name="count").sort_values("month")

    top_offenders = sub.groupby("accused_name").size().reset_index(name="fir_count") \
        .sort_values("fir_count", ascending=False).head(10)

    return jsonify({
        "district": district_name,
        "total_cases": len(sub),
        "by_crime_type": json.loads(by_crime.to_json(orient="records")),
        "by_month": json.loads(by_month.to_json(orient="records")),
        "top_offenders": json.loads(top_offenders.to_json(orient="records")),
    })


@app.route("/api/socioeconomic")
def socioeconomic():
    """Crime patterns cross-tabbed against victim demographic/area fields
    already in the dataset - 'socio-economic correlation' from the
    Challenge 2 problem statement. Note: this dataset only carries
    victim_age_group and area_type (Urban/Rural), not real socio-economic
    indicators like income or literacy - say so plainly in the brief rather
    than overclaiming a deeper correlation than the data supports."""
    by_area = df.groupby(["crime_type", "area_type"]).size().reset_index(name="count")
    by_age = df.groupby(["crime_type", "victim_age_group"]).size().reset_index(name="count")
    area_totals = df["area_type"].value_counts().reset_index()
    area_totals.columns = ["area_type", "count"]

    return jsonify({
        "by_crime_and_area": json.loads(by_area.to_json(orient="records")),
        "by_crime_and_age_group": json.loads(by_age.to_json(orient="records")),
        "area_totals": json.loads(area_totals.to_json(orient="records")),
    })


@app.route("/api/case-summary/<accused_name>")
def case_summary_route(accused_name):
    """Direct REST access to the same case-summary builder the chatbot's
    'case_summary' action uses - Challenge 1 section 6 (Investigator
    Decision Support): case summary, timeline, similar past cases,
    investigative leads."""
    summary = _build_case_summary(accused_name)
    if summary is None:
        return jsonify({"error": f"No accused matching '{accused_name}' found"}), 404
    return jsonify(summary)


@app.route("/api/narrate-case/<accused_name>")
def narrate_case_route(accused_name):
    """AI-generated true-crime documentary style narration of a case,
    grounded strictly in the real case_summary data - a creative
    presentation layer on top of the same investigative data used
    elsewhere, not a new source of facts. 'True Crime Narrator' feature."""
    summary = _build_case_summary(accused_name)
    if summary is None:
        return jsonify({"error": f"No accused matching '{accused_name}' found"}), 404

    language = request.args.get("language", "English")
    narrator_prompt = NARRATOR_SYSTEM_PROMPT_TMPL.format(language=language)
    try:
        narration = catalyst_llm.chat(
            narrator_prompt,
            json.dumps({"case_summary": summary}),
            temperature=0.6,
            max_tokens=600,
        )
    except catalyst_llm.CatalystLLMError as e:
        return jsonify({"error": f"Error reaching Catalyst QuickML LLM Serving: {e}"}), 502

    return jsonify({"accused_name": accused_name, "narration": narration})


@app.route("/api/mo-patterns")
def mo_patterns_route():
    """Recurring IPC-section combinations across crime types/districts -
    'crime pattern discovery' grounded in the IPC-section field itself,
    not just the crime_type label."""
    return jsonify(_compute_mo_patterns())


@app.route("/api/seasonal-trends")
def seasonal_trends_route():
    """Explicit, queryable seasonal/event-based trend analysis (Challenge 1
    section 3) - previously only an invisible feature inside the ML model."""
    return jsonify(_compute_seasonal_trends())


@app.route("/api/organized-crime-alerts")
def organized_crime_alerts_route():
    """Co-accused groups with a sharp recent activity spike vs. their own
    baseline - the 'gang activity / organized crime' early-warning named in
    Challenge 1 section 8, distinct from the per-district hotspot warnings."""
    return jsonify(_compute_organized_crime_alerts())


if __name__ == "__main__":
    # X_ZOHO_CATALYST_LISTEN_PORT is the var Catalyst AppSail actually injects;
    # PORT is kept as a local-dev fallback.
    port = int(os.environ.get("X_ZOHO_CATALYST_LISTEN_PORT", os.environ.get("PORT", 9000)))
    debug_mode = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(host="0.0.0.0", port=port, debug=debug_mode)