"""
Synthetic multi-channel customer data generator.

Produces a premium-card customer base whose interactions are scattered across
four channels (mobile app, web, call center, in-person desks/lounges). Each
event carries only the identifiers that channel would really observe, with
realistic noise so identity resolution is a genuine problem:

* web visitors are often anonymous (cookie + IP only) and cookies rotate
* typed emails and spoken names contain typos
* callers sometimes ring from an unregistered work phone
* households share a home IP and sometimes a tablet; mobile carriers put many
  customers behind the same CGNAT IPs; offices share egress IPs
* card last-4 digits collide across customers

Ground truth (true customer, true journey) is kept in separate columns for
training and evaluation only; nothing downstream reads it at inference time.

The 30-day churn label is drawn from a latent model driven by the friction a
customer experienced, unresolved issues, escalations, tenure, tier and a
hidden patience trait, so a model trained on observed journey behaviour can
learn it but not perfectly.

Usage:
    python -m backend.data.generator --scale full
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
import zlib
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from backend import config

HORIZON_END = datetime(2026, 7, 31, tzinfo=timezone.utc).timestamp()
HORIZON_DAYS = 180

FIRST = (
    "Aarav Aditi Ahmed Aiko Alejandro Alex Amara Amelia Ana Ananya Andre Anika Arjun Aria Ava Ayaan "
    "Benjamin Bianca Carlos Chen Chloe Daniel Deepa Diego Elena Eli Emily Emma Ethan Fatima Felix Gabriel "
    "Grace Hana Hannah Haruto Ibrahim Isabella Isla Ivan Jack James Jasmine Javier Ji-woo Jonas Jordan "
    "Julia Kabir Kai Karan Kenji Laila Lars Leah Leo Liam Lucas Lucia Maya Mei Mia Mohammed Nadia Naomi "
    "Nikhil Noah Nora Olivia Omar Priya Rahul Rania Riya Rohan Sakura Samuel Sara Sebastian Sofia Sophie "
    "Tanvi Theo Tomas Valentina Victor Vikram Wei William Yara Yusuf Zara Zoe"
).split()
LAST = (
    "Abe Agarwal Ahmed Ali Alvarez Anderson Bauer Bose Brown Chen Costa Das Davis Dubois Fernandes Fischer "
    "Garcia Ghosh Gonzalez Gupta Hall Hansen Hernandez Hoffmann Ito Iyer Jain Jensen Johnson Kapoor Kato "
    "Khan Kim Kumar Lee Lopez Martin Martinez Mehta Mendes Miller Moore Mueller Murphy Nair Nakamura Nguyen "
    "Novak O'Brien Okafor Park Patel Perez Petrov Pillai Ramirez Rao Reddy Rossi Saito Sanchez Sato Schmidt "
    "Shah Sharma Silva Singh Smith Suzuki Tanaka Taylor Thomas Torres Verma Wagner Walker Wang Weber Wilson "
    "Wong Yamamoto Yang Yilmaz Young Zhang"
).split()
DOMAINS = ["gmail.com", "outlook.com", "yahoo.com", "icloud.com", "protonmail.com", "hotmail.com",
           "bluepeak.co", "atlasmail.net", "fastmail.com"]
CITIES = [  # (city, airport code, country phone prefix)
    ("New York, NY", "JFK", "+1"), ("San Francisco, CA", "SFO", "+1"), ("Chicago, IL", "ORD", "+1"),
    ("Atlanta, GA", "ATL", "+1"), ("Seattle, WA", "SEA", "+1"), ("Austin, TX", "AUS", "+1"),
    ("Miami, FL", "MIA", "+1"), ("Boston, MA", "BOS", "+1"), ("London, UK", "LHR", "+44"),
    ("Delhi, India", "DEL", "+91"), ("Mumbai, India", "BOM", "+91"), ("Bengaluru, India", "BLR", "+91"),
    ("Singapore", "SIN", "+65"), ("Dubai, UAE", "DXB", "+971"), ("Tokyo, Japan", "HND", "+81"),
]
TIERS = ["Classic", "Gold", "Platinum", "Elite"]
TIER_WEIGHTS = [0.45, 0.30, 0.18, 0.07]
TIER_SPEND = {"Classic": 4_000, "Gold": 12_000, "Platinum": 35_000, "Elite": 120_000}

# issue -> (difficulty, sampling weight, transaction amount range or None)
ISSUES = {
    "routine_account_review": (0.10, 0.20, None),
    "statement_question": (0.30, 0.10, None),
    "payment_declined": (0.65, 0.10, (40, 3_000)),
    "login_problem": (0.55, 0.10, None),
    "dispute_status": (0.70, 0.08, (25, 5_000)),
    "fraud_alert": (0.75, 0.06, (10, 8_000)),
    "card_replacement": (0.45, 0.07, None),
    "travel_booking": (0.40, 0.08, (200, 12_000)),
    "rewards_redemption": (0.35, 0.09, None),
    "fee_reversal": (0.60, 0.07, (25, 695)),
    "address_change": (0.25, 0.05, None),
}
ISSUE_NAMES = list(ISSUES)
ISSUE_WEIGHTS = [v[1] for v in ISSUES.values()]

CHANNELS = ["app", "web", "call_center", "in_person"]
RESOLVE_POWER = {"app": 0.45, "web": 0.40, "call_center": 0.75, "in_person": 0.85}
EVENTS_OK = {
    "app": ["app_open", "balance_view", "rewards_view", "card_controls", "chat_message", "payment_attempt"],
    "web": ["page_view", "login", "form_submit", "statement_download", "search_help"],
    "call_center": ["ivr_entry", "agent_connected", "hold", "transfer"],
    "in_person": ["desk_visit", "id_verification", "document_dropoff", "lounge_checkin"],
}
EVENTS_FAIL = {
    "app": ["payment_error", "biometric_failure", "app_crash", "card_declined"],
    "web": ["login_failure", "form_error", "checkout_error", "session_timeout"],
    "call_center": ["call_dropped", "long_hold", "transfer_loop"],
    "in_person": ["document_rejected", "system_unavailable"],
}
EVENTS_RESOLVED = {
    "app": ["issue_resolved_in_app"], "web": ["self_service_complete"],
    "call_center": ["call_resolved"], "in_person": ["service_complete", "card_issued"],
}

STREAM_COLUMNS = [
    "event_id", "arrival_ts", "ts_ms", "channel", "event_type", "friction_score", "sentiment",
    "resolution_status", "observed_cust_id", "observed_email", "observed_phone", "observed_device_id",
    "observed_cookie_id", "observed_card_last4", "observed_name", "observed_ip",
]


# ── noise helpers ──────────────────────────────────────────────────────────────

def _typo(rng: random.Random, s: str) -> str:
    if len(s) < 4:
        return s + s[-1]
    i = rng.randrange(1, len(s) - 2)
    op = rng.random()
    if op < 0.35:
        return s[:i] + s[i + 1] + s[i] + s[i + 2:]      # swap
    if op < 0.65:
        return s[:i] + s[i + 1:]                         # drop
    if op < 0.85:
        return s[:i] + s[i] + s[i:]                      # double
    return s[:i] + rng.choice("aeiou") + s[i + 1:]       # substitute


def _email_typo(rng: random.Random, email: str) -> str:
    local, domain = email.split("@")
    if rng.random() < 0.3:
        domain = domain.replace("gmail", "gmial") if "gmail" in domain else domain + "m"
        return f"{local}@{domain}"
    return f"{_typo(rng, local)}@{domain}"


def _phone(rng: random.Random, prefix: str) -> str:
    if prefix == "+1":
        return f"+1 ({rng.randint(201, 989)}) {rng.randint(200, 999)}-{rng.randint(0, 9999):04d}"
    if prefix == "+91":
        return f"+91 {rng.randint(70000, 99999)} {rng.randint(0, 99999):05d}"
    return f"{prefix} {rng.randint(1000, 9999)} {rng.randint(1000, 9999)}"


def _hex(rng: random.Random, n: int = 10) -> str:
    return "%0*x" % (n, rng.getrandbits(4 * n))


def _sentiment(rng: random.Random, friction: float) -> str:
    r = rng.random()
    if friction < 0.3:
        return "satisfied" if r < 0.6 else "neutral"
    if friction < 0.6:
        return "neutral" if r < 0.55 else "confused"
    return "frustrated" if r < 0.7 else "angry"


# ── customers ─────────────────────────────────────────────────────────────────

def _make_customers(rng: random.Random, n: int) -> list[dict]:
    customers: list[dict] = []
    used_emails: set[str] = set()
    used_phones: set[str] = set()
    mobile_pool = [f"100.64.{rng.randint(0, 255)}.{rng.randint(1, 254)}" for _ in range(max(50, n // 40))]
    office_pool = [f"198.51.{rng.randint(0, 255)}.{rng.randint(1, 254)}" for _ in range(max(80, n // 10))]

    hh_idx = 0
    i = 0
    while i < n:
        size = 1 if rng.random() < 0.7 else rng.choice([2, 2, 3, 4])
        size = min(size, n - i)
        city, airport, prefix = rng.choice(CITIES)
        home_ip = f"73.{rng.randint(0, 255)}.{rng.randint(0, 255)}.{rng.randint(1, 254)}"
        shared_tablet = f"dev_{_hex(rng)}" if size > 1 and rng.random() < 0.35 else None
        last = rng.choice(LAST)
        for _ in range(size):
            first = rng.choice(FIRST)
            surname = last if size > 1 and rng.random() < 0.8 else rng.choice(LAST)
            name = f"{first} {surname}"
            f, l = first.lower().replace("-", ""), surname.lower().replace("'", "")
            pattern = rng.random()
            base = f"{f}.{l}" if pattern < 0.4 else f"{f[0]}.{l}" if pattern < 0.65 else f"{f}{l}"
            email = f"{base}@{rng.choice(DOMAINS)}"
            while email in used_emails:
                email = f"{base}{rng.randint(1, 999)}@{email.split('@')[1]}"
            used_emails.add(email)
            phone = _phone(rng, prefix)
            while phone in used_phones:
                phone = _phone(rng, prefix)
            used_phones.add(phone)

            tier = rng.choices(TIERS, TIER_WEIGHTS)[0]
            digital = rng.betavariate(2.2, 1.6)
            devices = [f"dev_{_hex(rng)}" for _ in range(1 + (rng.random() < 0.35) + (rng.random() < 0.1))]
            customers.append({
                "cust_id": f"CUST_{100001 + i:06d}",
                "name": name,
                "tier": tier,
                "email": email,
                "phone": phone,
                "work_phone": _phone(rng, prefix) if rng.random() < 0.3 else None,
                "card_last4": f"{rng.randint(0, 9999):04d}",
                "location": city,
                "airport": airport,
                "household_id": f"HH_{hh_idx:06d}",
                "home_ip": home_ip,
                "work_ip": rng.choice(office_pool) if rng.random() < 0.6 else None,
                "mobile_ips": rng.sample(mobile_pool, 3),
                "devices": devices,
                "shared_tablet": shared_tablet,
                "tenure_months": int(min(300, rng.expovariate(1 / 60)) + 1),
                "annual_spend_usd": round(TIER_SPEND[tier] * math.exp(rng.gauss(0, 0.5)), 2),
                "digital_affinity": round(digital, 4),
                "support_dependence": round(rng.betavariate(1.6, 2.4), 4),
                "patience": round(rng.betavariate(2, 2), 4),
                "travel_intensity": round(rng.betavariate(1.5, 3), 4),
            })
            customers[-1]["preferred_channel"] = (
                "app" if digital > 0.6 else "web" if digital > 0.4 else "call_center"
            )
            i += 1
        hh_idx += 1
    return customers


# ── journeys and events ───────────────────────────────────────────────────────

def _observe(rng: random.Random, c: dict, ch: str, state: dict, households: dict) -> dict:
    """Return the identifiers a given channel actually captures for this event."""
    o = {"observed_cust_id": None, "observed_email": None, "observed_phone": None,
         "observed_device_id": None, "observed_cookie_id": None, "observed_card_last4": None,
         "observed_name": None, "observed_ip": None}
    if ch == "app":
        use_tablet = c["shared_tablet"] and rng.random() < 0.25
        o["observed_device_id"] = c["shared_tablet"] if use_tablet else state["device"]
        if rng.random() < 0.85:
            o["observed_cust_id"] = c["cust_id"]
        if rng.random() < 0.25:
            o["observed_email"] = c["email"]
        o["observed_ip"] = c["home_ip"] if rng.random() < 0.45 else rng.choice(c["mobile_ips"])
    elif ch == "web":
        if state["cookie"] is None or rng.random() < 0.2:
            state["cookie"] = f"ck_{_hex(rng, 12)}"
        o["observed_cookie_id"] = state["cookie"]
        r = rng.random()
        o["observed_ip"] = c["home_ip"] if r < 0.55 or not c["work_ip"] else c["work_ip"] if r < 0.85 \
            else rng.choice(c["mobile_ips"])
        if rng.random() < 0.5:
            o["observed_cust_id"] = c["cust_id"]
        if rng.random() < 0.3:
            o["observed_email"] = _email_typo(rng, c["email"]) if rng.random() < 0.08 else c["email"]
    elif ch == "call_center":
        r = rng.random()
        if r < 0.75:
            o["observed_phone"] = c["phone"]
        elif r < 0.95 and c["work_phone"]:
            o["observed_phone"] = c["work_phone"]
        elif r < 0.95:
            o["observed_phone"] = c["phone"]
        if rng.random() < 0.9:
            o["observed_name"] = _typo(rng, c["name"]) if rng.random() < 0.1 else c["name"]
        if rng.random() < 0.7:
            o["observed_card_last4"] = c["card_last4"]
        if rng.random() < 0.6:
            o["observed_cust_id"] = c["cust_id"]
    else:  # in_person
        if rng.random() < 0.9:
            o["observed_card_last4"] = c["card_last4"]
        if rng.random() < 0.95 or not o["observed_card_last4"]:
            o["observed_name"] = _typo(rng, c["name"]) if rng.random() < 0.05 else c["name"]
        if rng.random() < 0.4:
            o["observed_cust_id"] = c["cust_id"]
        if rng.random() < 0.2:
            o["observed_phone"] = c["phone"]
    # agent keys in the wrong (household member's) account number now and then
    if o["observed_cust_id"] and rng.random() < 0.01:
        members = households[c["household_id"]]
        if len(members) > 1:
            o["observed_cust_id"] = rng.choice([m for m in members if m != c["cust_id"]])
    return o


IVR_PATH = {
    "routine_account_review": "general", "statement_question": "payments", "payment_declined": "card_services",
    "login_problem": "digital_support", "dispute_status": "fraud", "fraud_alert": "fraud",
    "card_replacement": "card_services", "travel_booking": "travel", "rewards_redemption": "rewards",
    "fee_reversal": "payments", "address_change": "general",
}


def _stable_choice(key: str, options: list[str]) -> str:
    """Same answer for the same key in every event, without consuming the random stream."""
    return options[zlib.crc32(key.encode()) % len(options)]


def _payload(rng: random.Random, ch: str, c: dict, issue: str, device: str) -> dict:
    if ch == "app":  # a device keeps its OS; the app version moves as the customer updates
        return {"os": _stable_choice(device, ["iOS 18.2", "iOS 17.6", "Android 15", "Android 14"]),
                "app_version": rng.choice(["8.2.0", "8.1.4", "8.0.9"])}
    if ch == "web":
        return {"browser": _stable_choice(c["cust_id"], ["Chrome", "Chrome", "Safari", "Edge", "Firefox"]),
                "page": f"/help/{issue.replace('_', '-')}"}
    if ch == "call_center":
        return {"ivr_path": IVR_PATH[issue]}
    return {"venue": rng.choice([f"{c['airport']} Airport Lounge", "Downtown Service Desk"])}


def _simulate(rng: random.Random, customers: list[dict]) -> tuple[list[tuple], list[dict]]:
    households: dict[str, list[str]] = {}
    for c in customers:
        households.setdefault(c["household_id"], []).append(c["cust_id"])

    events: list[tuple] = []
    journeys: list[dict] = []
    evt_n = 0
    jrn_n = 0
    start_horizon = HORIZON_END - HORIZON_DAYS * 86400

    for c in customers:
        n_journeys = max(1, int(np.random.default_rng(rng.getrandbits(32)).poisson(
            4.0 + 5.0 * c["support_dependence"] + 4.0 * c["digital_affinity"])))
        state = {"device": c["devices"][0], "cookie": None}
        starts = sorted(rng.uniform(start_horizon, HORIZON_END - 3600) for _ in range(n_journeys))
        for t0 in starts:
            # device rotation: a new phone partway through the horizon
            if len(c["devices"]) > 1 and t0 > start_horizon + 0.6 * HORIZON_DAYS * 86400:
                state["device"] = c["devices"][1]
            jrn_n += 1
            jid = f"JRN_{jrn_n:08d}"
            issue = rng.choices(ISSUE_NAMES, ISSUE_WEIGHTS)[0]
            difficulty = min(0.98, max(0.02, ISSUES[issue][0] + rng.gauss(0, 0.12)))
            amount_range = ISSUES[issue][2]
            amount = round(rng.uniform(*amount_range), 2) if amount_range else None
            r = rng.random()
            ch = ("app" if rng.random() < 0.6 else "web") if r < c["digital_affinity"] else \
                ("call_center" if rng.random() < 0.8 else "in_person")
            t = t0
            channels_used = [ch]
            frictions: list[float] = []
            status = "pending"
            escalated = False
            first_idx = len(events)
            breakpoint_id, breakpoint_f = None, -1.0
            for step in range(9):
                last_step = step == 8
                # customers rarely resolve on the very first touch: browsing, IVR menus, hold queues
                ramp = min(1.0, 0.3 + 0.25 * step)
                p_resolve = ramp * ((1 - difficulty) * 0.55 + RESOLVE_POWER[ch] * 0.35) - 0.03 * len(frictions)
                resolved = rng.random() < max(0.05, p_resolve)
                failed = not resolved and rng.random() < 0.35 + 0.5 * difficulty
                friction = difficulty * 0.55 + (1 - c["patience"]) * 0.12 + 0.05 * step + rng.gauss(0, 0.08)
                if failed:
                    friction += 0.2
                if resolved:
                    friction -= 0.15
                friction = round(min(1.0, max(0.0, friction)), 4)
                frictions.append(friction)
                if resolved:
                    etype = rng.choice(EVENTS_RESOLVED[ch])
                    rstat = "resolved"
                elif failed:
                    etype = rng.choice(EVENTS_FAIL[ch])
                    rstat = "failed"
                else:
                    etype = rng.choice(EVENTS_OK[ch])
                    rstat = "pending"
                evt_n += 1
                eid = f"evt_{evt_n:09d}"
                if friction > breakpoint_f:
                    breakpoint_id, breakpoint_f = eid, friction
                obs = _observe(rng, c, ch, state, households)
                duration = {"app": rng.randint(20, 400), "web": rng.randint(30, 900),
                            "call_center": rng.randint(120, 2400), "in_person": rng.randint(300, 1800)}[ch]
                agent = f"AGT_{rng.randint(1, 400):04d}" if ch == "call_center" else \
                    f"STAFF_{rng.randint(1, 150):03d}" if ch == "in_person" else None
                payload = _payload(rng, ch, c, issue, obs["observed_device_id"] or state["device"])
                location = {"app": "Mobile App", "web": "Web Portal", "call_center": "Contact Center",
                            "in_person": payload.get("venue")}[ch]
                # channels deliver at different latencies: the stream is out of order
                delay = {"app": rng.expovariate(1 / 3), "web": rng.expovariate(1 / 5),
                         "call_center": rng.uniform(30, 240), "in_person": rng.uniform(60, 280)}[ch]
                events.append((
                    eid, c["cust_id"], jid, step, round(t, 3), round(t + min(delay, 290), 3), ch, etype,
                    issue, friction, _sentiment(rng, friction), rstat,
                    amount if step == 0 or etype in ("payment_attempt", "payment_error") else None,
                    obs["observed_cust_id"], obs["observed_email"], obs["observed_phone"],
                    obs["observed_device_id"], obs["observed_cookie_id"], obs["observed_card_last4"],
                    obs["observed_name"], obs["observed_ip"], duration, agent, location, False,
                    json.dumps(payload),
                ))
                if resolved:
                    status = "resolved"
                    break
                abandon_p = 0.10 + 0.25 * (1 - c["patience"]) + (0.15 if failed else 0)
                if last_step or rng.random() < abandon_p:
                    status = "abandoned" if not failed else "failed"
                    break
                # escalate: switch channel, usually towards assisted channels
                if rng.random() < 0.55 + 0.3 * c["support_dependence"]:
                    options = [x for x in CHANNELS if x != ch]
                    weights = [{"app": 0.6 * c["digital_affinity"], "web": 0.5 * c["digital_affinity"],
                                "call_center": 1.0, "in_person": 0.25 + c["travel_intensity"] * 0.5}[x]
                               for x in options]
                    new_ch = rng.choices(options, weights)[0]
                    escalated = escalated or new_ch in ("call_center", "in_person")
                    ch = new_ch
                    channels_used.append(ch)
                gap = rng.random()
                t += rng.expovariate(1 / 360) + 30 if gap < 0.78 else \
                    rng.uniform(1800, 6 * 3600) if gap < 0.95 else rng.uniform(86400, 3 * 86400)

            # mark the journey's highest-friction event as its breakpoint
            for k in range(len(events) - 1, first_idx - 1, -1):
                if events[k][0] == breakpoint_id:
                    events[k] = events[k][:24] + (True,) + events[k][25:]
                    break
            switches = sum(1 for a, b in zip(channels_used, channels_used[1:]) if a != b)
            journeys.append({
                "journey_id": jid, "cust_id": c["cust_id"], "issue_type": issue, "tier": c["tier"],
                "start_ts": t0, "end_ts": t, "event_count": len(frictions),
                "channel_count": len(set(channels_used)), "channel_switches": switches,
                "max_friction": max(frictions), "mean_friction": round(sum(frictions) / len(frictions), 4),
                "terminal_status": status, "resolved": status == "resolved", "escalated": escalated,
                "breakpoint_event_id": breakpoint_id, "transaction_amount_usd": amount,
                "difficulty": round(difficulty, 4),
            })
    return events, journeys


def _churn_labels(rng: random.Random, customers: list[dict], journeys: pd.DataFrame) -> None:
    """Latent churn model: friction, unresolved issues, escalations, patience, tenure, tier."""
    recent_cut = HORIZON_END - 45 * 86400
    j = journeys.copy()
    j["recent"] = j["start_ts"] >= recent_cut
    j["unresolved"] = ~j["resolved"]
    g = j.groupby("cust_id")
    top_friction = (j.sort_values("max_friction", ascending=False)
                    .groupby("cust_id").head(3).groupby("cust_id")["max_friction"].mean())
    unresolved_recent = j[j["recent"]].groupby("cust_id")["unresolved"].sum()
    escalated_recent = j[j["recent"]].groupby("cust_id")["escalated"].sum()
    switches = g["channel_switches"].sum()
    tier_rank = {t: i for i, t in enumerate(TIERS)}

    logits = []
    for c in customers:
        cid = c["cust_id"]
        z = (2.6 * top_friction.get(cid, 0.0)
             + 0.55 * unresolved_recent.get(cid, 0)
             + 0.30 * escalated_recent.get(cid, 0)
             + 0.06 * switches.get(cid, 0)
             + 1.1 * (1 - c["patience"])
             - 0.006 * c["tenure_months"]
             - 0.30 * tier_rank[c["tier"]]
             + rng.gauss(0, 0.7))
        logits.append(z)
    logits = np.array(logits)
    # pick the intercept that gives a ~14% base churn rate
    lo, hi = -15.0, 5.0
    for _ in range(50):
        mid = (lo + hi) / 2
        rate = (1 / (1 + np.exp(-(logits + mid)))).mean()
        lo, hi = (mid, hi) if rate < 0.14 else (lo, mid)
    probs = 1 / (1 + np.exp(-(logits + lo)))
    for c, p in zip(customers, probs):
        c["churn_probability_true"] = round(float(p), 4)
        c["churned_30d"] = bool(rng.random() < p)


EVENT_COLUMNS = [
    "event_id", "true_cust_id", "true_journey_id", "journey_step", "ts", "arrival_ts", "channel",
    "event_type", "issue_type", "friction_score", "sentiment", "resolution_status", "amount_usd",
    "observed_cust_id", "observed_email", "observed_phone", "observed_device_id", "observed_cookie_id",
    "observed_card_last4", "observed_name", "observed_ip", "duration_sec", "agent_id", "location",
    "is_breakpoint", "payload_json",
]


def generate(n_customers: int, seed: int = 2026, out_dir=None) -> dict:
    out_dir = out_dir or config.DATA_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    t_start = time.time()

    customers = _make_customers(rng, n_customers)
    events, journeys = _simulate(rng, customers)
    jdf = pd.DataFrame(journeys)
    _churn_labels(rng, customers, jdf)

    edf = pd.DataFrame(events, columns=EVENT_COLUMNS)
    edf["ts_iso"] = pd.to_datetime(edf["ts"], unit="s", utc=True).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    cdf = pd.DataFrame(customers)
    cdf["mobile_ips"] = cdf["mobile_ips"].apply(json.dumps)
    cdf["devices"] = cdf["devices"].apply(json.dumps)

    cdf.to_parquet(out_dir / "customers.parquet", index=False)
    edf.to_parquet(out_dir / "events.parquet", index=False)
    jdf.to_parquet(out_dir / "journeys.parquet", index=False)

    # The stream the Flink job consumes: ordered by arrival, not event time.
    stream = edf.sort_values("arrival_ts")
    stream = stream.assign(ts_ms=(stream["ts"] * 1000).round().astype("int64"))
    stream[STREAM_COLUMNS].to_csv(out_dir / "event_stream.csv", index=False, header=False)

    out_of_order = int((stream["ts"].diff() < 0).sum())
    meta = {
        "seed": seed,
        "customers": len(cdf),
        "households": int(cdf["household_id"].nunique()),
        "events": len(edf),
        "journeys": len(jdf),
        "events_arriving_out_of_order": out_of_order,
        "churn_rate_30d": round(float(cdf["churned_30d"].mean()), 4),
        "channel_mix": edf["channel"].value_counts(normalize=True).round(4).to_dict(),
        "anonymous_event_share": round(float(edf["observed_cust_id"].isna().mean()), 4),
        "journey_resolution_rate": round(float(jdf["resolved"].mean()), 4),
        "generation_seconds": round(time.time() - t_start, 1),
    }
    (out_dir / "dataset_metadata.json").write_text(json.dumps(meta, indent=2))
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scale", choices=list(config.SCALES), default="small")
    ap.add_argument("--customers", type=int, default=None)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    config.ensure_dirs()
    meta = generate(args.customers or config.SCALES[args.scale], seed=args.seed)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
