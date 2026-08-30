"""
Generates a SYNTHETIC Karnataka crime dataset for demo/prototype purposes only.
No real KSP data is used anywhere. All names are fictional placeholders.

Unlike a purely uniform-random generator, this version bakes in DELIBERATE
trends (rising / falling / seasonal / recent-spike) per district+crime-type,
so both the rule-based hotspot warnings AND the trained ML model in
train_risk_model.ipynb have genuine, learnable temporal signal - a uniformly
random dataset would (correctly) be unpredictable, which defeats the purpose
of a predictive-analytics demo.

Run: python3 generate_data.py  -> writes ksp_crime_data.csv in this folder.
"""
import csv
import math
import random
from datetime import date

import numpy as np

random.seed(42)
np.random.seed(42)

DISTRICTS = {
    "Bengaluru Urban": (12.9716, 77.5946),
    "Mysuru": (12.2958, 76.6394),
    "Dakshina Kannada": (12.8703, 74.8806),
    "Belagavi": (15.8497, 74.4977),
    "Kalaburagi": (17.3297, 76.8343),
    "Hubballi-Dharwad": (15.3647, 75.1240),
    "Ballari": (15.1394, 76.9214),
    "Tumakuru": (13.3379, 77.1173),
    "Shivamogga": (13.9299, 75.5681),
    "Davangere": (14.4644, 75.9932),
}

CRIME_TYPES = {
    "Theft": ["379"],
    "Chain Snatching": ["379", "356"],
    "Burglary": ["457", "380"],
    "Assault": ["323", "324"],
    "Cybercrime / Online Fraud": ["66D IT Act", "420"],
    "Chit Fund Fraud": ["420", "406"],
    "Kidnapping": ["363"],
    "Narcotics": ["NDPS Act 20"],
    "Robbery": ["392"],
    "Domestic Violence": ["498A"],
    "Extortion": ["384"],
    "Vehicle Theft": ["379"],
}

STATUS = ["Under Investigation", "Chargesheeted", "Convicted", "Acquitted", "Closed - Untraced"]
STATUS_WEIGHTS = [0.35, 0.30, 0.15, 0.10, 0.10]

FIRST_NAMES = ["Ravi", "Suresh", "Manjunath", "Prakash", "Ganesh", "Naveen", "Arun", "Vinod",
               "Kiran", "Santosh", "Mahesh", "Raju", "Shivu", "Anand", "Vijay", "Chandan",
               "Lakshmi", "Sunita", "Geeta", "Kavya", "Pooja", "Anitha"]
LAST_NAMES = ["Kumar", "Gowda", "Naik", "Reddy", "Shetty", "Rao", "Patil", "Hegde", "Nair", "Iyer"]
AREA_TYPES = ["Urban", "Rural"]
GENDERS = ["M", "F"]

# Separate name pool for victims (distinct from the accused pool, so
# "Ravi Kumar the accused" and "Ravi Kumar the victim" are never confusable
# in the UI) - lets us build genuine accused<->victim links for the network
# graph, one of the explicitly-named gaps in the Challenge 1 spec ("links
# between accused, victims, locations...").
VICTIM_FIRST_NAMES = ["Deepak", "Ramesh", "Meena", "Shweta", "Manoj", "Kavitha", "Ashok", "Rekha",
                       "Girish", "Nisha", "Basavaraj", "Jyothi", "Harish", "Prema", "Ravindra", "Uma"]
VICTIM_LAST_NAMES = ["Bhat", "Kulkarni", "Desai", "Pai", "Achar", "Rathod", "Poojary", "Salian", "Shenoy", "Bhandary"]


def rand_victim_name():
    return f"{random.choice(VICTIM_FIRST_NAMES)} {random.choice(VICTIM_LAST_NAMES)}"


# Crime types where the SAME victim being targeted repeatedly is realistic
# (extortion of a shopkeeper, chit-fund fraud running for months, repeated
# domestic violence, an elderly person scammed more than once) - other
# crime types (one-off theft, chain snatching) get a fresh victim each time.
REPEAT_VICTIM_CRIME_TYPES = {"Extortion", "Chit Fund Fraud", "Cybercrime / Online Fraud", "Domestic Violence"}
repeat_victims = [{"id": f"RV{i+1:02d}", "name": rand_victim_name()} for i in range(40)]
_oneoff_victim_counter = [0]


def next_oneoff_victim():
    """Every one-off victim gets a globally unique ID paired with a
    (possibly repeated, purely cosmetic) display name. Earlier versions of
    this generator used victim_name alone as the identity key, drawn from
    only 160 possible name combinations across ~5000 rows - that guarantees
    heavy name collisions, which would silently masquerade as "repeat
    victimization" in any downstream analysis (verified: 100% of names in
    that scheme appeared 2+ times, spanning nearly all crime types - clearly
    coincidence, not a real repeat-victim pattern). A dedicated counter-based
    ID removes that ambiguity entirely."""
    _oneoff_victim_counter[0] += 1
    return {"id": f"V{_oneoff_victim_counter[0]:05d}", "name": rand_victim_name()}

# ---------------------------------------------------------------------------
# Timeline: 26 months, June 2024 -> July 2026
# ---------------------------------------------------------------------------
MONTHS = []
y, m = 2024, 6
for _ in range(26):
    MONTHS.append((y, m))
    m += 1
    if m > 12:
        m = 1
        y += 1
N_MONTHS = len(MONTHS)

# ---------------------------------------------------------------------------
# Deliberate narrative trends - this is what the ML model + hotspot rules
# should "discover". Any (district, crime_type) pair not listed here is
# "stable" (flat baseline + mild noise).
# ---------------------------------------------------------------------------
TRENDS = {
    ("Bengaluru Urban", "Cybercrime / Online Fraud"): "rising",
    ("Bengaluru Urban", "Vehicle Theft"): "rising",
    ("Kalaburagi", "Narcotics"): "spike_recent",
    ("Kalaburagi", "Robbery"): "spike_recent",
    ("Mysuru", "Chain Snatching"): "seasonal",
    ("Mysuru", "Theft"): "seasonal",
    ("Ballari", "Vehicle Theft"): "rising",
    ("Ballari", "Assault"): "falling",
    ("Shivamogga", "Domestic Violence"): "falling",
    ("Hubballi-Dharwad", "Chit Fund Fraud"): "spike_recent",
    ("Hubballi-Dharwad", "Cybercrime / Online Fraud"): "rising",
    ("Davangere", "Burglary"): "seasonal",
    ("Belagavi", "Theft"): "rising",
    ("Tumakuru", "Extortion"): "spike_recent",
    ("Dakshina Kannada", "Cybercrime / Online Fraud"): "rising",
}
TREND_RATE_BOOST = 2.4  # trending series get a higher base rate so Poisson noise doesn't drown the signal

BASE_RATE = {  # avg crimes/month for an average crime type in this district (population proxy)
    "Bengaluru Urban": 3.2, "Mysuru": 1.8, "Dakshina Kannada": 1.6, "Belagavi": 1.7,
    "Kalaburagi": 1.4, "Hubballi-Dharwad": 1.6, "Ballari": 1.3, "Tumakuru": 1.2,
    "Shivamogga": 1.1, "Davangere": 1.2,
}
CRIME_WEIGHT = {  # relative frequency of each crime type
    "Theft": 1.4, "Chain Snatching": 0.8, "Burglary": 1.0, "Assault": 1.1,
    "Cybercrime / Online Fraud": 0.7, "Chit Fund Fraud": 0.4, "Kidnapping": 0.2,
    "Narcotics": 0.5, "Robbery": 0.6, "Domestic Violence": 0.9, "Extortion": 0.3,
    "Vehicle Theft": 0.9,
}


def trend_multiplier(trend, month_idx, calendar_month):
    """month_idx: 0..N_MONTHS-1 (position in the timeline). calendar_month: 1-12."""
    if trend == "rising":
        return 1.0 + 2.2 * (month_idx / (N_MONTHS - 1))
    if trend == "falling":
        return 1.4 - 1.0 * (month_idx / (N_MONTHS - 1))
    if trend == "seasonal":
        # peaks around Oct/Nov (festival season), trough in Apr/May
        return 1.0 + 0.9 * math.sin(2 * math.pi * (calendar_month - 7) / 12)
    if trend == "spike_recent":
        return 1.0 if month_idx < N_MONTHS - 4 else 1.0 + 2.3 * ((month_idx - (N_MONTHS - 4)) / 3)
    return 1.0 + random.uniform(-0.2, 0.2)  # stable + mild noise


def rand_name():
    return f"{random.choice(FIRST_NAMES)} {random.choice(LAST_NAMES)}"


def rand_day_in_month(y, m):
    day = random.randint(1, 27)
    return date(y, m, day)


# Build ~3-4 "gangs"/co-offending groups PER DISTRICT (a gang can commit
# multiple crime types within its own district - realistic for organized
# crime - but is NOT reused across unrelated districts, which the
# original single global gang pool allowed and which produced obviously
# fake-looking "gangs active in all 10 districts" alerts downstream).
gangs_by_district = {
    district: [[rand_name() for _ in range(random.randint(2, 5))] for _ in range(random.randint(3, 4))]
    for district in DISTRICTS
}

rows = []
fir_counter = 1000
for district in DISTRICTS:
    lat0, lon0 = DISTRICTS[district]
    for crime_type, sections in CRIME_TYPES.items():
        trend = TRENDS.get((district, crime_type), "stable")
        base_lambda = BASE_RATE[district] * CRIME_WEIGHT[crime_type]
        if trend != "stable":
            base_lambda *= TREND_RATE_BOOST
        for month_idx, (y, m) in enumerate(MONTHS):
            mult = trend_multiplier(trend, month_idx, m)
            lam = max(0.05, base_lambda * mult)
            count = int(np.random.poisson(lam))
            for _ in range(count):
                d = rand_day_in_month(y, m)
                status = random.choices(STATUS, weights=STATUS_WEIGHTS)[0]
                use_gang = random.random() < 0.45
                if use_gang:
                    district_gangs = gangs_by_district[district]
                    gang_idx = random.randrange(len(district_gangs))
                    gang = district_gangs[gang_idx]
                    group_id = f"G-{district[:3].upper()}-{gang_idx+1:02d}"
                    accused = random.choice(gang)
                else:
                    group_id = ""
                    accused = rand_name()
                fir_counter += 1
                if crime_type in REPEAT_VICTIM_CRIME_TYPES and random.random() < 0.4:
                    victim = random.choice(repeat_victims)
                else:
                    victim = next_oneoff_victim()
                rows.append({
                    "fir_no": f"KSP/{district[:3].upper()}/{d.year}/{fir_counter}",
                    "date": d.isoformat(),
                    "district": district,
                    "police_station": f"{district} Town PS {random.randint(1,6)}",
                    "crime_type": crime_type,
                    "ipc_sections": "|".join(sections),
                    "status": status,
                    "accused_name": accused,
                    "co_accused_group": group_id,
                    "accused_age": random.randint(18, 55),
                    "accused_gender": random.choice(GENDERS),
                    "victim_id": victim["id"],
                    "victim_name": victim["name"],
                    "victim_age_group": random.choice(["<18", "18-30", "31-45", "46-60", "60+"]),
                    "victim_gender": random.choice(GENDERS),
                    "area_type": random.choice(AREA_TYPES),
                    "latitude": round(lat0 + random.uniform(-0.15, 0.15), 4),
                    "longitude": round(lon0 + random.uniform(-0.15, 0.15), 4),
                })

rows.sort(key=lambda r: r["date"])

with open("ksp_crime_data.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

print(f"Wrote {len(rows)} synthetic records to ksp_crime_data.csv")
