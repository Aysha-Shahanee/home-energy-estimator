"""Citizen-friendly RECON-SL monthly energy estimator.

Run from the same folder containing outputs/recon_no_history_optimization/:
    python -m streamlit run streamlit_home_energy_brand.py

Uses a locally trained and trusted Script-19 CatBoost regressor; no retraining.
Average daily hours per appliance are converted to summed weekly appliance-hours in memory.
"""
from __future__ import annotations

import hashlib
import html
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parent
MODEL_DIR = BASE / "outputs" / "recon_no_history_optimization"
MODEL_FILE = MODEL_DIR / "selected_no_history_catboost.joblib"
SCHEMA_FILE = MODEL_DIR / "inference_schema.json"
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]

# Exact trained column names are deliberately kept here, but never shown to citizens.
APPLIANCES = [
    ("count_refrigerator", "Refrigerator", "weekly_hours_refrigerator", "24/7 refrigeration", 1),
    ("count_tv", "Television", "weekly_hours_tv", "TV viewing", 1),
    ("count_washing_machine", "Washing machine", "weekly_hours_washing_machine", "Laundry", 1),
    ("count_rice_cooker", "Rice cooker", "weekly_hours_rice_cooker", "Cooking", 1),
    ("count_electric_kettle", "Electric kettle", "weekly_hours_electric_kettle", "Boiling water", 1),
    ("count_electric_oven", "Electric oven", "weekly_hours_electric_oven", "Oven use", 1),
    ("count_microwave", "Microwave", "weekly_hours_microwave", "Microwave use", 1),
    ("count_electric_water_pump", "Water pump", "weekly_hours_electric_water_pump", "Pumping water", 1),
    ("count_laptops", "Laptop", "weekly_hours_laptops", "Charging time", 1),
    ("count_air_conditioner", "Air conditioner", "weekly_hours_air_conditioner", "Cooling", 1),
    ("count_fans", "Fan", "weekly_item_hours_fans", "Fan use", 1),
    ("count_lights", "Light", "weekly_item_hours_lights", "Lighting", 1),
]

FRIENDLY = {
    "no_of_household_members": "People in your home", "floor_area": "Home size",
    "no_of_electricity_meters": "Electricity meters", "month_of_year": "Time of year",
    "type_of_house": "Type of home", "electricity_provider_csc_area": "Electricity service area",
    "is_there_business_carried_out_in_the_household": "Business operated at home",
    "type_of_electricity_meter": "Type of electricity meter",
    "count_refrigerator": "Refrigerators", "count_tv": "Televisions", "count_washing_machine": "Washing machines",
    "count_rice_cooker": "Rice cookers", "count_electric_kettle": "Electric kettles",
    "count_electric_oven": "Electric ovens", "count_microwave": "Microwaves",
    "count_electric_water_pump": "Water pumps", "count_laptops": "Laptops",
    "count_air_conditioner": "Air conditioners", "count_fans": "Fans", "count_lights": "Lights",
    "weekly_hours_refrigerator": "Refrigerator use", "weekly_hours_tv": "Television use",
    "weekly_hours_washing_machine": "Washing machine use", "weekly_hours_rice_cooker": "Rice cooker use",
    "weekly_hours_electric_kettle": "Electric kettle use", "weekly_hours_electric_oven": "Electric oven use",
    "weekly_hours_microwave": "Microwave use", "weekly_hours_electric_water_pump": "Water pump use",
    "weekly_hours_laptops": "Laptop charging", "weekly_hours_air_conditioner": "Air-conditioner use",
    "weekly_item_hours_fans": "Fan use", "weekly_item_hours_lights": "Lighting use",
}

st.set_page_config(page_title="Home Electricity Estimate", page_icon="⚡", layout="wide", initial_sidebar_state="collapsed")

# Forced light appearance with high-contrast text in both light and dark browser settings.
st.markdown("""
<style>
:root { color-scheme:light!important; --ink:#163448; --muted:#516879; --accent:#087e78; --border:#d9e6e9; }
html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"],
[data-testid="stMainBlockContainer"] { background:#f5f8f9!important; color:#163448!important; color-scheme:light!important; }
[data-testid="stHeader"] {background:#f5f8f9!important;}
[data-testid="stMain"] .block-container { max-width:1100px; padding-top:1.45rem; padding-bottom:3rem; }
[data-testid="stMain"] h1,[data-testid="stMain"] h2,[data-testid="stMain"] h3 { color:#163448!important; }
[data-testid="stMain"] p,[data-testid="stMain"] label,[data-testid="stMain"] small { color:#304c60!important; }
[data-testid="stMain"] [data-testid="stCaptionContainer"] p { color:#566c7c!important; }
.stApp a {color:#087e78!important;}
.hero { background:#ffffff; border:1px solid #dce8e9; border-radius:20px; padding:30px 34px; margin-bottom:18px; box-shadow:0 10px 34px rgba(26,62,76,.04); }
.brand { font-size:.82rem; letter-spacing:.12em; text-transform:uppercase; color:#087e78; font-weight:800; }
.hero h1 { color:#163448!important; font-size:clamp(1.85rem,3.5vw,2.8rem); letter-spacing:-.035em; margin:9px 0 12px; line-height:1.13; }
.hero p { color:#486175!important; font-size:1.025rem; margin:0; line-height:1.65; max-width:730px; }
.pillrow { margin-top:20px; display:flex; gap:9px; flex-wrap:wrap; }
.pill { background:#eaf5f3; border:1px solid #d1e9e4; color:#155b58; padding:7px 12px; font-size:.83rem; font-weight:650; border-radius:100px; }
.intro { background:#e9f5f3; border:1px solid #cde6e1; border-radius:12px; padding:14px 18px; color:#244e53; line-height:1.6; margin-bottom:21px; }
.step { display:flex; align-items:center; gap:11px; color:#163448; font-size:1.22rem; font-weight:800; margin:28px 0 8px; letter-spacing:-.012em; }
.step span { display:inline-flex;width:32px;height:32px;border-radius:10px;align-items:center;justify-content:center;background:#dcf1ec;color:#075f58;font-size:.91rem; }
/* Native widgets and cards */
[data-testid="stVerticalBlockBorderWrapper"] { border:1px solid #dbe7e8!important; border-radius:14px!important; background:#fff!important; box-shadow:0 3px 14px rgba(27,60,76,.025); }
[data-testid="stVerticalBlockBorderWrapper"] > div { background:#fff!important; }
[data-testid="stMain"] label p {font-weight:650!important;color:#244558!important;}
[data-baseweb="input"], [data-baseweb="input"]>div,[data-baseweb="select"]>div,
[data-testid="stNumberInput"] input,[data-testid="stTextInput"] input,
[data-testid="stSelectbox"] div[data-baseweb="select"]>div {background:#fff!important;color:#173a4f!important;border-color:#b9cdd3!important;border-radius:9px!important;}
[data-baseweb="input"] input {background:#fff!important;color:#173a4f!important;-webkit-text-fill-color:#173a4f!important;}
[data-baseweb="select"] span, [data-baseweb="select"] input, [data-baseweb="select"] div {color:#173a4f!important;}
[data-baseweb="select"] svg {fill:#234a5a!important;}
[data-testid="stNumberInput"] button {background:#edf5f5!important;color:#24495c!important;border-color:#d1e1e2!important;}
[data-testid="stNumberInput"] button svg {fill:#24495c!important;}
[data-testid="stButton"] button[kind="primary"], [data-testid="stFormSubmitButton"] button {background:#087d78!important;border:1px solid #087d78!important;border-radius:11px!important; min-height:3.45rem!important;box-shadow:0 6px 14px rgba(8,125,120,.13)!important;}
[data-testid="stButton"] button[kind="primary"] *, [data-testid="stFormSubmitButton"] button * {color:#ffffff!important;-webkit-text-fill-color:#ffffff!important;font-weight:800!important;font-size:1.03rem!important;}
[data-testid="stButton"] button[kind="primary"]:hover {background:#066b67!important;border-color:#066b67!important;}
/* Crucial fix: expander heading used to inherit dark navy text on charcoal background. */
[data-testid="stExpander"] {background:#ffffff!important;border:1px solid #d6e5e7!important;border-radius:13px!important;overflow:hidden;}
[data-testid="stExpander"] details {background:#ffffff!important;}
[data-testid="stExpander"] summary, [data-testid="stExpander"] [data-testid="stExpanderToggleIcon"] {background:#eff6f5!important;color:#153b4c!important;}
[data-testid="stExpander"] summary *, [data-testid="stExpander"] summary p, [data-testid="stExpander"] summary span,
[data-testid="stExpander"] summary svg {color:#153b4c!important;fill:#153b4c!important;-webkit-text-fill-color:#153b4c!important;font-weight:750!important;}
[data-testid="stExpander"] summary:hover {background:#e3f1ee!important;}
[data-testid="stAlert"] { border-radius:12px!important; background:#eef6f8!important; }
[data-testid="stAlert"] *, [data-testid="stAlert"] p {color:#23495e!important;}
.result {border:1px solid #b0ded6;background:linear-gradient(115deg,#e6f5f1,#f5fcf9);border-radius:19px;padding:26px 30px;margin:18px 0 16px;}
.result .lbl {color:#235f60;font-size:.84rem;letter-spacing:.06em;font-weight:850;text-transform:uppercase;}
.result .num {color:#075f61;font-size:clamp(2.5rem,5vw,3.9rem);font-weight:850;line-height:1.25;letter-spacing:-.045em;margin:8px 0;}
.result .hint {color:#3c6067;font-size:.93rem;line-height:1.65;}
.explainer {padding:5px 2px 8px;}
.explainer h3 {font-size:1.13rem!important;margin-bottom:8px;}
.explainer p {line-height:1.6;}
.influence { display:flex;gap:15px;align-items:center;padding:16px 17px;border:1px solid #dce7e9;background:white;border-radius:13px;margin:10px 0; }
.influence-icon {width:45px;height:45px;min-width:45px;border-radius:12px;background:#edf5f4;display:flex;align-items:center;justify-content:center;font-size:1.3rem;}
.influence-main {flex:1;min-width:0;}
.influence-title {font-weight:800;font-size:1.01rem;color:#193e51;}
.influence-sub {color:#586f7d;font-size:.87rem;margin-top:3px;line-height:1.4;}
.direction {border-radius:100px; padding:7px 11px;font-size:.80rem;font-weight:800;white-space:nowrap;}
.direction.up {background:#e4f3ee;color:#136a57;}
.direction.down {background:#edf1f8;color:#3a5d84;}
.direction.neutral {background:#f2f4f5;color:#57656e;}
.mini-note {border-left:3px solid #a9d3ca;background:#f0f7f5;color:#345568;padding:12px 15px;border-radius:0 8px 8px 0;font-size:.89rem;line-height:1.65;margin-top:16px;}
.site-footer {color:#526b7a;font-size:.88rem;line-height:1.7;margin-top:20px;padding:20px 0;border-top:1px solid #dce6e9;}
.site-footer strong {color:#193e51;}
@media(max-width:680px) {.hero{padding:23px 21px;}.result{padding:20px;}.influence{align-items:flex-start;gap:11px;flex-wrap:wrap}.direction{margin-left:56px}.step{font-size:1.11rem}}

/* Brand palette taken from the approved navy-to-teal hero: #123E54 -> #0A696D. */
:root { --brand-navy:#123E54; --brand-teal:#0A696D; --brand-mid:#0B5767; }
.hero {
    background:linear-gradient(105deg,#123E54 0%,#10516A 47%,#0A696D 100%)!important;
    border:1px solid rgba(10,105,109,.28)!important;
    box-shadow:0 12px 30px rgba(18,62,84,.12)!important;
}
/* Specific selectors are intentional: generic Streamlit text rules must not wash out hero text. */
[data-testid="stMain"] .hero .brand { color:#BDEFEA!important; }
[data-testid="stMain"] .hero h1 { color:#FFFFFF!important;-webkit-text-fill-color:#FFFFFF!important; }
[data-testid="stMain"] .hero p { color:#F2FAFC!important;-webkit-text-fill-color:#F2FAFC!important; }
[data-testid="stMain"] .hero .pill {
    background:rgba(255,255,255,.13)!important;
    border:1px solid rgba(255,255,255,.28)!important;
    color:#FFFFFF!important;
}
/* Keep all supporting accents inside the same navy-to-teal family. */
.stApp a {color:#0A696D!important;}
[data-testid="stMain"] .brand {color:#0A696D;}
[data-testid="stButton"] button[kind="primary"], [data-testid="stFormSubmitButton"] button {
    background:#0A696D!important;border-color:#0A696D!important;
}
[data-testid="stButton"] button[kind="primary"]:hover,
[data-testid="stFormSubmitButton"] button:hover {
    background:#123E54!important;border-color:#123E54!important;
}
[data-testid="stExpander"] summary {background:#EAF4F4!important;}
[data-testid="stExpander"] summary:hover {background:#DCECEC!important;}
.result { background:linear-gradient(120deg,#E8F5F3,#F4FAFA)!important;border-color:#B5D9D5!important; }
.result .num,.result .lbl {color:#0A696D!important;}
.direction.up {background:#DCF0EB!important;color:#0A696D!important;}
.direction.down {background:#E8F0F3!important;color:#123E54!important;}
.direction.neutral {background:#EEF3F4!important;color:#45616E!important;}
.influence-icon {background:#E8F3F3!important;}
.mini-note {border-left-color:#0A696D!important;background:#EDF6F5!important;}


/* Make each native form control match the approved navy/teal palette. */
[data-testid="stMain"] [data-baseweb="select"] > div,
[data-testid="stMain"] [data-baseweb="select"] > div:first-child,
[data-testid="stMain"] [data-baseweb="input"],
[data-testid="stMain"] [data-baseweb="input"] > div,
[data-testid="stMain"] [data-testid="stNumberInput"] > div,
[data-testid="stMain"] input,
[data-testid="stMain"] input[type="number"] {
  background:#F7FBFB!important;
  color:#123E54!important;
  -webkit-text-fill-color:#123E54!important;
  border-color:#BED5D6!important;
  box-shadow:none!important;
}
[data-testid="stMain"] [data-baseweb="select"] *,
[data-testid="stMain"] [data-baseweb="select"] span,
[data-testid="stMain"] [data-testid="stNumberInput"] input {color:#123E54!important;-webkit-text-fill-color:#123E54!important;}
[data-testid="stMain"] input:focus,
[data-testid="stMain"] [data-baseweb="select"]:focus-within > div {
  border-color:#0A696D!important; box-shadow:0 0 0 2px rgba(10,105,109,.12)!important;
}
/* Dropdown popovers render outside the page column. */
[data-baseweb="popover"], [data-baseweb="popover"] *,
[data-baseweb="menu"], [role="listbox"], [role="option"] {
  background-color:#FFFFFF!important;
  color:#123E54!important;
  -webkit-text-fill-color:#123E54!important;
}
[role="option"]:hover, [role="option"][aria-selected="true"] {
  background-color:#E8F5F3!important;color:#123E54!important;
}
[data-testid="stMain"] [data-testid="stNumberInput"] button {
  background:#E8F3F3!important;color:#123E54!important;border-color:#BED5D6!important;
}
[data-testid="stMain"] [data-testid="stNumberInput"] button:hover {background:#D7EBE9!important;}
[data-testid="stMain"] [data-testid="stNumberInput"] button svg {fill:#123E54!important;}
/* Light household review table - no dark dataframe canvas. */
.review-table {width:100%;border-collapse:separate;border-spacing:0;border:1px solid #CDE0E2;
  border-radius:12px;overflow:hidden;background:#FFFFFF;margin:10px 0 14px;font-size:.93rem;}
.review-table th {background:#E5F2F1;color:#123E54!important;padding:12px 15px;text-align:left;font-weight:800;}
.review-table td {background:#FFFFFF;color:#183E52!important;padding:11px 15px;border-top:1px solid #E0ECEC;}
.review-table tbody tr:nth-child(even) td {background:#F6FAFA!important;}
.review-table th:nth-child(2),.review-table th:nth-child(3),
.review-table td:nth-child(2),.review-table td:nth-child(3) {text-align:right;}
/* Explanations use narrative, not status tags. */
.influence {align-items:flex-start!important;}
.influence-main {padding-top:3px;}
.influence-sub {font-size:.94rem!important;color:#355668!important;line-height:1.55!important;margin-top:6px!important;}
.influence-title {color:#123E54!important;}
@media(max-width:640px){.review-table th,.review-table td{padding:9px 7px;font-size:.82rem;}}


/* ============================================
   HOME ENERGY — INPUT CONTROL REFINEMENT
   Navy and teal color palette
   ============================================ */

/* 1. Input borders */
[data-testid="stMain"] [data-testid="stSelectbox"] [data-baseweb="select"] > div,
[data-testid="stMain"] [data-testid="stNumberInput"] [data-baseweb="input"],
[data-testid="stMain"] [data-testid="stNumberInput"] [data-baseweb="input"] > div {
    border-color: #7AA9AF !important;
}

/* Streamlit renders the selectbox arrow as a native button beside the input. */
[data-testid="stSelectbox"] div:has(> button[aria-label="Open"]) {
    background: #F7FBFB !important;
    border-color: #9BC3C3 !important;
    border-radius: 9px !important;
    overflow: hidden;
}

[data-testid="stSelectbox"] div:has(> button[aria-label="Open"]):focus-within {
    border-color: #0A696D !important;
    box-shadow: 0 0 0 2px rgba(10,105,109,.12) !important;
}

[data-testid="stSelectbox"] button[aria-label="Open"] {
    flex: 0 0 3.375rem;
    align-self: stretch;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    padding: 0 !important;
    border: 0 !important;
    border-radius: 0 !important;
    background: #0A696D !important;
    color: #FFFFFF !important;
}

[data-testid="stSelectbox"] button[aria-label="Open"]:hover:not(:disabled):not([data-disabled]) {
    background: #10516A !important;
}

[data-testid="stSelectbox"] button[aria-label="Open"] svg {
    color: #FFFFFF !important;
    fill: currentColor !important;
}

/* 6. Number input buttons — preserve original +/- symbols */
[data-testid="stMain"] [data-testid="stNumberInput"] button {
    background: #DCEFED !important;
    border-color: #9BC3C3 !important;
}

/* 7. Number input hover */
[data-testid="stMain"] [data-testid="stNumberInput"] button:hover {
    background: #C8E4E1 !important;
}

</style>
""", unsafe_allow_html=True)

@st.cache_resource(show_spinner=False)
def get_assets():
    if not MODEL_FILE.exists() or not SCHEMA_FILE.exists():
        raise FileNotFoundError("Saved estimator files were not found. Keep this app beside the outputs folder.")
    saved = joblib.load(MODEL_FILE)  # Trusted artifact created by your own training script only.
    schema = json.loads(SCHEMA_FILE.read_text(encoding="utf-8"))
    if not isinstance(saved, dict) or "model" not in saved:
        raise ValueError("Saved estimator has an unexpected structure.")
    fields = saved.get("feature_names", [])
    if not fields or fields != schema.get("feature_names", []):
        raise ValueError("Saved estimator and input settings do not match.")
    if not saved.get("trained_without_previous_bill") or "previous_month_kwh" in fields:
        raise ValueError("This estimator expects the version that does not use previous bills.")
    categorical = saved.get("categorical_features", [])
    if set(categorical) != set(schema.get("categorical_features", [])):
        raise ValueError("Saved estimator and input settings have different categories.")
    for f in fields:
        if f not in categorical and f not in saved.get("numeric_medians", {}):
            raise ValueError(f"Missing saved input default for {f}.")
    return saved, schema

try:
    saved, schema = get_assets()
except Exception as ex:
    st.error(f"Cannot open the estimator: {ex}")
    st.stop()

FIELDS = schema["feature_names"]
CAT = set(schema["categorical_features"])
CHOICES = schema["category_values_training"]
MEDIANS = saved["numeric_medians"]

def explain_influence(group_key: str, contribution: float, answers: dict) -> str:
    """Citizen-friendly interpretations of existing SHAP group contributions.

    Never claim the features cause electricity consumption or that the magnitude
    is the consumption of an appliance.
    """
    direction = "a higher" if contribution > 1e-8 else "a lower" if contribution < -1e-8 else "a similar"
    consequence = f"is associated with {direction} monthly estimate in the household patterns used by this tool."
    if group_key == "electricity_provider_csc_area":
        area = html.escape(str(answers.get(group_key, "your selected area")))
        return f"Homes recorded in {area} are associated with {direction} estimate in the historical data. This does not mean the area itself changes electricity use."
    if group_key == "floor_area":
        return f"The home size you entered {consequence}"
    if group_key == "no_of_household_members":
        n = int(answers.get(group_key, 0))
        return f"A household with {n} {'person' if n == 1 else 'people'} {consequence}"
    if group_key == "month_of_year":
        month = MONTHS[int(answers.get(group_key, 1)) - 1]
        return f"For {month}, the historical household patterns point to {direction} estimate."
    if group_key == "type_of_house":
        return f"Your selected type of home {consequence}"
    if group_key == "no_of_electricity_meters":
        return f"The number of electricity meters you entered {consequence}"
    if group_key == "type_of_electricity_meter":
        return f"The meter type you selected {consequence}"
    if group_key == "is_there_business_carried_out_in_the_household":
        has_business = str(answers.get(group_key, 'No')).lower() == 'yes'
        return ("Running a business from home" if has_business else "Not running a business from home") + f" {consequence}"
    for count_field, appliance, hours_field, _, _ in APPLIANCES:
        if group_key != count_field:
            continue
        count = int(answers.get(count_field, 0))
        if count <= 0:
            return f"Having no {appliance.lower()} units {consequence}"
        raw_hours = float(answers.get(hours_field, 0.0))
        # All weekly usage columns contain summed item-hours across devices.
        hours_per_day = raw_hours / (7 * count)
        hours = f"{hours_per_day:.1f}".rstrip('0').rstrip('.')
        if count == 1:
            intro = f"Your {appliance.lower()} and its reported use of about {hours} hours a day"
        else:
            intro = f"Your {count} {appliance.lower()} units and reported use of about {hours} hours a day per item"
        return f"{intro} {consequence}"
    return f"This household detail {consequence}"

st.markdown('''<div class="hero"><div class="brand">HOME ENERGY · SRI LANKA</div>
<h1>Estimate your home's electricity use</h1>
<p>Answer a few questions about your home and everyday appliance use. We'll give you an approximate monthly estimate. No old electricity bill needed.</p>
<div class="pillrow"><span class="pill">✓ No account required</span><span class="pill">✓ Just your household details</span><span class="pill">✓ A simple explanation</span></div></div>''', unsafe_allow_html=True)
st.markdown('''<div class="intro"><strong>Before you begin:</strong> This provides a rough estimate, not your exact electricity use or bill amount. Results can differ from your actual meter reading.</div>''', unsafe_allow_html=True)

values = {}
st.markdown('<div class="step"><span>1</span> Your home</div>', unsafe_allow_html=True)
st.caption("A few details help us understand your household.")
with st.container(border=True):
    left, right = st.columns(2, gap="large")
    with left:
        if "month_of_year" in FIELDS:
            mon = st.selectbox("Which month are you estimating?", MONTHS, index=8)
            values["month_of_year"] = MONTHS.index(mon) + 1
        if "no_of_household_members" in FIELDS:
            values["no_of_household_members"] = st.number_input("People living in your home", min_value=1, max_value=50, value=4, step=1)
        if "floor_area" in FIELDS:
            values["floor_area"] = st.number_input("Approximate floor area (sq ft)", min_value=1.0, max_value=100000.0,
                value=float(MEDIANS.get("floor_area", 1000)), step=50.0,
                help="Enter the floor area in square feet (ft²) for the part of your home covered by this electricity meter.")
        if "type_of_house" in FIELDS:
            labels = CHOICES["type_of_house"]
            values["type_of_house"] = st.selectbox("What type of home do you live in?", labels,
                index=labels.index("Single House - Single Floor") if "Single House - Single Floor" in labels else 0)
    with right:
        if "electricity_provider_csc_area" in FIELDS:
            labels = CHOICES["electricity_provider_csc_area"]
            values["electricity_provider_csc_area"] = st.selectbox("Your electricity service area", labels,
                index=labels.index("NEGOMBO") if "NEGOMBO" in labels else 0,
                help="Only service areas represented in the available household data are included.")
        if "no_of_electricity_meters" in FIELDS:
            values["no_of_electricity_meters"] = st.number_input("Number of electricity meters", 1, 20, 1)
        if "type_of_electricity_meter" in FIELDS:
            values["type_of_electricity_meter"] = st.selectbox("Type of electricity meter", CHOICES["type_of_electricity_meter"])
        if "is_there_business_carried_out_in_the_household" in FIELDS:
            values["is_there_business_carried_out_in_the_household"] = st.selectbox(
                "Do you run a business from home?", CHOICES["is_there_business_carried_out_in_the_household"])

st.markdown('<div class="step"><span>2</span> Appliances and daily use</div>', unsafe_allow_html=True)
st.caption("Enter the number of each appliance and its average hours per day per appliance over a typical week. For laptops, enter charging hours—not total computer-use time.")

# Verified against 03_build_features.py: all ordinary-appliance weekly-hours
# features are summed across individually recorded appliances of the same type.
# AC, fan and light roster weekly item-hours are likewise summed across items.
# The UI asks for an AVERAGE daily duration PER ITEM for all 12 types.
# A representative daily average across a typical week approximates the survey's
# previous-week, per-item totals. This is not an exact weekday/weekend diary.
for count_field, name, hours_field, hint, unused in APPLIANCES:
    if count_field not in FIELDS and hours_field not in FIELDS:
        continue
    with st.container(border=True):
        top, qty_col, hours_col = st.columns([2.25, 1, 1.6], gap="medium", vertical_alignment="center")
        with top:
            st.markdown(f"**{name}**")
            st.caption(hint)
        qty = 0
        if count_field in FIELDS:
            with qty_col:
                def_qty = int(max(0, min(100, round(float(MEDIANS.get(count_field, 0))))))
                qty = st.number_input("How many?", min_value=0, max_value=100, value=def_qty,
                    step=1, key="qty_"+count_field, label_visibility="visible")
            values[count_field] = qty
        if hours_field in FIELDS:
            if qty > 0:
                # Every weekly-hours feature is the sum across all owned items.
                divider = 7 * qty
                default_h = round(min(24.0, max(0.0, float(MEDIANS.get(hours_field, 0))/divider)), 1)
                with hours_col:
                    daily = st.number_input(
                        "Charging hours per day per laptop" if count_field == "count_laptops" else "Hours per day per appliance",
                        min_value=0.0, max_value=24.0, value=float(default_h), step=0.5,
                        key="hrs_"+hours_field,
                        help=("Average charging duration for each laptop across a typical week."
                              if count_field == "count_laptops" else
                              "Average daily operating duration for one appliance of this type across a typical week."))
                # Model expects total weekly *item*-hours for every appliance type.
                values[hours_field] = float(round(float(daily) * 7 * qty, 6))
            else:
                values[hours_field] = 0.0

# Any unseen optional input should fail safe rather than silently change the model's features.
missing = sorted(set(FIELDS) - set(values))

st.markdown('<div class="step"><span>3</span> Your electricity estimate</div>', unsafe_allow_html=True)
st.caption("Review the details and calculate your estimated monthly use.")

# Summarize what the resident entered, not raw engineering field identifiers.
with st.expander("Review your household details", expanded=False):
    st.write(f"**Household:** {values.get('no_of_household_members', '—')} people · "
             f"{values.get('type_of_house', '—')} · "
             f"{values.get('electricity_provider_csc_area', '—')}")
    st.write(f"**Month:** {MONTHS[int(values.get('month_of_year', 1))-1]} · "
             f"**Floor area:** {values.get('floor_area', '—')} sq ft")
    rows = []
    for c, name, h, _, _ in APPLIANCES:
        if int(values.get(c, 0)) > 0:
            hrs = float(values.get(h, 0)) / (7 * int(values[c]))
            rows.append({"Appliance":name,"Number":int(values[c]),"Hours per day per item":round(hrs,1)})
    if rows:
        cells = []
        for entry in rows:
            cells.append(
                "<tr><td>" + html.escape(str(entry["Appliance"])) + "</td>"
                + "<td>" + str(int(entry["Number"])) + "</td>"
                + "<td>" + f'{float(entry["Hours per day per item"]):g}' + "</td></tr>"
            )
        st.markdown(
            '<table class="review-table"><thead><tr><th>Appliance</th><th>Number</th>'
            '<th>Hours per day per item</th></tr></thead><tbody>' + ''.join(cells) + '</tbody></table>',
            unsafe_allow_html=True,
        )
    else:
        st.write("No appliances selected.")

# Fingerprinting prevents stale results after interactive input changes.
fingerprint = hashlib.sha256(json.dumps(values, sort_keys=True, default=str).encode("utf-8")).hexdigest()
clicked = st.button("Estimate my monthly electricity use", type="primary", use_container_width=True)
if clicked:
    if missing:
        st.error("Some information is missing. Please review the form and try again.")
    else:
        invalid = [f for f in FIELDS if (str(values[f]) not in CHOICES[f] if f in CAT
                     else (not np.isfinite(float(values[f])) or float(values[f]) < 0))]
        if invalid:
            st.error("One or more answers could not be used. Please review your entries.")
        else:
            row = pd.DataFrame([{f: values[f] for f in FIELDS}], columns=FIELDS)
            for field in FIELDS:
                if field in CAT:
                    row[field] = row[field].astype("string").astype(str)
                else:
                    row[field] = pd.to_numeric(row[field]).astype(float)
            try:
                raw = float(np.asarray(saved["model"].predict(row), dtype=float).reshape(-1)[0])
                if not np.isfinite(raw):
                    raise ValueError("The estimated value was unavailable")
                st.session_state["citizen_prediction"] = {
                    "hash": fingerprint, "raw": raw, "display": max(0.0, raw),
                    "row": row.copy(), "values": values.copy(),
                }
            except Exception:
                st.error("We couldn't complete this estimate. Check the answers and try again.")

result = st.session_state.get("citizen_prediction")
if result is not None and result.get("hash") != fingerprint:
    st.info("You've changed some details. Estimate again to see the updated result.")
    result = None

if result is not None:
    estimate = result["display"]
    st.markdown(f'''<div class="result"><div class="lbl">YOUR ESTIMATED MONTHLY ELECTRICITY USE</div>
    <div class="num">{estimate:,.1f} <span style="font-size:1.35rem">kWh</span></div>
    <div class="hint">An approximate estimate for {MONTHS[int(values.get('month_of_year',1))-1]}. Actual electricity use may be considerably higher or lower. The source's monthly unit label is being verified.</div></div>''', unsafe_allow_html=True)
    st.markdown("<div class='step'><span>✓</span> How we arrived at your estimate</div>", unsafe_allow_html=True)
    st.markdown("Your answers about the home and daily appliance use shaped this estimate. The details below had the largest influence:")
    try:
        from catboost import Pool

        # EXACT existing CatBoost SHAP calculation and reconstruction validation.
        pool = Pool(result["row"], cat_features=list(CAT), feature_names=FIELDS)
        sh = np.asarray(saved["model"].get_feature_importance(data=pool, type="ShapValues"), dtype=float)
        if sh.shape != (1, len(FIELDS)+1):
            raise ValueError("Unexpected explanation shape")
        raw_rebuilt = float(sh[0,-1] + sh[0,:-1].sum())
        if not np.isclose(raw_rebuilt, result["raw"], atol=1e-5, rtol=0):
            raise ValueError("Explanation did not match the current estimate")

        # PRESENTATION only: group count and use contributions of the same
        # appliance under one household-friendly label to avoid duplicate cards.
        impacts = sh[0, :-1]
        grouped = {}
        for i, field in enumerate(FIELDS):
            label = FRIENDLY.get(field, "Home details")
            group_key = field
            icon = "🏠"
            note = "Your answer influenced the estimate."
            for count_field, appliance_name, hours_field, _hint, _ in APPLIANCES:
                if field in (count_field, hours_field):
                    group_key = count_field
                    label = appliance_name + " details"
                    note = "The number you have and how often you use it were considered together."
                    icon = {
                        "Refrigerator":"🧊", "Television":"📺", "Washing machine":"🧺",
                        "Rice cooker":"🍚", "Electric kettle":"☕", "Electric oven":"🍞",
                        "Microwave":"🍽️", "Water pump":"💧", "Laptop":"💻",
                        "Air conditioner":"❄️", "Fan":"🌀", "Light":"💡",
                    }.get(appliance_name, "🏠")
                    break
            if group_key == field:
                if field == "electricity_provider_csc_area":
                    label, icon, note = "Electricity service area", "📍", "The area you selected was part of the estimate."
                elif field == "floor_area":
                    label, icon, note = "Size of your home", "🏡", "The home size you entered was part of the estimate."
                elif field == "no_of_household_members":
                    label, icon, note = "People at home", "👨‍👩‍👧‍👦", "The number of people in your home was considered."
                elif field == "month_of_year":
                    label, icon, note = "Month of the year", "📅", "The month you selected was part of the estimate."
                else:
                    note = "This household detail was part of the estimate."
            if group_key not in grouped:
                grouped[group_key] = {"label":label,"icon":icon,"note":note,"value":0.0}
            grouped[group_key]["value"] += float(impacts[i])
        # Aggregating existing contributions does not alter the calculation.
        if not np.isclose(sum(g["value"] for g in grouped.values()),float(impacts.sum()),atol=1e-6):
            raise ValueError("Grouped explanation total mismatch")

        ranked = sorted(grouped.items(), key=lambda pair: abs(pair[1]["value"]), reverse=True)[:5]
        for group_key, item in ranked:
            sentence = explain_influence(group_key, item["value"], result["values"])
            st.markdown(
                f'<div class="influence">'
                f'<div class="influence-icon" aria-hidden="true">{html.escape(item["icon"])}</div>'
                f'<div class="influence-main"><div class="influence-title">{html.escape(item["label"])}</div>'
                f'<div class="influence-sub">{sentence}</div></div></div>',
                unsafe_allow_html=True,
            )
        st.markdown("""<div class="mini-note">These explanations describe patterns in historical
        household information. They do not measure the electricity used by each appliance,
        and a feature's influence on the estimate does not mean it causes a change in electricity use.
        </div>""",unsafe_allow_html=True)
    except Exception:
        st.info("We can show your estimate, but its detailed explanation is not available right now.")

st.markdown('''<div class="site-footer"><strong>About this estimate</strong><br>
This is an experimental guide based on historical household information from Sri Lanka.
Your actual electricity use may differ, and this tool does not calculate your bill.
Your input hours are typical daily averages; the original survey recorded the previous week. The source documentation also has an unresolved electricity-unit label. Please do not rely on this estimate for important financial decisions.
</div>''',unsafe_allow_html=True)
