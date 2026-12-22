"""AI briefing: Claude writes it from the saved tables, then Python checks every number it cites.

Two ways to reach Claude: the API when ANTHROPIC_API_KEY is set, otherwise the Claude Code program installed
and signed in on this machine. The key is handed to the Anthropic client and nothing else, and the sign-in
belongs to Claude Code: this file never reads it.
"""

import copy
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import anthropic
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline.service import ALL_PRODUCTS, promo_prefix  # noqa: E402

MODEL = "claude-sonnet-5-5"
KEY_NAME = "ANTHROPIC_API_KEY"
TIMEOUT = 180  # seconds for one call to Claude
CLI_UNAVAILABLE = "Claude Code is not available on this machine; showing the last saved briefing"
ALL = "All channels"
TOP_ROWS = 10
RULES = {"fair_share": "fair share", "margin_first": "margin first"}
# Stored as shares of 1, shown and cited as percentages.
PERCENT = {"planned_lift", "measured_lift", "wape", "mape", "bias", "fill_rate"}
RADAR_FIELDS = {
    "lead_time_weeks": 0, "unit_cost": 2, "first_risk_week": None, "first_short_week": None,
    "shortfall_units": 0, "shortfall_value": 0, "order_by_week": None, "actionable": None, "driver": None,
    "max_weeks_of_supply": 1, "end_of_season_units": 0, "end_of_season_weeks_of_supply": 1, "excess_units": 0,
    "excess_value": 0, "excess_driver": None, "lift_event": None, "planned_lift": 0, "measured_lift": 0,
    "lift_gap_points": 0, "scenario_excess_units": 0, "scenario_excess_value": 0,
}
STOCKOUT_FIELDS = ["lead_time_weeks", "first_short_week", "shortfall_units", "shortfall_value", "order_by_week",
                   "actionable", "driver"]
OVERSTOCK_FIELDS = ["max_weeks_of_supply", "end_of_season_units", "end_of_season_weeks_of_supply", "excess_units",
                    "excess_value", "excess_driver"]
SCENARIO_FIELDS = ["lift_event", "planned_lift", "measured_lift", "lift_gap_points", "scenario_excess_units",
                   "scenario_excess_value"]
STORE_FIELDS = {**{f: d for f, d in RADAR_FIELDS.items() if f not in SCENARIO_FIELDS},
                "hidden": None, "transfer_in_units": 0, "transfer_ship_by": None}
SERVICE_FIELDS = {"fill_rate": 1, "demand_units": 0, "shortfall_value": 0, "shortfall_revenue": 0}
PROMO_FIELDS = {"start_week": None, "end_week": None, "units_short": 0}  # cited with the event in front of the name
STORE_ROWS = 4  # hidden store stockouts sent to Claude, largest first
ACCURACY = {  # cited field -> (scope, model, column)
    f"{prefix}{who}_{measure}": (scope, model, measure)
    for prefix, scope in (("", "Overall"), ("promo_weeks_", "Promo weeks"))
    for who, model in (("forecast", "Forecast"), ("naive", "Seasonal naive"))
    for measure in ("wape", "mape", "bias")
}

SYSTEM = """You write a weekly supply briefing for a demand planner at an outdoor storage and furniture maker.
You get JSON with the SKU-locations (a product in a channel) most at risk, stores that run short while their channel total looks fine,
forecast accuracy, planner override bias at Walmart, and two ways to split the DB-04 spring build. You also get
projected fill rate and revenue at risk (service) and planned promotions that run while stock is short (promo_conflicts).
Write 7 to 9 items, most urgent first. Cover every stockout, the overstock, the hidden store stockouts, the planned-lift scenario, the DB-04
allocation choice, fill rate by channel with the total revenue at risk (for Sales), the promo conflicts (for Marketing), and
accuracy or override bias. Fill rate is a proxy for on-time-in-full and in-stock: say so once. Revenue at risk uses Keter's
selling price, which is unit cost plus margin. Store transfers are suggestions: call them that.

Each item has:
- headline: under 12 words.
- paragraph: 2 to 3 short sentences saying what is happening and why it matters.
- action: one concrete next step the planner can take. If a SKU-location is not actionable, it is too late to reorder in time, so
  suggest something else, such as moving stock between channels or expediting.
- claims: one entry for every number and every date in the headline, paragraph and action.

Claims are checked by a program against the source tables, so:
- Copy values exactly as given. Do not calculate, add, round, estimate or convert anything, and use no number or date
  that is not in the JSON.
- table, sku_id, channel, store_id and field name the place the value came from. Use the JSON's own names for these.
- store_id is the store's id for the store_radar table and null for every other table.
- sku_id is null for the accuracy and override_bias tables, and for service rows about all products. Use channel "All channels" for overall accuracy and for
  DB-04 totals across channels.
- value is the bare value: a number without units, or a date as YYYY-MM-DD.
- text is the short phrase from your writing that contains the value.

In the headline, paragraph and action use plain planner language: product names, not field names. Say products (or
SKU-locations when the place matters) for what is at risk, and never use the word pair. Write dates like
May 24, 2027, money with a dollar sign and thousands separators, and say units, weeks or % after a number. WAPE is the
average forecast error; naive means repeating last year's sales. A positive bias means too high."""

_text = {"type": "string"}
SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["items"],
    "properties": {"items": {"type": "array", "items": {
        "type": "object", "additionalProperties": False, "required": ["headline", "paragraph", "action", "claims"],
        "properties": {
            "headline": _text, "paragraph": _text, "action": _text,
            "claims": {"type": "array", "items": {
                "type": "object", "additionalProperties": False,
                "required": ["text", "table", "sku_id", "channel", "store_id", "field", "value"],
                "properties": {
                    "text": _text,
                    "table": {"type": "string", "enum": ["radar", "store_radar", "allocation", "accuracy",
                                                         "override_bias", "service", "promo_conflicts"]},
                    "sku_id": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                    "channel": _text, "store_id": {"anyOf": [{"type": "string"}, {"type": "null"}]}, "field": _text,
                    "value": {"anyOf": [{"type": "number"}, {"type": "string"}, {"type": "boolean"}]},
                },
            }},
        },
    }}},
}


# Text in, text out: no built-in tools, no connected servers, no skills, hooks, project notes or user settings.
CLI_OPTIONS = [
    "--print", "--model", MODEL, "--effort", "medium", "--output-format", "json",
    "--tools", "", "--strict-mcp-config", "--disable-slash-commands", "--safe-mode", "--restricted",
    "--no-session-persistence",
    "--system-prompt", "You write supply planning briefings. Reply with one JSON object and nothing else.",
]


class BriefingError(Exception):
    """A problem the app can show as it is. Never carries the key or raw text from the API or Claude Code."""


def load_tables(out_dir=ROOT / "outputs"):
    return {name: pd.read_parquet(Path(out_dir) / f"{name}.parquet")
            for name in ("radar", "store_radar", "allocation", "accuracy", "override_bias", "service",
                         "promo_conflicts")}


# ---------- what Claude sees ----------

def plain(field, value, decimals=1):
    """A table value as it is cited: dates as text, shares as percentages, numbers rounded."""
    if pd.isna(value):
        return None
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d")
    if isinstance(value, str) or pd.api.types.is_bool(value):
        return value if isinstance(value, str) else bool(value)
    value = round(float(value) * (100 if field in PERCENT else 1), decimals or 0)
    return int(value) if value.is_integer() else value


def top_rows(radar):
    """Stockouts by first short week, then overstock, then the planned-lift scenario; ten at most."""
    short = radar[radar.shortfall_units > 0].sort_values("first_short_week")
    over = radar[radar.overstock].sort_values("excess_value", ascending=False)
    scenario = radar[radar.scenario_overstock].sort_values("scenario_excess_value", ascending=False)
    return pd.concat([short, over, scenario]).drop_duplicates(["sku_id", "channel"]).head(TOP_ROWS)


def hidden_rows(stores):
    """Stores running short while their channel total looks fine, largest shortfall first."""
    return stores[stores.hidden].sort_values("shortfall_value", ascending=False).head(STORE_ROWS)


def service_rows(tables):
    """Fill rate and revenue at risk: every channel total, then each product and channel that runs out."""
    table = tables["service"]
    table = table[table.store_id.isna()]
    total = table.sku_id == ALL_PRODUCTS
    rows = pd.concat([table[total], table[~total & (table.shortfall_units > 0)]])
    return [{"sku_id": None if r.sku_id == ALL_PRODUCTS else r.sku_id, "channel": r.channel,
             **{f: plain(f, r[f], SERVICE_FIELDS[f]) for f in ("fill_rate", "shortfall_revenue")}} for _, r in rows.iterrows()]


def promo_rows(conflicts):
    """Promotions that run while a whole channel is short."""
    rows = conflicts[conflicts.store_id.isna() & (conflicts.status == "Short")]
    return [{"sku_id": r.sku_id, "product": r["name"], "channel": r.channel, "promotion": r.event_name,
             **{f"{promo_prefix(r.event_name)}_{f}": plain(f, r[f], d) for f, d in PROMO_FIELDS.items()}}
            for _, r in rows.iterrows()]


def build_input(tables):
    """Compact summary for Claude. No raw history."""
    rows = []
    for _, r in top_rows(tables["radar"]).iterrows():
        fields = (STOCKOUT_FIELDS if r.shortfall_units > 0 else []) + (OVERSTOCK_FIELDS if r.overstock else []) + (
            SCENARIO_FIELDS if r.scenario_overstock else [])
        rows.append({"sku_id": r.sku_id, "product": r["name"], "channel": r.channel,
                     **{f: plain(f, r[f], RADAR_FIELDS[f]) for f in fields}})
    stores = [{"sku_id": r.sku_id, "product": r["name"], "channel": r.channel, "store_id": r.store_id, "store": r.store_name,
               **{f: plain(f, r[f], STORE_FIELDS[f]) for f in (
                   "first_short_week", "shortfall_units", "shortfall_value", "transfer_in_units", "transfer_ship_by")}}
              for _, r in hidden_rows(tables["store_radar"]).iterrows()]
    allocation = []
    mine = tables["allocation"][tables["allocation"].sku_id == "DB-04"]
    for channel in [*mine.channel.unique(), ALL]:
        row = {"sku_id": "DB-04", "channel": channel}
        for field in ("need", *(f"{rule}_{part}" for rule in RULES for part in ("allocated", "short", "margin_earned"))):
            row[field] = plain(field, lookup(tables, "allocation", "DB-04", channel, field), 0)
        allocation.append(row)
    bias = lookup(tables, "override_bias", None, "Walmart", "bias")
    return {
        "radar": rows,
        "store_radar": stores,
        "service": service_rows(tables),
        "promo_conflicts": promo_rows(tables["promo_conflicts"]),
        "allocation": allocation,
        "accuracy": {"channel": ALL, "unit": "%", **{
            f: plain(ACCURACY[f][2], lookup(tables, "accuracy", None, ALL, f)) for f in ACCURACY}},
        "override_bias": {"channel": "Walmart", "unit": "%", "bias": plain("bias", bias)},
    }


# ---------- the checker ----------

def lookup(tables, table, sku_id, channel, field, store_id=None):
    """The stored value behind a claim. Raises KeyError when no such value exists.

    A store in a table that has none, or a store_radar claim without one, is not found.
    """
    if table in ("service", "promo_conflicts"):
        rows = tables[table]
        rows = rows[(rows.sku_id == (sku_id or ALL_PRODUCTS)) & (rows.channel == channel)
                    & (rows.store_id.isna() if store_id is None else rows.store_id == store_id)]
        if table == "service":
            if field not in SERVICE_FIELDS:
                raise KeyError(field)
            return _single(rows, field)
        for event in rows.event_name.unique():
            column = field.removeprefix(promo_prefix(event) + "_")
            if column != field and column in PROMO_FIELDS:
                return _single(rows[rows.event_name == event], column)
        raise KeyError(field)
    if (table == "store_radar") != (store_id is not None):
        raise KeyError(store_id)
    if table == "store_radar":
        if field not in STORE_FIELDS:
            raise KeyError(field)
        rows = tables[table]
        return _single(rows[(rows.sku_id == sku_id) & (rows.channel == channel) & (rows.store_id == store_id)], field)
    if table == "accuracy":
        scope, model, column = ACCURACY[field]
        if channel != ALL:
            if scope != "Overall":
                raise KeyError(channel)
            scope = "By channel"
        rows = tables["accuracy"].query("scope == @scope and channel == @channel and model == @model")
        return _single(rows, column)
    if table == "override_bias":
        rows = tables["override_bias"]
        return _single(rows[rows.channel == channel], field)
    rows = tables[table]
    rows = rows[rows.sku_id == sku_id]
    if table == "radar":
        if field not in RADAR_FIELDS:
            raise KeyError(field)
        return _single(rows[rows.channel == channel], field)
    column = field
    for prefix, rule in RULES.items():
        if field.startswith(prefix + "_"):
            column = field.removeprefix(prefix + "_")
            rows = rows[rows.rule.isin([rule, "full need"])]
            break
    else:  # need, minimum and margin per unit do not depend on the rule
        if field not in ("need", "committed_min", "margin_per_unit"):
            raise KeyError(field)
        rows = rows.drop_duplicates(["sku_id", "channel"])
    if channel == ALL and column in ("need", "committed_min", "allocated", "short", "margin_earned") and len(rows):
        return rows[column].sum()
    return _single(rows[rows.channel == channel], column)


def _single(rows, column):
    if len(rows) != 1:
        raise KeyError("no single matching row")
    return rows.iloc[0][column]


def read_number(value):
    """(number, decimals shown) from 1587, 16.5, "$1,587" or "16.5%"; None when it is not a number."""
    if isinstance(value, bool):
        return None
    text = re.sub(r"[$,%\s]", "", str(value))
    if not re.fullmatch(r"[+-]?\d+(\.\d+)?", text):
        return None
    return float(text), len(text.partition(".")[2].rstrip("0") if isinstance(value, float) else text.partition(".")[2])


def read_date(value):
    for style in ("%Y-%m-%d", "%b %d, %Y", "%B %d, %Y"):
        try:
            return datetime.strptime(str(value).strip(), style).date()
        except ValueError:
            pass
    return None


def matches(field, stored, value):
    """Does the cited value agree with the stored one? Numbers may be rounded, dates may not."""
    if pd.isna(stored):
        return False
    if isinstance(stored, pd.Timestamp):
        return read_date(value) == stored.date()
    if pd.api.types.is_bool(stored):
        return str(value).strip().lower() == str(bool(stored)).lower()
    if isinstance(stored, str):
        return str(value).strip().lower() == stored.lower()
    cited = read_number(value)
    if cited is None:
        return False
    number, decimals = cited
    stored = float(stored) * (100 if _is_percent(field) else 1)
    return abs(stored - number) <= 0.5 * 10.0**-decimals + 1e-9


def _is_percent(field):
    return field in PERCENT or ACCURACY.get(field, ("", "", ""))[2] in PERCENT


def verify_claim(claim, tables):
    """The claim plus "verified" and "correct_value" (None when the tables hold no such value)."""
    try:
        stored = lookup(tables, claim["table"], claim["sku_id"], claim["channel"], claim["field"],
                        claim.get("store_id"))  # briefings saved before the store split have no store_id
    except KeyError:
        return {**claim, "verified": False, "correct_value": None}
    field = claim["field"]
    unit = "wape" if _is_percent(field) else field
    cited = read_number(claim["value"])
    decimals = cited[1] if cited else STORE_FIELDS.get(field, RADAR_FIELDS.get(field)) or 0
    return {**claim, "verified": matches(field, stored, claim["value"]), "correct_value": plain(unit, stored, decimals)}


MONTHS = "Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec"
DATE = re.compile(rf"\b(?:{MONTHS})[a-z]*\.? \d{{1,2}}(?!\w)(?:, \d{{4}})?|\b\d{{4}}-\d{{2}}-\d{{2}}\b")
NOT_DATA = re.compile(r"\b[A-Z]{2}-\d{2}\b|July 4th|\b(?:4|12) weeks of supply|\b20\d\d\b")
NUMBER = re.compile(r"(?<![\w.])-?\$?\d[\d,]*(?:\.\d+)?%?")


def uncited_numbers(item, names=()):
    """Numbers and dates in the writing that no claim in the same item backs up."""
    text = " ".join([item["headline"], item["paragraph"], item["action"]])
    for name in names:
        text = text.replace(name, " ")
    dates = {read_date(c["value"]) for c in item["claims"]} - {None}
    numbers = [n for c in item["claims"] if (n := read_number(c["value"]))]
    missing = []
    for found in DATE.findall(text):
        day = read_date(found.replace(".", ""))
        short = {f"{d:%b} {d.day}" for d in dates} | {f"{d:%B} {d.day}" for d in dates}
        if day not in dates and found.replace(".", "") not in short:
            missing.append(found)
    rest = NOT_DATA.sub(" ", DATE.sub(" ", text))
    for found in NUMBER.findall(rest):
        found = found.rstrip(",")
        number, decimals = read_number(found)
        if not any(abs(abs(number) - abs(n)) <= 0.5 * 10.0**-decimals + 1e-9 for n, _ in numbers):
            missing.append(found)
    return list(dict.fromkeys(missing))


def verify(briefing, tables):
    """Checked copy of a briefing. The briefing passed in is not changed."""
    names = sorted(set(tables["radar"]["name"]), key=len, reverse=True)
    items = [{**item, "claims": [verify_claim(c, tables) for c in item["claims"]],
              "uncited": uncited_numbers(item, names)} for item in briefing["items"]]
    claims = [c for item in items for c in item["claims"]]
    good = sum(c["verified"] for c in claims)
    return {**briefing, "items": items, "verified": good, "failed": len(claims) - good,
            "uncited": sum(len(item["uncited"]) for item in items)}


def change_one_number(briefing, tables):
    """Test switch: (changed copy, what changed). Alters one correct number; the original is untouched."""
    changed = copy.deepcopy(briefing)
    for item in changed["items"]:
        for claim in item["claims"]:
            number = read_number(claim["value"])
            if number and verify_claim(claim, tables)["verified"]:
                before = claim["value"]
                step = max(abs(number[0]) * 0.1, 1)
                claim["value"] = int(round(number[0] + step)) if number[1] == 0 else round(number[0] + step, number[1])
                return changed, {"text": claim["text"], "before": before, "after": claim["value"]}
    return changed, None


# ---------- asking Claude, saving the result ----------

def has_key():
    return bool(os.environ.get(KEY_NAME, "").strip())


def claude_path():
    """Where the Claude Code program is, or None. The app may start without ~/.local/bin on PATH."""
    return shutil.which("claude") or shutil.which("claude", path=str(Path.home() / ".local" / "bin"))


def can_generate():
    return has_key() or claude_path() is not None


def model_line(model):
    """Who wrote the briefing, for the screen: claude-sonnet-5-5 reads Claude Sonnet 5.5."""
    found = re.match(r"claude-([a-z]+)-(\d+(?:-\d{1,2})?)(?!\d)", model)
    name = f"Claude {found[1].title()} {found[2].replace('-', '.')}" if found else model
    return f"{name} via the Claude API" if has_key() else (
        f"{name} via Claude Code (demo); production would call the Claude API with a company key")


def ask_claude(payload, client=None):
    """The briefing from Claude. Returns (items, model name)."""
    return ask_api(payload, client) if client or has_key() else ask_cli(payload)


def child_environment():
    """Environment for Claude Code: no API key or token, so it uses its own sign-in. Also without the marks of a
    Claude Code session that may have started the app, and the library path start.sh sets for numpy."""
    def keep(name):
        if name in ("CLAUDE_CONFIG_DIR", "CLAUDE_CODE_OAUTH_TOKEN"):
            return True
        return not name.startswith("CLAUDE") and name not in (
            KEY_NAME, "ANTHROPIC_AUTH_TOKEN", "AI_AGENT", "LD_LIBRARY_PATH")
    return {name: value for name, value in os.environ.items() if keep(name)}


def run_cli(program, prompt):
    """One Claude Code call in an empty folder. Returns (reply text, model that wrote it)."""
    try:
        with tempfile.TemporaryDirectory() as folder:
            done = subprocess.run([program, *CLI_OPTIONS], input=prompt, capture_output=True, encoding="utf-8",
                                  errors="replace", timeout=TIMEOUT, env=child_environment(), cwd=folder)
    except subprocess.TimeoutExpired:
        raise BriefingError(f"Claude did not finish within {TIMEOUT} seconds. Please try again.") from None
    except OSError:
        raise BriefingError(CLI_UNAVAILABLE) from None
    try:
        result = json.loads(done.stdout)
        text, failed, models = result["result"], result["is_error"], result["modelUsage"]
        status = result.get("api_error_status")
    except (ValueError, KeyError, TypeError):
        raise BriefingError("Claude Code stopped without an answer. Please try again.") from None
    if failed:
        if status in (401, 403) or result.get("api_error") == "no_credential" or "/login" in str(text):
            raise BriefingError(CLI_UNAVAILABLE)
        if status == 429 or "limit" in str(text).lower():
            raise BriefingError("The Claude plan's usage limit is reached. Try again later.")
        raise BriefingError("Claude Code returned an error. Please try again.")
    # Claude Code may use a small model for side tasks; the writer is the one with the most output.
    return text, max(models, key=lambda m: models[m].get("outputTokens", 0), default="unknown model")


def read_items(text):
    """The briefing items in a reply, with or without code fences around it. Raises ValueError if it breaks SCHEMA."""
    start, end = text.find("{"), text.rfind("}")
    items = json.loads(text[start:end + 1])["items"] if 0 <= start < end else None
    if not isinstance(items, list) or not items:
        raise ValueError("no items")
    item_rules = SCHEMA["properties"]["items"]["items"]
    claim_rules = item_rules["properties"]["claims"]["items"]
    for item in items:
        _check_fields(item, item_rules["required"], "item")
        if not all(isinstance(item[f], str) for f in ("headline", "paragraph", "action")):
            raise ValueError("item text is not text")
        if not isinstance(item["claims"], list):
            raise ValueError("claims is not a list")
        for claim in item["claims"]:
            _check_fields(claim, claim_rules["required"], "claim")
            if not all(isinstance(claim[f], str) for f in ("text", "table", "channel", "field")):
                raise ValueError("claim text is not text")
            if claim["table"] not in claim_rules["properties"]["table"]["enum"]:
                raise ValueError("unknown table")
            if not isinstance(claim["sku_id"], str | None) or not isinstance(claim["store_id"], str | None):
                raise ValueError("wrong kind of sku_id or store_id")
            if not isinstance(claim["value"], str | int | float):
                raise ValueError("wrong kind of value")
    return items


def _check_fields(record, names, what):
    if not isinstance(record, dict) or set(record) != set(names):
        raise ValueError(f"{what} does not have exactly these fields: {', '.join(names)}")


def ask_cli(payload):
    """Ask through Claude Code, once more if the reply is not a valid briefing."""
    program = claude_path()
    if program is None:
        raise BriefingError(CLI_UNAVAILABLE)
    prompt = (f"{SYSTEM}\n\nReply with only a JSON object that fits this JSON Schema, with no code fences or other "
              f"text:\n{json.dumps(SCHEMA, separators=(',', ':'))}\n\nInput:\n"
              f"{json.dumps(payload, separators=(',', ':'))}")
    for again in ("", "\n\nAn earlier reply was not valid. Follow the JSON Schema exactly."):
        text, model = run_cli(program, prompt + again)
        try:
            return read_items(text), model
        except (ValueError, KeyError, TypeError, AttributeError):
            continue
    raise BriefingError("The AI reply could not be read as a briefing. Please try again.")


def ask_api(payload, client=None):
    """One API call. Returns (items, model name)."""
    if client is None:
        client = anthropic.Anthropic(api_key=os.environ[KEY_NAME].strip(), timeout=TIMEOUT)
    try:
        reply = client.messages.create(
            model=MODEL, max_tokens=16000, system=SYSTEM,
            output_config={"effort": "medium", "format": {"type": "json_schema", "schema": SCHEMA}},
            messages=[{"role": "user", "content": json.dumps(payload, separators=(",", ":"))}],
        )
    except (anthropic.AuthenticationError, anthropic.PermissionDeniedError):
        problem = "The API key was not accepted. Check ANTHROPIC_API_KEY in Replit Secrets."
    except anthropic.RateLimitError:
        problem = "The AI service is busy or your usage limit is reached. Try again in a few minutes."
    except anthropic.APIConnectionError:
        problem = "Could not reach the AI service. Check the connection and try again."
    except anthropic.APIStatusError as error:
        problem = f"The AI service returned an error (status {error.status_code}). Try again, or check your API credits."
    else:
        if reply.stop_reason != "end_turn":
            raise BriefingError("The AI service stopped before finishing the briefing. Please try again.")
        try:
            items = json.loads("".join(b.text for b in reply.content if b.type == "text"))["items"]
        except (ValueError, KeyError, TypeError):
            items = None
        if not items:
            raise BriefingError("The AI reply could not be read as a briefing. Please try again.")
        return items, reply.model
    raise BriefingError(problem) from None  # drop the API error, which can hold request details


def generate(out_dir=ROOT / "outputs", client=None):
    """Ask for a new briefing, check it, log real failures and save it. Returns the saved briefing."""
    out_dir = Path(out_dir)
    tables = load_tables()
    items, model = ask_claude(build_input(tables), client)
    briefing = {"model": model, "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "items": items}
    failures = [c for item in verify(briefing, tables)["items"] for c in item["claims"] if not c["verified"]]
    if failures:
        with (out_dir / "briefing_failures.jsonl").open("a") as log:
            for claim in failures:
                log.write(json.dumps({"created_at": briefing["created_at"], "model": model, **claim}) + "\n")
    unfinished = out_dir / "briefing.json.tmp"
    unfinished.write_text(json.dumps(briefing, indent=1) + "\n")
    unfinished.replace(out_dir / "briefing.json")  # a restart never leaves half a briefing
    return briefing


def load_saved(out_dir=ROOT / "outputs"):
    path = Path(out_dir) / "briefing.json"
    return json.loads(path.read_text()) if path.exists() else None


if __name__ == "__main__":
    try:
        done = verify(generate(), load_tables())
        print(f"{done['model']}: {done['verified']} claims verified, {done['failed']} failed, "
              f"{done['uncited']} numbers without a claim")
    except BriefingError as error:
        print(error)
