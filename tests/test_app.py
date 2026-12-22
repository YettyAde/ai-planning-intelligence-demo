"""Checks on the AI briefing, its checker and the app. The real API and Claude Code are never called here."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import anthropic
import httpx2
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline import briefing, views  # noqa: E402

FAKE_KEY = "sk-ant-test-0123456789-not-a-real-key"
FOOTER = "Case study demo built on synthetic data. Not affiliated with Keter."
PAGES = ["Overview", "Demand and accuracy", "Supply: allocation and replenishment", "AI briefing"]


def claim(field, value, table="radar", sku_id="DB-04", channel="Home Depot", text="figure",
          store_id=None):
    return {"text": text, "table": table, "sku_id": sku_id, "channel": channel, "store_id": store_id, "field": field,
            "value": value}


ITEMS = [
    {"headline": "Large deck box runs out for Memorial Day",
     "paragraph": "Home Depot is 1,587 units short from May 24, 2027.", "action": "Order by Apr 5, 2027.",
     "claims": [claim("shortfall_units", 1587, text="1,587 units short"),
                claim("first_short_week", "2027-05-24", text="from May 24, 2027"),
                claim("order_by_week", "2027-04-05", text="by Apr 5, 2027")]},
    {"headline": "Walmart overrides run high", "paragraph": "Overrides are 14.9% too high.", "action": "Trim them.",
     "claims": [claim("bias", 14.9, "override_bias", None, "Walmart", "14.9% too high")]},  # wrong: 13.7
]


class FakeClient:
    """Stands in for the Anthropic client and remembers what it was asked."""

    def __init__(self, items=ITEMS, stop_reason="end_turn", error=None):
        self.calls, self.error = [], error
        self.reply = SimpleNamespace(model=briefing.MODEL, stop_reason=stop_reason, content=[
            SimpleNamespace(type="thinking", thinking=""),
            SimpleNamespace(type="text", text=json.dumps({"items": items}))])
        self.messages = SimpleNamespace(create=self.create)

    def create(self, **request):
        self.calls.append(request)
        if self.error:
            raise self.error
        return self.reply


@pytest.fixture(autouse=True)
def no_real_api(monkeypatch):
    """Every test starts without a key; building a real client or starting the real Claude Code fails."""
    monkeypatch.delenv(briefing.KEY_NAME, raising=False)

    def blocked(*args, **kwargs):
        raise AssertionError("a test tried to use the real API")
    monkeypatch.setattr(anthropic, "Anthropic", blocked)
    monkeypatch.setattr(briefing.subprocess, "run", blocked)


class FakeCli:
    """Stands in for subprocess.run. Gives one reply per call and remembers the calls."""

    def __init__(self, *replies, **result):
        self.replies, self.result, self.calls = list(replies), result, []

    def __call__(self, command, **options):
        self.calls.append((command, options))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        answer = {"result": reply, "is_error": False, "modelUsage": {
            "claude-haiku-5-5": {"outputTokens": 9}, "claude-sonnet-5-5": {"outputTokens": 2000}}, **self.result}
        return SimpleNamespace(stdout=json.dumps(answer), stderr="", returncode=int(answer["is_error"]))


GOOD_REPLY = json.dumps({"items": ITEMS})


@pytest.fixture
def cli(monkeypatch):
    """Pretend Claude Code is installed and gives these replies."""
    def install(*replies, **result):
        fake = FakeCli(*replies, **result)
        monkeypatch.setattr(briefing, "claude_path", lambda: "/home/someone/.local/bin/claude")
        monkeypatch.setattr(briefing.subprocess, "run", fake)
        return fake
    return install


@pytest.fixture(scope="module")
def tables():
    return briefing.load_tables()


# ---------- checker ----------

@pytest.mark.parametrize("good", [
    claim("shortfall_units", 1587), claim("shortfall_units", 1587.2), claim("shortfall_units", "1,587"),
    claim("shortfall_value", "$123,805"), claim("first_short_week", "2027-05-24"),
    claim("first_short_week", "May 24, 2027"), claim("actionable", True), claim("driver", "promo"),
    claim("planned_lift", 100), claim("measured_lift", 41), claim("measured_lift", "41.3%"),
    claim("lift_gap_points", 59), claim("scenario_excess_units", 523),
    claim("need", 1843, "allocation"), claim("margin_first_allocated", 1512, "allocation"),
    claim("fair_share_margin_earned", 152913, "allocation", channel="All channels"),
    claim("forecast_wape", 16.5, "accuracy", None, "All channels"), claim("forecast_wape", 16, "accuracy", None, "All channels"),
    claim("naive_wape", 17.2, "accuracy", None, "Walmart"),
    claim("bias", 13.7, "override_bias", None, "Walmart"),
    claim("shortfall_units", 232, "store_radar", "DB-03", "Lowe's", store_id="LOW-HOU"),
    claim("transfer_ship_by", "2027-05-24", "store_radar", "DB-03", "Lowe's", store_id="LOW-HOU"),
    claim("hidden", True, "store_radar", "DB-03", "Lowe's", store_id="LOW-HOU"),
    claim("fill_rate", 81.2, "service"), claim("fill_rate", 97.9, "service", None, "All channels"),
    claim("fill_rate", "97.4%", "service", None), claim("shortfall_revenue", "$275,075", "service", None, "All channels"),
    claim("fill_rate", 80.6, "service", store_id="HD-ATL"),
    claim("memorial_day_units_short", 1206, "promo_conflicts"),
    claim("memorial_day_start_week", "2027-05-24", "promo_conflicts"),
])
def test_correct_claims_pass(good, tables):
    assert briefing.verify_claim(good, tables)["verified"], good


@pytest.mark.parametrize("bad, correct", [
    (claim("shortfall_units", 1588), 1587), (claim("shortfall_units", 1600), 1587),
    (claim("shortfall_units", 1587.5), 1587.2), (claim("shortfall_units", "about 1587"), 1587),
    (claim("shortfall_units", -1587), 1587),
    (claim("first_short_week", "2027-05-31"), "2027-05-24"), (claim("first_short_week", "2027-05-25"), "2027-05-24"),
    (claim("actionable", False), True), (claim("driver", "season"), "promo"),
    (claim("measured_lift", 0.41), 41.32),
    (claim("margin_first_allocated", 1659, "allocation"), 1512),
    (claim("forecast_wape", 16.4, "accuracy", None, "All channels"), 16.5),
    (claim("bias", 14.9, "override_bias", None, "Walmart"), 13.7),
    (claim("shortfall_units", 1587, "store_radar", store_id="HD-ATL"), 477),  # the channel figure, cited for a store
    (claim("fill_rate", 97.4, "service"), 81.2),  # the retailer's figure, cited for one product
    (claim("shortfall_revenue", 123805, "service"), 163534),  # cost cited as revenue
    (claim("memorial_day_units_short", 1587, "promo_conflicts"), 1206),
])
def test_wrong_claims_fail_with_the_correct_value(bad, correct, tables):
    result = briefing.verify_claim(bad, tables)
    assert not result["verified"] and result["correct_value"] == correct


@pytest.mark.parametrize("unknown", [
    claim("shortfall_units", 1, sku_id="XX-99"), claim("made_up", 1), claim("allocated", 1659, "allocation"),
    claim("shortfall_units", 1, sku_id=None), claim("forecast_wape", 1, "accuracy", None, "Target"),
    claim("need", 0, "allocation", sku_id="XX-99", channel="All channels"),
    claim("shortfall_units", 477, "store_radar"),  # no store named
    claim("shortfall_units", 1587, store_id="HD-ATL"),  # channel table, but a store named
    claim("shortfall_units", 477, "store_radar", channel="Walmart", store_id="HD-ATL"),  # store of another retailer
    claim("planned_lift", 100, "store_radar", store_id="HD-ATL"),  # not kept by store
    claim("units_short", 1206, "promo_conflicts"), claim("labor_day_units_short", 1, "promo_conflicts"),  # which event?
    claim("filled_units", 1, "service"), claim("fill_rate", 100, "service", sku_id="XX-99"),
])
def test_claims_about_nothing_fail(unknown, tables):
    result = briefing.verify_claim(unknown, tables)
    assert not result["verified"] and result["correct_value"] is None


def test_claims_saved_before_the_store_split_still_pass(tables):
    old = {k: v for k, v in claim("shortfall_units", 1587).items() if k != "store_id"}
    assert briefing.verify_claim(old, tables)["verified"]


def test_claim_about_an_empty_date_fails(tables):
    assert not briefing.verify_claim(claim("first_short_week", "2027-05-24", sku_id="DB-01", channel="Walmart"),
                                     tables)["verified"]


def test_numbers_without_a_claim_are_found():
    item = {"headline": "DB-04 short 1,587 units", "action": "Order 900 by Apr 5 for July 4th.",
            "paragraph": "Compact Box, 55 gal runs out May 24, 2027, not May 31, 2027. Over 4 weeks of supply, up 12%.",
            "claims": ITEMS[0]["claims"]}
    assert briefing.uncited_numbers(item, ["Compact Box, 55 gal"]) == ["May 31, 2027", "12%", "900"]
    assert briefing.uncited_numbers(ITEMS[0]) == []


# ---------- what is sent ----------

def test_input_rows_and_values(tables):
    payload = briefing.build_input(tables)
    rows = payload["radar"]
    weeks = [r["first_short_week"] for r in rows if "first_short_week" in r]
    assert len(rows) <= 10 and weeks == sorted(weeks) and len(weeks) == 6
    assert all("first_short_week" in r for r in rows[:6]) and all("excess_units" in r for r in rows[6:])
    assert len([r for r in rows if "scenario_excess_units" in r]) == 1
    assert len(json.dumps(payload)) < 10_000  # a summary, not history
    for row in rows:
        for field in set(row) - {"sku_id", "product", "channel"}:
            assert briefing.verify_claim(claim(field, row[field], "radar", row["sku_id"], row["channel"]), tables)["verified"]
    assert payload["store_radar"]
    for row in payload["store_radar"]:
        for field in set(row) - {"sku_id", "product", "channel", "store_id", "store"}:
            assert briefing.verify_claim(claim(field, row[field], "store_radar", row["sku_id"], row["channel"],
                                               store_id=row["store_id"]), tables)["verified"], (row["store_id"], field)
    assert len(payload["service"]) == 6 + 6 and len(payload["promo_conflicts"]) == 4
    for table in ("service", "promo_conflicts"):
        for row in payload[table]:
            for field in set(row) - {"sku_id", "product", "channel", "promotion"}:
                assert briefing.verify_claim(claim(field, row[field], table, row["sku_id"], row["channel"]),
                                             tables)["verified"], (table, field)
    for row in payload["allocation"]:
        for field in set(row) - {"sku_id", "channel"}:
            assert briefing.verify_claim(claim(field, row[field], "allocation", "DB-04", row["channel"]), tables)["verified"]
    for field in briefing.ACCURACY:
        value = payload["accuracy"][field]
        assert briefing.verify_claim(claim(field, value, "accuracy", None, "All channels"), tables)["verified"], field


def test_request(tables):
    client = FakeClient()
    items, model = briefing.ask_claude(briefing.build_input(tables), client)
    assert items == ITEMS and model == "claude-sonnet-5-5" == client.calls[0]["model"]
    assert client.calls[0]["output_config"]["format"]["type"] == "json_schema"


# ---------- saving, logging, the key ----------

def test_generate_saves_and_logs_only_real_failures(tmp_path):
    saved = briefing.generate(tmp_path, FakeClient())
    assert briefing.load_saved(tmp_path) == saved and saved["items"] == ITEMS
    log = [json.loads(line) for line in (tmp_path / "briefing_failures.jsonl").read_text().splitlines()]
    assert len(log) == 1 and log[0]["field"] == "bias" and log[0]["correct_value"] == 13.7


def test_key_is_never_printed_or_saved(tmp_path, monkeypatch, capfd, caplog):
    caplog.set_level("DEBUG")
    monkeypatch.setenv(briefing.KEY_NAME, FAKE_KEY)
    used = []
    client = FakeClient()
    monkeypatch.setattr(anthropic, "Anthropic", lambda api_key, **k: used.append(api_key) or client)
    briefing.generate(tmp_path)
    assert used == [FAKE_KEY]  # the key reached the client, so the checks below mean something
    assert FAKE_KEY not in json.dumps(client.calls)

    request = httpx2.Request("POST", "https://example.invalid")
    client.error = anthropic.APIConnectionError(message=f"failed with {FAKE_KEY}", request=request)
    with pytest.raises(briefing.BriefingError) as caught:
        briefing.generate(tmp_path)
    assert FAKE_KEY not in str(caught.value) and caught.value.__suppress_context__
    out, err = capfd.readouterr()
    assert FAKE_KEY not in out + err + caplog.text
    for path in tmp_path.rglob("*"):
        assert FAKE_KEY not in path.read_text(), path


def test_unfinished_reply_is_explained(tmp_path):
    for client in (FakeClient(stop_reason="max_tokens"), FakeClient(stop_reason="refusal"), FakeClient(items=[])):
        with pytest.raises(briefing.BriefingError):
            briefing.generate(tmp_path, client)
    assert not list(tmp_path.iterdir())


def test_changing_one_number_is_caught_and_leaves_the_original(tables):
    original = {"model": "m", "created_at": "2026-12-28T00:00:00+00:00", "items": ITEMS}
    before = json.dumps(original)
    changed, what = briefing.change_one_number(original, tables)
    assert json.dumps(original) == before
    assert (what["before"], what["after"]) == (1587, 1746)
    assert briefing.verify(original, tables)["failed"] == 1 and briefing.verify(changed, tables)["failed"] == 2


# ---------- Claude Code ----------

def test_backend_depends_on_the_key(monkeypatch, cli):
    fake, client = cli(GOOD_REPLY), FakeClient()
    monkeypatch.setattr(anthropic, "Anthropic", lambda **k: client)
    assert briefing.ask_claude({}) == (ITEMS, "claude-sonnet-5-5")
    assert (len(fake.calls), len(client.calls)) == (1, 0)
    monkeypatch.setenv(briefing.KEY_NAME, FAKE_KEY)
    assert briefing.ask_claude({}) == (ITEMS, "claude-sonnet-5-5")
    assert (len(fake.calls), len(client.calls)) == (1, 1)
    monkeypatch.setenv(briefing.KEY_NAME, "  ")  # an empty secret is no key
    fake.replies.append(GOOD_REPLY)
    briefing.ask_claude({})
    assert (len(fake.calls), len(client.calls)) == (2, 1)


def test_cli_command_has_no_tools_and_reads_the_prompt_from_stdin(tables, cli):
    fake, payload = cli(GOOD_REPLY), briefing.build_input(tables)
    briefing.ask_cli(payload)
    command, options = fake.calls[0]
    assert command[command.index("--tools") + 1] == ""
    assert {"--print", "--strict-mcp-config", "--safe-mode", "--restricted", "--disable-slash-commands"} <= set(command)
    assert not [part for part in command if "allow" in part.lower() or "dangerous" in part or "mcp-config=" in part]
    assert command[command.index("--model") + 1] == "claude-sonnet-5-5"
    assert command[command.index("--output-format") + 1] == "json"
    assert json.dumps(payload, separators=(",", ":")) in options["input"] and briefing.SYSTEM in options["input"]
    assert "DB-04" not in " ".join(command)
    assert options["timeout"] == 180 and not options.get("shell")
    assert Path(options["cwd"]) != ROOT and ROOT not in Path(options["cwd"]).parents


def test_child_environment_has_no_key(monkeypatch, cli):
    fake = cli(GOOD_REPLY)
    for name in (briefing.KEY_NAME, "ANTHROPIC_AUTH_TOKEN", "CLAUDE_CODE_SESSION_ID", "CLAUDECODE"):
        monkeypatch.setenv(name, FAKE_KEY)
    briefing.ask_cli({})
    command, options = fake.calls[0]
    assert FAKE_KEY not in options["env"].values() and FAKE_KEY not in " ".join(command) + options["input"]
    assert options["env"]["PATH"] == os.environ["PATH"] and options["env"]["HOME"] == os.environ["HOME"]


@pytest.mark.parametrize("reply", [
    GOOD_REPLY, f"```json\n{GOOD_REPLY}\n```", f"```\n{GOOD_REPLY}\n```", f"Here it is:\n{GOOD_REPLY}\nDone."])
def test_fenced_replies_are_read(reply, cli):
    fake = cli(reply)
    assert briefing.ask_cli({})[0] == ITEMS and len(fake.calls) == 1


def broken(**change):
    return json.dumps({"items": [{**ITEMS[0], **change}]})


@pytest.mark.parametrize("bad", [
    "", "Sorry, I cannot.", GOOD_REPLY[:-30], "[]", "{}", '{"items": []}', '{"items": ["text"]}', broken(headline=None),
    broken(claims=None), broken(extra="x"), broken(claims=[{"text": "no value"}]),
    broken(claims=[claim("need", 1, "secrets")]), broken(claims=[claim("need", None)]), broken(claims=[claim("need", [1])]),
    broken(claims=[claim("need", 1, store_id=5)]),
])
def test_invalid_replies_are_retried_once(bad, cli, tmp_path):
    fake = cli(bad, GOOD_REPLY)
    assert briefing.ask_cli({})[0] == ITEMS and len(fake.calls) == 2
    fake = cli(bad, bad, GOOD_REPLY)
    with pytest.raises(briefing.BriefingError, match="could not be read"):
        briefing.generate(tmp_path)
    assert len(fake.calls) == 2 and not list(tmp_path.iterdir())


def test_timeout_is_explained_and_not_retried(cli, tmp_path):
    fake = cli(subprocess.TimeoutExpired(["claude"], 180, output=b"partial"))
    with pytest.raises(briefing.BriefingError, match="180 seconds"):
        briefing.generate(tmp_path)
    assert len(fake.calls) == 1 and not list(tmp_path.iterdir())


@pytest.mark.parametrize("result, message", [
    ({"result": "Not logged in · Please run /login", "api_error": "no_credential"}, "not available"),
    ({"result": "secret detail", "api_error_status": 401}, "not available"),
    ({"result": "You've hit your usage limit"}, "usage limit"),
    ({"result": "secret detail", "api_error_status": 500}, "returned an error"),
])
def test_cli_errors_are_explained_without_raw_text(result, message, cli):
    cli("", is_error=True, **result)
    with pytest.raises(briefing.BriefingError, match=message) as caught:
        briefing.ask_cli({})
    assert "secret" not in str(caught.value)


def test_finding_the_program(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    assert briefing.claude_path() is None and not briefing.can_generate()
    with pytest.raises(briefing.BriefingError, match="not available"):
        briefing.ask_claude({})
    for folder in (tmp_path / ".local" / "bin", tmp_path / "bin"):  # home folder first, then PATH wins
        folder.mkdir(parents=True)
        (folder / "claude").write_text("#!/bin/sh\n")
        (folder / "claude").chmod(0o755)
        assert briefing.claude_path() == str(folder / "claude") and briefing.can_generate()


def test_model_line(monkeypatch):
    demo = " via Claude Code (demo); production would call the Claude API with a company key"
    assert briefing.model_line("claude-sonnet-5-5") == "Claude Sonnet 5.5" + demo
    assert briefing.model_line("claude-haiku-5-20260101") == "Claude Haiku 5" + demo
    assert briefing.model_line("other") == "other" + demo
    monkeypatch.setenv(briefing.KEY_NAME, FAKE_KEY)
    assert briefing.model_line("claude-sonnet-5-5") == "Claude Sonnet 5.5 via the Claude API"


# ---------- numbers behind the cards ----------

def test_overview_numbers():
    radar = pd.DataFrame({
        "sku_id": ["A", "B", "C"], "channel": ["x", "y", "x"], "family": ["F", "F", "G"],
        "shortfall_revenue": [150.0, 30.0, 0.0], "shortfall_units": [10.0, 5.0, 0.0], "shortfall_value": [100.0, 20.0, 0.0], "actionable": [True, False, False],
        "first_short_week": pd.to_datetime(["2027-03-01", "2027-02-01", None])})
    accuracy = pd.DataFrame({"scope": "Overall", "model": ["Forecast", "Seasonal naive"], "wape": [0.1, 0.2]})
    risk = views.risk_rows(radar)
    assert risk.sku_id.tolist() == ["B", "A"]
    assert views.kpis(risk, accuracy) == {"pairs": 2, "units": 15, "value": 120, "revenue": 180, "too_late": 1, "wape": 0.1,
                                          "naive_wape": 0.2}
    assert views.risk_rows(radar, "F", "x").sku_id.tolist() == ["A"] and views.risk_rows(radar, "G").empty


def test_supply_numbers():
    allocated = pd.DataFrame({
        "sku_id": "A", "channel": ["x", "y"] * 2, "rule": ["fair share"] * 2 + ["margin first"] * 2,
        "allocated": [50, 50, 30, 70], "margin_earned": [50.0, 100, 30, 140]})
    result = views.compare_rules(allocated, "A")
    assert result["margin_gain"] == 20 and result["gain_share"] == pytest.approx(20 / 150)
    assert result["winners"].to_dict() == {"y": 20} and result["losers"].to_dict() == {"x": 20}
    assert views.compare_rules(allocated.assign(rule="full need"), "A") is None

    weeks = pd.date_range("2027-01-04", periods=5, freq="W-MON")
    weekly = pd.DataFrame({"week_start": weeks, "po_receipts": [0, 5, 0, 7, 0], "allocation_receipts": [0, 0, 0, 1, 0]})
    assert views.next_delivery(weekly, weeks[1]) == (weeks[3], 8) and views.next_delivery(weekly, weeks[3]) is None
    assert views.week_spans([weeks[0], weeks[1], weeks[3]]) == [(weeks[0], weeks[1]), (weeks[3], weeks[3])]


def test_event_rows_and_overstock_rows():
    lift = pd.read_parquet(ROOT / "outputs" / "lift.parquet")
    assert (views.event_rows(lift, "DB-04", "keter.com").dip == 0).all()
    assert (views.event_rows(lift, "DB-04", "Home Depot").dip > 0).all()
    rows = views.overstock_rows(pd.read_parquet(ROOT / "outputs" / "radar.parquet"))
    assert rows.kind.tolist() == ["Projected", "Projected", "Scenario only"]
    assert rows.units.round().tolist() == [343, 2364, 523]


def test_fair_share_projection_matches_the_saved_radar():
    from pipeline import allocation
    out = ROOT / "outputs"
    tables = {n: pd.read_parquet(out / f"{n}.parquet") for n in ("forecast", "lift", "allocation", "radar")}
    tables["sales"] = pd.read_csv(ROOT / "data" / "sales_weekly.csv", parse_dates=["week_start"])
    fair, _ = views.project(tables, allocation.load_supply(), allocation.FAIR)
    pd.testing.assert_frame_equal(fair, tables["radar"])


def test_risk_coverage():
    table = briefing.load_tables()["radar"]
    saved = json.loads((ROOT / "outputs" / "briefing.json").read_text())
    result = views.risk_coverage(saved["items"], table)
    radar_pairs = {(c["sku_id"], c["channel"]) for i in saved["items"] for c in i["claims"] if c["table"] == "radar"}
    for kind, rows in (("stockouts", table[table.shortfall_units > 0]), ("overstock", table[table.overstock])):
        pairs, part = set(zip(rows.sku_id, rows.channel)), result[kind]
        assert (part["covered"], part["total"]) == (len(pairs & radar_pairs), len(pairs))
        assert set(zip(part["missing"].sku_id, part["missing"].channel)) == pairs - radar_pairs
    assert [p["total"] for p in result.values()] == [6, 2]

    def covered(*claims):
        return [p["covered"] for p in views.risk_coverage([{"claims": list(claims)}], table).values()]
    assert covered() == [0, 0]
    assert covered(claim("shortfall_units", 1), claim("lead_time_weeks", 7)) == [1, 0]  # one pair counts once
    assert covered(claim("excess_units", 1, sku_id="SH-02", channel="Lowe's")) == [0, 1]
    assert covered(claim("shortfall_units", 1, channel="Walmart")) == [0, 0]  # right product, wrong channel
    assert covered(claim("need", 1, "allocation")) == [0, 0]  # the split is not the stockout


def test_overstock_totals_leave_out_the_scenario():
    table = briefing.load_tables()["radar"]
    total = views.overstock_kpis(views.overstock_rows(table))
    assert total["pairs"] == 2 and round(total["units"]) == 2707 and round(total["value"]) == 159484


# ---------- pages ----------

@pytest.fixture
def saved_dir(tmp_path, monkeypatch):
    """Send the app's briefing files to a temporary folder."""
    load, generate = briefing.load_saved, briefing.generate
    monkeypatch.setattr(briefing, "load_saved", lambda _: load(tmp_path))
    monkeypatch.setattr(briefing, "generate", lambda _: generate(tmp_path, FakeClient()))
    return tmp_path


def open_page(page="Overview"):
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    app.session_state["page"] = page
    return check(app.run())


def check(app):
    assert not app.exception, [e.message for e in app.exception]
    return app


def on_screen(app):
    return "\n".join(str(getattr(e, "value", "")) + str(getattr(e, "body", "")) for e in app.main) + "\n".join(
        h.proto.body for h in app.get("html"))


def metrics(app):
    return {m.label: m.value for m in app.metric}


def big_numbers(app):
    """The large figures on the Overview: five panels, then four health cards."""
    return [n for h in app.get("html") for n in re.findall(r'<div class="big">([^<]+)', h.proto.body)]


@pytest.mark.parametrize("page", PAGES)
def test_page_renders_without_claude(page, saved_dir, monkeypatch):
    monkeypatch.setattr(briefing, "claude_path", lambda: None)
    app = open_page(page)
    assert app.title[0].value == page and FOOTER in on_screen(app)
    if page == "AI briefing":
        assert app.warning[0].value == briefing.CLI_UNAVAILABLE and app.button(key="generate").disabled


def test_overview_cards_filters_and_opening_a_product(saved_dir):
    app = open_page()
    assert big_numbers(app) == ["1", "5", "8", "6", "$159,484", "97.9%", "$275,075", "96%", "16.5%"]
    text = on_screen(app)
    for part in ("4,327 units short", "$205,018 at unit cost", "Proxy for OTIF and in-stock", "2,707 units at season end"):
        assert part in text, part
    check(app.selectbox(key="channel_filter").set_value("Amazon").run())
    assert big_numbers(app)[:5] == ["1", "1", "0", "1", "$0"]
    check(app.selectbox(key="risk_choice").set_value(("DB-02", "Amazon")).run())
    check(app.button(key="go_supply").click().run())
    assert app.title[0].value == PAGES[2]
    assert (app.selectbox(key="supply_sku").value, app.selectbox(key="supply_channel").value) == ("DB-02", "Amazon")
    check(app.sidebar.radio(key="page").set_value(PAGES[1]).run())
    assert (app.selectbox(key="demand_sku").value, app.selectbox(key="demand_channel").value) == ("DB-02", "Amazon")


def test_overview_filter_with_no_risk(saved_dir):
    app = open_page()
    check(app.selectbox(key="family_filter").set_value("Sheds").run())
    check(app.selectbox(key="channel_filter").set_value("Amazon").run())
    told = " ".join(i.value for i in app.info)
    assert "No product runs out" in told and "too much stock" in told and "Nothing to do" in told
    check(app.selectbox(key="channel_filter").set_value("Lowe's").run())  # overstock still shows without a stockout
    check(app.selectbox(key="family_filter").set_value("Sheds").run())
    assert big_numbers(app)[4] == "$109,844"


def test_overview_overstock_list(saved_dir):
    table = next(t.value for t in open_page().dataframe if "Why" in t.value)
    assert table["Type"].tolist() == ["Projected", "Projected", "Scenario only"]
    assert table["Product"].str[:5].tolist() == ["SH-02", "SB-03", "DB-04"]
    assert table["Channel"].tolist() == ["Lowe's", "Home Depot", "Home Depot"]
    assert table["Excess (units)"].tolist() == [343, 2364, 523]
    assert table["Excess value"].tolist() == [109844, 49640, 40816]
    assert table["Why"].tolist()[:2] == ["Oversized purchase order already placed"] * 2


@pytest.mark.parametrize("row, sku, channel", [(0, "SH-02", "Lowe's"), (1, "SB-03", "Home Depot"),
                                              (2, "DB-04", "Home Depot")])
def test_clicking_an_overstock_row_opens_supply(row, sku, channel, saved_dir, monkeypatch):
    import streamlit as st
    real, clicks = st.dataframe, {}

    def spy(*args, **options):  # AppTest cannot click a table row, so keep the app's own click handler
        clicks[options.get("key")] = options.get("on_select")
        return real(*args, **options)
    monkeypatch.setattr(st, "dataframe", spy)
    open_page()
    state = SimpleNamespace(overstock_table={"selection": {"rows": [row]}})
    handler = clicks["overstock_table"]
    monkeypatch.setitem(handler.__globals__, "state", state)
    handler()
    assert (state.sku, state.channel, state.page) == (sku, channel, PAGES[2])
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    for name in ("sku", "channel", "page"):
        app.session_state[name] = getattr(state, name)
    check(app.run())
    assert (app.selectbox(key="supply_sku").value, app.selectbox(key="supply_channel").value) == (sku, channel)


def test_channel_picker_sits_in_step_2(saved_dir):
    app = open_page(PAGES[2])
    order = [e.value if e.type == "subheader" else e.label for e in app.main if e.type in ("subheader", "selectbox")]
    step = [next(i for i, t in enumerate(order) if t.startswith(f"Step {n}")) for n in (1, 2, 3)]
    assert order.index("Product") < step[0] and step[1] < order.index("Channel") < step[2]
    before = app.dataframe[0].value
    check(app.selectbox(key="supply_channel").set_value("Amazon").run())
    assert app.dataframe[0].value.equals(before)  # Step 1 covers every channel
    assert "at Amazon" in on_screen(app)


@pytest.mark.parametrize("page, prefix", [(PAGES[1], "demand"), (PAGES[2], "supply")])
def test_every_product_and_a_channel_change_render(page, prefix, saved_dir):
    app = open_page(page)
    assert (app.selectbox(key=f"{prefix}_sku").value, app.selectbox(key=f"{prefix}_channel").value) == (
        "DB-04", "Home Depot")
    for sku in ("DB-01", "SH-02", "SB-01", "PF-04"):  # not sold everywhere, overstocked, too late, slow mover
        check(app.selectbox(key=f"{prefix}_sku").set_value(sku).run())
        last = app.selectbox(key=f"{prefix}_channel").options[-1]
        check(app.selectbox(key=f"{prefix}_channel").set_value(last).run())
        assert app.selectbox(key=f"{prefix}_channel").value == last


def test_supply_card_and_rule_switch(saved_dir):
    app = open_page(PAGES[2])
    text = on_screen(app)
    for part in ("May 24, 2027", "Apr 5, 2027", "1,587 units", "Jun 14, 2027, 2,496 units", "7 weeks"):
        assert part in text, part
    app.session_state["rule_choice"] = "Margin first"
    assert "May 17, 2027" in on_screen(check(app.run()))


@pytest.mark.parametrize("installed", [False, True])  # True: installed but not signed in
def test_saved_briefing_shows_when_claude_is_unavailable(installed, saved_dir, monkeypatch, cli):
    briefing.generate(saved_dir)  # the fixture's stand-in writes one
    if installed:
        cli("Not logged in · Please run /login", is_error=True)
        monkeypatch.setattr(briefing, "generate", lambda _: briefing.ask_cli({}))
    else:
        monkeypatch.setattr(briefing, "claude_path", lambda: None)
    app = open_page(PAGES[3])
    if installed:
        check(app.button(key="generate").click().run())
    assert [m.value for m in (app.error if installed else app.warning[:1])] == [briefing.CLI_UNAVAILABLE]
    assert metrics(app)["Claims verified"] == "3" and ITEMS[0]["headline"] in [h.value for h in app.subheader]
    assert "Claude Sonnet 5.5 via Claude Code (demo)" in on_screen(app)


def test_briefing_chips_and_coverage(saved_dir):
    items = [{**ITEMS[0], "claims": [claim("first_short_week", "2027-05-24", text="from May 24, 2027"),
                                     claim("shortfall_units", 1587, text="short"),
                                     claim("shortfall_units", 1587, text="1,587 units")]}]
    (saved_dir / "briefing.json").write_text(json.dumps(
        {"model": briefing.MODEL, "created_at": "2026-12-28T00:00:00+00:00", "items": items}))
    app = open_page(PAGES[3])
    text = "".join(h.proto.body for h in app.get("html"))
    assert text.count("&#10003;") == 2  # the repeated value shows once
    assert "&#10003; May 24, 2027</span>" in text and "&#10003; 1,587 units</span>" in text
    assert metrics(app)["Claims verified"] == "3" and metrics(app)["Risks covered"] == "1 of 8"
    assert app.metric[3].delta == "1 of 6 stockouts, 0 of 2 overstock"
    missing = app.warning[0].value
    assert missing.startswith("**Not in the briefing, see Overview**") and missing.count("\n- ") == 7
    assert "Resin Adirondack Chair at keter.com: 254 units short (\\$10,415) from Apr 12, 2027" in missing
    assert "Resin Garden Shed, 6 x 5 ft at Lowe's: 343 excess units (\\$109,844) at season end" in missing
    assert "150 gal" not in missing


def test_generate_and_test_switch_never_change_the_saved_briefing(saved_dir, monkeypatch):
    real = ROOT / "outputs" / "briefing.json"
    before = real.read_bytes() if real.exists() else None
    monkeypatch.setattr(briefing, "claude_path", lambda: "claude")
    app = open_page(PAGES[3])
    check(app.button(key="generate").click().run())
    files = {p.name: p.read_bytes() for p in saved_dir.iterdir()}
    assert set(files) == {"briefing.json", "briefing_failures.jsonl"}
    shown = metrics(app)
    assert (shown["Claims verified"], shown["Claims corrected"]) == ("3", "1")
    assert briefing.model_line(briefing.MODEL) in on_screen(app)
    assert "correct value 13.7%" in on_screen(app)

    check(app.toggle(key="test_switch").set_value(True).run())
    shown = metrics(app)
    assert (shown["Claims verified"], shown["Claims corrected"]) == ("2", "2")
    assert "says 1,746 units, correct value 1,587 units" in on_screen(app)
    assert {p.name: p.read_bytes() for p in saved_dir.iterdir()} == files
    check(app.toggle(key="test_switch").set_value(False).run())
    assert metrics(app)["Claims corrected"] == "1"
    assert (real.read_bytes() if real.exists() else None) == before
