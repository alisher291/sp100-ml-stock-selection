import csv
import hashlib
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "input"
OUT = ROOT / "output"
EARLIEST, ANCHOR, LAST = 2010, 2016, 2025
ABBV_SOURCE = "https://press.spglobal.com/2012-12-20-AbbVie-Set-to-Join-S-P-100-500-Federated-Investors-Set-to-Join-S-P-MidCap-400-ITT-Educational-Services-Procera-Networks-to-Join-S-P-SmallCap-600"
DOW_SOURCE = "https://press.spglobal.com/2017-08-24-Charter-Communications-Set-to-Join-S-P-100-Quintiles-IMS-Holdings-and-SBA-Communications-to-Join-S-P-500"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(name, rows, fields=None):
    if fields is None:
        if not rows:
            raise ValueError(f"Explicit columns required for empty {name}")
        fields = list(rows[0])
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def cutoff(year):
    return f"{year}-01-01T00:00:00-05:00"


def forward(state, events, year, mode, strict=True):
    state = set(state)
    issues = []
    grouped = defaultdict(list)
    for event in events:
        grouped[event["membership_date"]].append(event)
    for date in sorted(grouped):
        group = grouped[date]
        joins = [e["Constituent RIC"] for e in group if e["Change"] == "Joiner"]
        leaves = [e["Constituent RIC"] for e in group if e["Change"] == "Leaver"]
        if len(set(joins)) != len(joins) or len(set(leaves)) != len(leaves):
            raise ValueError(f"Duplicate same-day operation on {date}")
        if set(joins) & set(leaves):
            raise ValueError(f"Both join and leave on same day: {date}")
        for ric, kind in [(r, "LEAVE_ABSENT") for r in leaves if r not in state] + [(r, "JOIN_EXISTING") for r in joins if r in state]:
            issues.append({"mode": mode, "year": year, "date": date, "ric": ric, "issue": kind})
        if strict and issues:
            raise ValueError(f"Invalid event replay: {issues}")
        state = (state - set(leaves)) | set(joins)
    return state, issues


def backward(state, events):
    inverted = []
    grouped = defaultdict(list)
    for event in events:
        grouped[event["membership_date"]].append(event)
    for n, date in enumerate(sorted(grouped, reverse=True)):
        for event in grouped[date]:
            reverse = dict(event)
            reverse["membership_date"] = f"REVERSE_{n:04d}"
            reverse["Change"] = "Leaver" if event["Change"] == "Joiner" else "Joiner"
            inverted.append(reverse)
    return forward(state, inverted, "reverse", "corrected", strict=True)[0]


def interval(events, year):
    return [e for e in events if f"{year}-01-01" <= e["membership_date"] < f"{year+1}-01-01"]


def main():
    OUT.mkdir(exist_ok=True)
    snapshots = {}
    raw_counts = {}
    for year in range(EARLIEST, LAST + 1):
        rows = read_csv(INPUT / "snapshots" / f"{year}-01-01.csv")
        valid = [r for r in rows if r["Constituent RIC"].strip()]
        rics = [r["Constituent RIC"].strip() for r in valid]
        if len(set(rics)) != len(rics):
            raise ValueError(f"Duplicate snapshot RICs in {year}")
        if any(r["Instrument"] != ".OEXA" for r in rows):
            raise ValueError(f"Unexpected index in {year}")
        snapshots[year] = {r["Constituent RIC"].strip(): r for r in valid}
        raw_counts[year] = {"raw_rows": len(rows), "valid_rics": len(valid)}
    if any(snapshots[y] for y in range(EARLIEST, ANCHOR)):
        raise ValueError("This reconstruction expects missing direct pre-2016 snapshots")
    if not all(len(snapshots[y]) >= 100 for y in range(ANCHOR, LAST + 1)):
        raise ValueError("Missing or incomplete later anchor")

    raw_events = read_csv(INPUT / "index_changes.csv")
    tuples = [tuple(e.items()) for e in raw_events]
    if len(set(tuples)) != len(tuples):
        raise ValueError("Duplicate raw event records")
    for event in raw_events:
        datetime.strptime(event["Date"], "%Y-%m-%d")
        if event["Change"] not in {"Joiner", "Leaver"} or not event["Constituent RIC"].strip():
            raise ValueError(f"Invalid event {event}")
        if event["Instrument"] != ".OEXA":
            raise ValueError("Unexpected event index")

    plain_events = [dict(e, membership_date=e["Date"]) for e in raw_events]
    issues, comparisons = [], []
    for year in range(ANCHOR, LAST):
        observed, errors = forward(snapshots[year], interval(plain_events, year), year, "RAW", strict=False)
        target = set(snapshots[year+1])
        issues.extend(errors)
        comparisons.append({"mode": "RAW", "from_year": year, "to_year": year+1,
            "endpoint_match": int(observed == target), "invalid_operations": len(errors),
            "only_in_replay": ";".join(sorted(observed-target)), "only_in_snapshot": ";".join(sorted(target-observed)),
            "scope": "EXPORTED_LSEG_SNAPSHOTS_VS_EXPORTED_LSEG_JOURNAL"})

    normalized = {year: dict(rows) for year, rows in snapshots.items()}
    overrides = []
    for year in (2016, 2017):
        row = normalized[year].pop("DD.N")
        if row["Constituent Name"] != "DOW CHEMICAL ORD" or "DOW.N^I17" in normalized[year]:
            raise ValueError("Dow provisional normalization precondition failed")
        normalized[year]["DOW.N^I17"] = row
        overrides.append({"kind": "SNAPSHOT_RIC_PROVISIONAL", "year": year, "original_date": f"{year}-01-01",
            "original_ric": "DD.N", "replacement_ric": "DOW.N^I17", "membership_date": "",
            "announcement_date": "2017-08-24", "source_url": DOW_SOURCE,
            "basis": "Raw name DOW CHEMICAL ORD plus 2017 merger journal and S&P announcement; RIC alias is an inference requiring identity confirmation"})

    corrected_events = []
    boundary_count = 0
    for number, event in enumerate(raw_events, 1):
        corrected = dict(event, raw_row=number, membership_date=event["Date"], membership_timing="LSEG_DATE_TIME_UNSPECIFIED", override_source="")
        if event["Date"] == "2013-01-02" and (event["Change"], event["Constituent RIC"]) in {("Joiner", "ABBV.N"), ("Leaver", "DELL.OQ^J13")}:
            corrected.update(membership_date="2012-12-31", membership_timing="AFTER_CLOSE", override_source=ABBV_SOURCE)
            boundary_count += 1
            overrides.append({"kind": "YEAR_BOUNDARY_DATE", "year": 2013, "original_date": event["Date"],
                "original_ric": event["Constituent RIC"], "replacement_ric": event["Constituent RIC"],
                "membership_date": "2012-12-31", "announcement_date": "2012-12-20", "source_url": ABBV_SOURCE,
                "basis": "S&P announcement specifies replacement after close 31 December; included at New York midnight 1 January"})
        corrected_events.append(corrected)
    if boundary_count != 2:
        raise ValueError("Expected exactly two AbbVie/Dell boundary records")

    for year in range(ANCHOR, LAST):
        observed, errors = forward(normalized[year], interval(corrected_events, year), year, "CORRECTED", strict=True)
        target = set(normalized[year+1])
        comparisons.append({"mode": "CORRECTED", "from_year": year, "to_year": year+1,
            "endpoint_match": int(observed == target), "invalid_operations": len(errors),
            "only_in_replay": ";".join(sorted(observed-target)), "only_in_snapshot": ";".join(sorted(target-observed)),
            "scope": "EXPORTED_LSEG_SNAPSHOTS_VS_EXPORTED_LSEG_JOURNAL_WITH_EXPLICIT_OVERRIDES"})
        if observed != target:
            raise ValueError(f"Corrected forward mismatch in {year}")

    annual = {y: set(normalized[y]) for y in range(ANCHOR, LAST + 1)}
    for year in range(ANCHOR-1, EARLIEST-1, -1):
        annual[year] = backward(annual[year+1], interval(corrected_events, year))
    for year in range(EARLIEST, LAST):
        replay, _ = forward(annual[year], interval(corrected_events, year), year, "ROUNDTRIP", strict=True)
        if replay != annual[year+1]:
            raise ValueError(f"Roundtrip mismatch for {year}")
    if "ABBV.N" not in annual[2013] or "DELL.OQ^J13" in annual[2013]:
        raise ValueError("Failed year-boundary correction")
    if "DOW.N^I17" not in annual[2017] or "DD.N" not in annual[2018]:
        raise ValueError("Failed Dow lineage separation")

    names = defaultdict(list)
    for year, rows in normalized.items():
        for ric, row in rows.items():
            names[ric].append((f"SNAPSHOT_{year}-01-01", row["Constituent Name"], row["Constituent RIC"]))
    for e in raw_events:
        names[e["Constituent RIC"]].append((f"JOURNAL_{e['Date']}", e["Constituent Name"], e["Constituent RIC"]))

    critical = {
        "DOW.N^I17": "Old Dow Chemical, distinct from 2019 Dow; inferred normalization of raw DD.N early snapshots",
        "DD.N^I17": "Old E. I. du Pont, distinct from DowDuPont and current DuPont",
        "DD.N": "Provider locator spans DowDuPont and later DuPont; merger, spin-offs and historical prices require review",
        "DOW.N": "2019 Dow spin-off, distinct from old DOW.N^I17",
        "DELL.OQ^J13": "Old Dell taken private in 2013; distinct from current Dell Technologies",
        "DELL.N": "Current Dell Technologies; transient 2016 journal constituent",
        "HWM.N": "Journal's 2012 removal label Howmet corresponds provisionally to historical Alcoa AA; reorganizations require review",
        "HSH.N^H14": "Journal's 2011 removal label Hillshire corresponds provisionally to historical Sara Lee SLE",
        "BKR.OQ": "Journal's 2013 removal label Baker Hughes corresponds provisionally to historical BHI; later merger requires review",
        "HNZ.N^F13": "Historical Heinz removed in 2013; provider now labels Kraft Heinz Food; distinguish from KHC",
        "TFCFA.OQ^C19": "Historical News Corp/Fox Class A lineage; distinguish old and new Fox securities",
        "TFCF.OQ^C19": "Historical Fox second share class; distinguish old and new Fox securities",
        "RTX.N": "Historical United Technologies versus later RTX; spin-offs and merger require review",
        "APA.OQ": "Historical Apache versus holding-company reorganization",
        "AGN.N^E20": "Actavis/Allergan corporate lineage; not old acquired Allergan equity",
        "WBA.OQ^H25": "Historical Walgreens WAG/WBA and 2025 delisting; verify prices and terminal consideration",
        "GOOGL.OQ": "Class A formerly GOOG; separate from Class C GOOG.OQ added in 2014",
        "GOOG.OQ": "Class C added in 2014; must not substitute pre-split Class A history",
        "META.OQ": "Historical ticker FB; verify locator history",
        "BKNG.OQ": "Historical ticker PCLN; verify locator history",
        "BNY.N": "Historical ticker BK; verify locator history",
    }
    candidates = []
    for year in sorted(annual):
        for ric in sorted(annual[year]):
            if year >= ANCHOR:
                row = normalized[year][ric]
                name = row["Constituent Name"]
                origin_ric = row["Constituent RIC"]
                name_source = f"SNAPSHOT_{year}-01-01"
            else:
                name_source, name, origin_ric = names[ric][0]
            candidates.append({"year": year, "index_ric": ".OEXA", "year_cutoff_new_york": cutoff(year),
                "ric_candidate": ric, "source_locator_raw": origin_ric,
                "provider_label": name, "provider_label_source": name_source,
                "derivation": "REVERSE_JOURNAL_FROM_2016_ANCHOR" if year < ANCHOR else "DIRECT_SNAPSHOT_WITH_SCOPED_OVERRIDES",
                "identity_status": "PENDING", "priority_identity_issue": critical.get(ric, ""),
                "membership_status": "CANDIDATE_NOT_CERTIFIED", "backtest_ready": "NO"})
    write_csv("annual_membership_candidate_lseg.csv", candidates)

    checks = []
    alias = {"SLE": "HSH.N^H14", "AA": "HWM.N", "BHI": "BKR.OQ", "FB": "META.OQ", "PCLN": "BKNG.OQ", "DELL": "DELL.OQ^J13"}
    all_locators = set(names)
    for check in read_csv(ROOT / "primary_checks_spec.csv"):
        symbol = check["historical_symbol"]
        matches = [r for r in all_locators if r.split(".")[0] == symbol]
        ric = alias.get(symbol)
        if ric is None:
            if len(matches) != 1:
                raise ValueError(f"Ambiguous primary-check locator for {symbol}: {matches}")
            ric = matches[0]
        year = int(check["snapshot_year"])
        present = ric in annual[year]
        expected = bool(int(check["expected_in_universe"]))
        checks.append({"year": year, "historical_symbol_in_announcement": symbol, "ric_candidate": ric,
            "crosswalk_status": "PROVISIONAL_LINEAGE_ALIAS" if symbol in alias else "SYMBOL_PREFIX_MATCH_NOT_IDENTITY_PROOF",
            "expected_present": int(expected), "candidate_present": int(present), "result": "MATCH" if present == expected else "MISMATCH",
            "announcement_date": check["announcement_date"], "effective_date": check["change_date"],
            "effective_timing": check["change_timing"], "source_url": check["primary_source_url"],
            "scope": "SELECTED_PUBLISHED_EVENTS_ONLY_NOT_FULL_HISTORY_CERTIFICATION"})
    write_csv("selected_primary_checks.csv", checks)
    if any(c["result"] != "MATCH" for c in checks):
        raise ValueError("Selected published event mismatch")

    annual_union = set().union(*annual.values())
    raw_union = {r for s in snapshots.values() for r in s} | {e["Constituent RIC"] for e in raw_events}
    identity_requests = []
    for ric in sorted(raw_union | annual_union):
        years = sorted(y for y in annual if ric in annual[y])
        identity_requests.append({"ric": ric, "in_annual_candidate": int(bool(years)),
            "annual_years": ";".join(map(str, years)), "in_original_export": int(ric in raw_union),
            "priority_issue": critical.get(ric, ""), "identity_status": "PENDING"})
    write_csv("identity_requests.csv", identity_requests)
    name_rows = [{"ric_candidate": r, "provider_label_source": src, "provider_label": label, "raw_locator": original}
                 for r in sorted(names) for src, label, original in names[r]]
    write_csv("provider_label_history.csv", name_rows)
    write_csv("event_journal_with_overrides.csv", corrected_events)
    write_csv("explicit_overrides.csv", overrides)
    write_csv("snapshot_replay_checks.csv", comparisons)
    write_csv("raw_replay_issues.csv", issues, ["mode", "year", "date", "ric", "issue"])
    summary_rows = [{"year": y, **raw_counts[y], "candidate_securities": len(annual[y]),
        "derivation": "RECONSTRUCTED" if y < ANCHOR else "DIRECT_WITH_OVERRIDES",
        "full_independent_membership_validation": "PENDING", "security_identity_validation": "PENDING",
        "price_and_terminal_event_validation": "NOT_STARTED", "backtest_ready": "NO"} for y in sorted(annual)]
    write_csv("annual_audit_summary.csv", summary_rows)
    sha_rows = [{"path": str(p.relative_to(ROOT)), "bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                for p in sorted(INPUT.rglob("*")) if p.is_file()]
    write_csv("raw_input_sha256.csv", sha_rows)
    summary = {
        "raw_event_rows": len(raw_events), "raw_duplicate_event_rows": 0,
        "raw_annual_replays_with_matching_endpoints": sum(c["endpoint_match"] for c in comparisons if c["mode"] == "RAW"),
        "raw_invalid_operations": len(issues), "explicit_override_records": len(overrides),
        "corrected_strict_annual_replays_passed": 9, "strict_annual_roundtrips_passed": 15,
        "selected_primary_checks": len(checks), "selected_primary_mismatches": 0,
        "annual_candidate_rows": len(candidates), "distinct_annual_candidate_locators": len(annual_union),
        "distinct_raw_locators_snapshots_plus_events": len(raw_union), "identity_request_locators": len(identity_requests),
        "cutoff_convention": "00:00 America/New_York on January 1; membership effective before cutoff, not events merely announced for later dates",
        "status": "CANDIDATE_NOT_CERTIFIED_NOT_BACKTEST_READY",
        "limits": ["Later snapshot/journal agreement is internal consistency, not independent certification",
            "Earlier lists depend on completeness of exported journal and 2016 anchor",
            "Historical identifiers, price histories, corporate actions and terminal proceeds are not yet verified",
            "Export timestamp is not observation, announcement or historical known-on timestamp",
            "Provider labels and RIC strings can reflect later renames and reorganizations",
            "Temporary within-year index members remain in the event log; annual-frozen universe does not select them unless present at year cutoff"]}
    (OUT / "audit_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("Annual counts:", {y: len(annual[y]) for y in sorted(annual)})


if __name__ == "__main__":
    main()
