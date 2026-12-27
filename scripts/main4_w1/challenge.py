"""Offline diagnostics on real deliveries, without preference, raters or fictitious responses."""

from scripts.main4 import alignment as a
from scripts.main4_e2a import writing_outcome as meter
from scripts.main4_redesign.judgment import span
from scripts.main4_w1 import registry as g
from scripts.main4_w1 import results, wire
from scripts.main4_w1.registry import require


def candidate(t, region_bounds):
    """Find a possible unique excerpt overlapping a patch or adjacent to its zero-width boundary."""
    lo, hi = region_bounds
    for radius in (6, 12, 20, 40, 70, 85):
        first = max(t.rfind("\n\n", 0, lo) + 2 if "\n\n" in t[:lo] else 0, lo - radius)
        end = t.find("\n\n", lo)
        last = min(len(t) if end < 0 else end, lo + radius)
        quote = t[first:last].strip()
        region = span(t, quote, 180)
        if (
            region
            and "\n\n" not in quote
            and max(0, region[0] - hi, lo - region[1]) <= 48
            and (lo == hi or a.overlap(region, region_bounds))
        ):
            return region
    return None


def alternate(t, region_bounds):
    """Also look on both sides of breaks. Return whether a usable nearby quote can overlap."""
    lo, hi = region_bounds
    first = max(0, lo - 40)
    last = min(len(t), hi + 40)
    spans = [
        (m.start(), m.end()) for m in a.TOKEN.finditer(t) if m.start() >= first and m.end() <= last
    ]
    found = False
    for i, (left, _) in enumerate(spans):
        for _, right in spans[i : i + 8]:
            quote = t[left:right]
            if "\n\n" in quote or not span(t, quote, 180):
                continue
            found = True
            if a.overlap((left, right), region_bounds):
                return 2
    return int(found)


def availability(x, y):
    chunks = a.atoms(x, y)
    witnesses = nearby = 0
    for p in chunks:
        before, after = candidate(x, p.old), candidate(y, p.new)
        if before and after and (a.overlap(before, p.old) or a.overlap(after, p.new)):
            witnesses += 1
            nearby += 1
        else:
            u, v = alternate(x, p.old), alternate(y, p.new)
            nearby += int(bool(u and v and max(u, v) == 2))
    return {
        "atoms": len(chunks),
        "centered_witnesses": witnesses,
        "locatable_atoms_lower_bound": nearby,
        "symmetric_alignment": [(c.old, c.new) for c in chunks]
        == [(c.new, c.old) for c in a.atoms(y, x)],
    }


def audit_pairs(log):
    collected = []
    for w in log.reg.works.values():
        _, _, t, _ = results.verified_inbox(log, w)
        rows = {}
        for left, right in meter.EDGES:
            if t[left] == t[right]:
                continue
            q = g.digest(sorted([t[left], t[right]]))
            if q not in rows:
                rows[q] = {
                    "work": w.name,
                    "edge_names": [],
                    "digest": q,
                    **availability(t[left], t[right]),
                }
            rows[q]["edge_names"].append(left + "/" + right)
        collected.extend(rows.values())
    return {
        "pairs": collected,
        "count": len(collected),
        "with_witness": sum(p["locatable_atoms_lower_bound"] > 0 for p in collected),
        "with_different_reverse_diff": sum(not p["symmetric_alignment"] for p in collected),
        "votes": 0,
    }


def warning_exercise(audit):
    """Use public notices only. Contrast the old Trace policy, never repeat a launch."""
    rows = []
    for row in audit["rows"]:
        (item,) = row["notices"]
        require(
            item["target"] == "matching"
            and item["phase"] == "acknowledged"
            and item["diagnostic"] == wire.NOTICE
            and item["bytes"] == len(wire.NOTICE.encode()),
            "Unexpected live notice",
        )
        dummy = wire.Trace("sim", {"prompt": "bound", "schema": {}})
        payload = {"threadId": "sim", "message": item["diagnostic"]}
        try:
            dummy.update("warning", payload)
        except wire.r.Failure as e:
            require(str(e) == "event_warning", "Different legacy failure")
        else:
            raise ValueError("Old policy did not stop")
        timeline = wire.Timeline()
        timeline.tid = "sim"
        timeline.verified = True
        timeline.phase = item["phase"]
        timeline.on_event("warning", payload)
        require(timeline.notices[0]["decision"] == "expected_disabled_helper", "Different replay")
        rows.append(
            {
                "attempt": row["attempt"],
                "as_single_notice_in_old_trace": "event_warning",
                "recorded_single_notice_decision": item["decision"],
                "complete_reply": True,
            }
        )
    return {
        "mechanical_counterfactual": rows,
        "earlier_cause": "unknown",
        "first_legacy_stop_if_same_notice": 1,
        "extra_external_attempts": 0,
    }


def run(log, audit, verify=True):
    data = {"location": audit_pairs(log), "notices": warning_exercise(audit)}
    g.matches("analysis/challenge.json", data, verify)
    return data
