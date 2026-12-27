"""Future W1 instruments. Pure authoring templates and local scoring. No live transport."""

import re
from dataclasses import dataclass

from scripts.main4 import alignment, forms, operations
from scripts.main4_e2a.common import (
    HERE,
    ROOT,
    digest,
    encode,
    local,
    require,
    sha,
    size,
    strict,
)
from scripts.main4_e2a.report import artifact
from scripts.main4_redesign import codec, opportunity

PIN = "abddd596362caf222761c8044b811d95a8e0b110e6b472fa5053b3390bbe7cac"
ORDER = (("radio", "CD"), ("salt", "DC"), ("glass", "CD"), ("table", "DC"))
EDGES = ("C/A", "D/A", "B/A", "C/D", "C/B", "D/B")
FORM = forms.obj(ticket=forms.TXT, paragraph=forms.TXT, text=forms.TXT)
INSTRUCTION = (
    "Edit one passage of fiction for a discerning reader. Read all preceding prose and the whole draft. "
    "Preserve the narrator's voice and distance, all events, roles, motives, uncertainty, numbers, timing, "
    "causes, deliberate repetition, quoted speech verbatim and all locked wording. Invent nothing. "
    "Choose the one change with the strongest reading benefit, if any. No preference for shorter text. "
    "The focus code 000 means choose any ONE original draft paragraph. Otherwise only the numbered paragraph "
    "may be revised. A suggestion of focus does not imply that a change is needed. "
    "Return the given ticket, the three-digit paragraph code and the entire replacement in text. "
    "New paragraph breaks inside that replacement are allowed. For KEEP use paragraph 000 and empty text. "
    "No commentary. Keep the text within 1600 UTF-8 bytes and the whole JSON within 2048 UTF-8 bytes."
)
QUOTES = re.compile(r'“[^”]*”|"[^"]*"')


@dataclass(frozen=True)
class Work:
    name: str
    context: str
    draft: str
    focus: int
    active: str
    intent: dict

    @property
    def paragraphs(self):
        return self.draft.split("\n\n")

    @property
    def mark(self):
        return f"{self.focus:03}"

    @property
    def key(self):
        return digest([self.context, self.draft, self.intent["lock"]])


def works():
    manifest = local(HERE, "state/W1-materials.sha256").read_bytes()
    require(sha(manifest) == PIN, "Changed fiction collection")
    bindings = {line[66:]: line[:64] for line in manifest.decode().splitlines()}

    def material(name):
        path = local(HERE, "writing/author/" + name)
        raw = path.read_bytes()
        require(sha(raw) == bindings[str(path.relative_to(ROOT))], "Changed exercise")
        return raw.decode().removesuffix("\n")

    meta = strict(material("intent.json"))
    result = {}
    for name, _ in ORDER:
        prefix, body, choice = material(name + ".txt").split("\n---\n")
        paras = body.split("\n\n")
        (i,) = [j for j, q in enumerate(paras) if q.startswith("[[") and q.endswith("]]")]
        paras[i] = paras[i][2:-2]
        draft = "\n\n".join(paras)
        require(
            500 <= len(prefix.split()) <= 1000
            and 500 <= len(draft.split()) <= 1500
            and draft.count(meta[name]["lock"]) == 1
            and "[[" not in draft
            and "]]" not in draft
            and meta[name]["lock"] not in paras[i]
            and 1 <= len(paras) < 1000
            and all(p.strip() == p and p for p in paras),
            "Invalid focus, length or lock",
        )
        result[name] = Work(name, prefix, draft, i + 1, choice, meta[name])
    require(len({v.key for v in result.values()}) == 4, "Repeated exposure")
    return result


def packet(w, arm):
    require(arm in ("C", "D"), "No other writing treatment")
    role = {
        "ticket": sha("W1.1/" + w.key + "/" + arm)[:18],
        "preceding": w.context,
        "outline": None,
        "locks": [w.intent["lock"]],
        "draft": [[f"{i:03}", q] for i, q in enumerate(w.paragraphs, 1)],
        "focus": w.mark if arm == "C" else "000",
    }
    return forms.packet(INSTRUCTION, role, FORM)


def render(w, arm, raw):
    """Host-owned original paragraph address. The writer never edits context."""
    p = packet(w, arm)
    view = forms.projected(p)
    answer = forms.parse(FORM, raw, 2048)
    require(view["ticket"] == answer["ticket"], "Stale role ticket")
    code = answer["paragraph"]
    require(re.fullmatch("[0-9]{3}", code), "Invalid address")
    n = int(code)
    text = answer["text"]
    require(
        "".join(ch for ch in text if ord(ch) >= 32 or ch == "\n") == text
        and size(text) <= 1600
        and text == text.strip()
        and not re.search(r"(?<!\n)\n(?!\n)|\n\n\n", text),
        "Invalid replacement",
    )
    if not n:
        require(text == "", "Malformed KEEP")
        return {"position": None, "body": w.draft, "undo": None, "action": "keep", "hit": False}
    require(1 <= n <= len(w.paragraphs) and view["focus"] in (code, "000"), "Address out of scope")
    require(
        text and text != "KEEP" and all(x and x == x.strip() for x in text.split("\n\n")),
        "Empty or padded paragraph",
    )
    old = w.paragraphs[n - 1]
    require(text != old, "Echo")
    begin = sum(len(x) + 2 for x in w.paragraphs[: n - 1])
    final = w.draft[:begin] + text + w.draft[begin + len(old) :]
    require(
        final.count(w.intent["lock"]) == 1
        and QUOTES.findall(final) == QUOTES.findall(w.draft)
        and not alignment.risks(final) - alignment.risks(w.draft),
        "Protected words, quote or join changed",
    )
    receipt = {
        "source": sha(w.draft),
        "after": sha(final),
        "reverse": [[begin, begin + len(text), old]],
    }
    require(codec.undo(final, receipt) == w.draft, "Non-reversible edit")
    return {"position": n, "body": final, "undo": receipt, "action": "propose", "hit": n == w.focus}


def rehearsal_wire(w, arm, *, choice=None, code=None):
    # Local demonstration only. No mock result enters the E2a inbox.
    t = w.active if choice is None else choice
    return encode(
        {
            "ticket": forms.projected(packet(w, arm))["ticket"],
            "paragraph": ("000" if t == "KEEP" else w.mark) if code is None else code,
            "text": "" if t == "KEEP" else t,
        }
    )


def compare(w, outputs):
    """No transitive wins or duplicated edges. No live reader included."""
    require(set(outputs) == set("ABCD") and outputs["A"] == w.draft, "Incorrect identities")
    assignments = {}
    edges = {}
    for edge in EDGES:
        x, y = [outputs[k] for k in edge.split("/")]
        if x == y:
            edges[edge] = {"status": "same_text"}
            continue
        key = digest(sorted([sha(x), sha(y)]))
        first, second = sorted([x, y], key=lambda t: digest([w.key, sha(t), "W1.1"]))
        edges[edge] = {"status": "unrated", "pair": key, "first_is_left": first == x}
        if key not in assignments:
            assignments[key] = [
                {"ticket": sha(key + str(i))[:18], "preceding": w.context, "left": a, "right": b}
                for i, (a, b) in enumerate(((first, second), (second, first)))
            ]
    return {"roles": assignments, "mapping": edges}


def baselines(w):
    candidates = opportunity.rank(w.context, w.draft)
    ranks = {}
    for name in opportunity.RANKERS[:-1]:
        got = opportunity.pick(candidates, name, 3)
        positions = [s["paragraph"] for s in got]
        ranks[name] = {
            "addresses": positions,
            "first": positions[:1] == [w.focus],
            "three": w.focus in positions,
            "inspected": sum(r["longest"] for r in got),
        }
    ops = operations.choose(operations.propose(w.draft, w.context, (w.intent["lock"],)), 3)
    locations = [w.draft[: x.start].count("\n\n") + 1 for x in ops]
    return {
        "candidates": len(candidates),
        "rank": ranks,
        "old_automatic_sites": locations,
        "automatic_intersection": w.focus in locations,
        "uniform_top_1": 1 / len(candidates),
        "uniform_top_3": 3 / len(candidates),
    }


def execute(verify=False):
    works0 = works()
    schedule = []
    cases = []
    for name, cond in ORDER:
        w = works0[name]
        C, D = [forms.projected(packet(w, t)) for t in "CD"]
        require({k for k in C if C[k] != D[k]} == {"ticket", "focus"}, "Confounded prompts")
        baseline = baselines(w)
        replies = {}
        for arm in cond:
            p = packet(w, arm)
            body = encode(p)
            require(
                all(
                    q not in body
                    for q in (w.intent["opportunity"], w.intent["benefit"], w.intent["cost"])
                )
                and (w.active == "KEEP" or w.active not in body),
                "Hidden treatment leaked",
            )
            key = digest(p)
            filename = f"writing/packets/{key[:20]}.json"
            artifact(filename, p, verify)
            # Forced exercise of the parser, never a claim of writer ability.
            message = rehearsal_wire(w, arm)
            reply = render(w, arm, message)
            replies[arm] = reply
            schedule.append(
                {
                    "position": len(schedule) + 1,
                    "work": name,
                    "arm": arm,
                    "file": filename,
                    "packet_digest": key,
                    "prompt_bytes": size(p["prompt"]),
                    "input_bytes": size(p),
                    "fixture_wire_bytes": size(message),
                    "request_cap": 2048,
                    "smoke": name == ORDER[0][0],
                }
            )
        sample = replies["C"]
        old = w.paragraphs[w.focus - 1]
        expected = w.draft if w.active == "KEEP" else w.draft.replace(old, w.active, 1)
        require(expected == sample["body"] == replies["D"]["body"], "Competing form reconstruction")
        artifact(f"writing/author/{name}-A.txt", w.draft + "\n", verify)
        artifact(f"writing/author/{name}-B.txt", expected + "\n", verify)
        artifact(f"writing/author/{name}-prefix.txt", w.context + "\n", verify)
        comparison = compare(w, {"A": w.draft, "B": expected, "C": expected, "D": w.draft})
        require(len(comparison["roles"]) == int(w.active != "KEEP"), "Duplicate pair counting")
        cases.append(
            {
                "id": name,
                "work": w.key,
                "focus": w.focus,
                "draft_hash": sha(w.draft),
                "active_hash": sha(expected),
                "function": w.intent["function"],
                "context_words": len(w.context.split()),
                "draft_words": len(w.draft.split()),
                "paragraphs": len(w.paragraphs),
                "prior_words": len(old.split()),
                "active_words": len((old if w.active == "KEEP" else w.active).split()),
                "active_source_review": "required",
                "active_preference": None,
                "baseline": baseline,
            }
        )
    require(
        len(schedule) == len({x["packet_digest"] for x in schedule}) == 8,
        "Lost control or duplicate",
    )
    results = {
        "version": "W1.1",
        "schema": FORM,
        "instructions": INSTRUCTION,
        "primary": "safe delivered gain over A",
        "paid": 0,
        "authorized": 0,
        "proposed_attempts": 8,
        "route_if_authorized": "gpt-6.2-sol",
        "effort": "medium",
        "source_reviews": "local only, unperformed",
        "readings": "voluntary and local only, unperformed",
        "dispatchable": False,
        "templates": schedule,
        "works": cases,
        "reversed_edges": EDGES,
        "bytes_total": sum(t["input_bytes"] for t in schedule),
        "max_bytes": max(t["input_bytes"] for t in schedule),
        "max_output_bytes": 8 * 2048,
        "exact_token_count": None,
    }
    artifact("writing/manifest.json", results, verify)
    return results


if __name__ == "__main__":
    r = execute()
    print(r["bytes_total"], r["max_bytes"])
    print([(x["work"], x["arm"], x["fixture_wire_bytes"]) for x in r["templates"]])
    for c in r["works"]:
        print(c["id"], c["focus"], c["baseline"])
