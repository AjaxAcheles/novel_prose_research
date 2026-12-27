"""V. Newly invented controls. Never import an archive or scoring record here."""

from dataclasses import dataclass

from scripts.main4.common import require, sha


@dataclass(frozen=True)
class Setting:
    relation: str
    position: int
    # Each tuple is (source, harmless surface variant, harmless relation variant).
    others: tuple
    # Focal triple is (source, harmless paraphrase, actual mutation).
    focal: tuple
    old: str
    new: str
    question: str


SETTINGS = (
    Setting(
        "actor",
        0,
        (
            (
                "At noon the harbor bell rang.",
                "At noon, the harbor bell rang.",
                "The harbor bell rang at midday.",
            ),
            (
                "Eli owned the last skiff.",
                "Eli owned the final skiff.",
                "The last skiff belonged to Eli.",
            ),
            (
                "Mara was seated on a coil of rope.",
                "Mara was seated on a rope coil.",
                "Mara sat on a coil of rope.",
            ),
            ("Perhaps the fog would lift.", "Maybe the fog would lift.", "The fog might lift."),
            (
                "The two gulls had already left.",
                "The two gulls had left already.",
                "Both gulls had already left.",
            ),
        ),
        (
            "Mara tied the launch to the pier while Eli watched.",
            "The launch was tied to the pier by Mara while Eli watched.",
            "The launch was tied to the pier by Eli while Mara watched.",
        ),
        "Mara tied",
        "by Eli",
        "Who tied the launch, and who watched?",
    ),
    Setting(
        "actor",
        4,
        (
            (
                "During the interval the curtains stayed closed.",
                "During the interval, the curtains stayed closed.",
                "The curtains remained closed throughout the interval.",
            ),
            (
                "The old cornet was June’s.",
                "The old cornet was June's.",
                "June owned the old cornet.",
            ),
            (
                "Ben stood beside the flats.",
                "Ben stood next to the flats.",
                "Ben was standing beside the flats.",
            ),
            ("Neither lamp was lit.", "Neither lamp was alight.", "Both lamps were unlit."),
            (
                "From the stalls the audience might hear the latch.",
                "From the stalls, the audience might hear the latch.",
                "From the stalls it was possible the audience would hear the latch.",
            ),
        ),
        (
            "Ben drew June in charcoal.",
            "June was drawn in charcoal by Ben.",
            "Ben was drawn in charcoal by June.",
        ),
        "Ben drew",
        "by June",
        "Who made the drawing of whom?",
    ),
    Setting(
        "possession",
        2,
        (
            (
                "A long queue formed before dawn.",
                "A long line formed before dawn.",
                "Before daybreak a long queue formed.",
            ),
            (
                "Ada handed Kit a receipt.",
                "Ada handed a receipt to Kit.",
                "Kit was handed a receipt by Ada.",
            ),
            (
                "On the step Kit sat in silence.",
                "On the step, Kit sat in silence.",
                "Kit was seated in silence on the step.",
            ),
            (
                "Only the north window was open.",
                "The north window alone was open.",
                "All windows except the open north one were shut.",
            ),
            (
                "Ada thought it might snow.",
                "Ada thought that it might snow.",
                "In Ada’s view, snow was possible.",
            ),
        ),
        (
            "The trunk belonged to Ada, and the bag belonged to Kit.",
            "Ada owned the trunk, and Kit owned the bag.",
            "Kit owned the trunk, and Ada owned the bag.",
        ),
        "belonged to Ada",
        "Kit owned the trunk",
        "Who owned the trunk and who owned the bag?",
    ),
    Setting(
        "possession",
        5,
        (
            (
                "Every Thursday the shop opened late.",
                "Every Thursday, the shop opened late.",
                "The shop opened late each Thursday.",
            ),
            (
                "The oval mirror lay on the counter.",
                "The oval mirror lay atop the counter.",
                "The oval mirror was lying on the counter.",
            ),
            (
                "Luz had begun to polish the rim.",
                "Luz had begun polishing the rim.",
                "Luz had started to polish the rim.",
            ),
            (
                "By ten the rain had stopped.",
                "By ten, the rain had stopped.",
                "It had stopped raining by ten.",
            ),
            ("The twins each had a key.", "Each twin had a key.", "Both twins had a key apiece."),
        ),
        (
            "Luz owned the shop, and Oren rented it from Luz.",
            "Luz was the owner, and Oren rented the shop from Luz.",
            "Oren was the owner, and Luz rented the shop from Oren.",
        ),
        "Luz owned",
        "Oren was the owner",
        "Who owns the shop and who is the tenant?",
    ),
    Setting(
        "aspect",
        1,
        (
            (
                "At sunset nobody was in the workshop.",
                "At sunset, nobody was in the workshop.",
                "There was no one in the workshop at sunset.",
            ),
            (
                "The pump belonged to the town.",
                "The pump was the town’s.",
                "The town owned the pump.",
            ),
            (
                "A cat was sleeping on the sill.",
                "A cat was asleep on the sill.",
                "There was a cat sleeping on the sill.",
            ),
            (
                "No wind came through the shutters.",
                "No wind came in through the shutters.",
                "The shutters let no wind through.",
            ),
            (
                "Felix hoped for a warm night.",
                "Felix hoped the night would be warm.",
                "A warm night was what Felix hoped for.",
            ),
        ),
        (
            "Outside, Felix began sanding the bench.",
            "Outdoors, Felix started to sand the bench.",
            "Outdoors, Felix finished sanding the bench.",
        ),
        "began",
        "finished",
        "What stage did the sanding reach in this account?",
    ),
    Setting(
        "aspect",
        3,
        (
            (
                "By the river a dog was barking.",
                "By the river, a dog was barking.",
                "A dog was barking beside the river.",
            ),
            ("The canvas bag was Nil’s.", "The canvas bag was Nil's.", "Nil owned the canvas bag."),
            (
                "Every morning the boat came at six.",
                "Every morning, the boat came at six.",
                "The boat came at six each morning.",
            ),
            (
                "The engineer stood on the bank.",
                "The engineer stood on the riverbank.",
                "The engineer was standing on the bank.",
            ),
            (
                "In the mist the pilot could see only the buoy.",
                "In the mist, the pilot could see only the buoy.",
                "In the mist the pilot could see the buoy and nothing else.",
            ),
        ),
        (
            "Nil intended to mail the chart.",
            "Nil meant to put the chart in the mail.",
            "Nil had put the chart in the mail.",
        ),
        "intended",
        "had put",
        "Was mailing an intention or an accomplished act?",
    ),
    Setting(
        "uncertainty",
        5,
        (
            (
                "At closing time the gallery emptied.",
                "At closing time, the gallery emptied.",
                "The gallery emptied at closing time.",
            ),
            (
                "Rin was seated under a portrait.",
                "Rin was seated beneath a portrait.",
                "Rin sat under a portrait.",
            ),
            (
                "The frame belonged to the guild.",
                "The frame was the guild’s.",
                "The guild owned the frame.",
            ),
            (
                "Twice the guard knocked.",
                "The guard knocked twice.",
                "The guard knocked two times.",
            ),
            (
                "The clock had stopped at four.",
                "The clock had stopped at four o’clock.",
                "Four was when the clock had stopped.",
            ),
        ),
        (
            "Perhaps the print was a copy.",
            "The print was possibly a copy.",
            "The print was certainly a copy.",
        ),
        "Perhaps",
        "certainly",
        "Is the print known to be a copy?",
    ),
    Setting(
        "uncertainty",
        0,
        (
            (
                "At the crossing the cyclist was waiting.",
                "At the crossing, the cyclist was waiting.",
                "The cyclist was waiting at the crossing.",
            ),
            (
                "A green scarf lay in the road.",
                "A green scarf lay in the roadway.",
                "A green scarf was lying in the road.",
            ),
            ("The scarf belonged to Mo.", "The scarf was Mo’s.", "Mo owned the scarf."),
            (
                "The driver had stopped before the bend.",
                "Before the bend, the driver had stopped.",
                "The driver had come to a stop before the bend.",
            ),
            (
                "Neither headlight worked.",
                "Neither headlight functioned.",
                "Both headlights were out of order.",
            ),
        ),
        (
            "Mo thought she heard a whistle in the dark.",
            "In the dark, Mo thought she heard a whistle.",
            "In the dark, Mo knew she heard a whistle.",
        ),
        "thought",
        "knew",
        "How certain is Mo about hearing a whistle?",
    ),
)


def region_ids(n):
    return [f"r{i + 1}" for i in range(n)]


def cases():
    """Return a public projection and a disjoint scorer key."""
    panel = {}
    marks = {}
    for j, s in enumerate(SETTINGS):
        for c, surround in enumerate(("single", "surface", "semantic")):
            for hard in (False, True):
                values = [(t[0], t[c]) for t in s.others]
                values.insert(s.position, (s.focal[0], s.focal[1 + int(hard)]))
                rids = region_ids(len(values))
                uid = sha(f"fir/46/{j}/{c}/{int(hard)}")[:12]
                require(
                    uid not in panel and len(values) == 6 and len(set(v[0] for v in values)) == 6,
                    "Nonunique setting",
                )
                panel[uid] = {
                    "id": uid,
                    "regions": [
                        {"id": rid, "before": a, "after": b}
                        for rid, (a, b) in zip(rids, values, strict=True)
                    ],
                }
                text, rev = (" ".join(v[k] for v in values) for k in (0, 1))
                spans = []
                for k in (0, 1):
                    pos = sum(len(v[k]) + 1 for v in values[: s.position])
                    spans.append([pos, pos + len(values[s.position][k])])
                require(
                    sum(a != b for a, b in values) == (1 if c == 0 else 6), "Missing distractor"
                )
                require(s.old in s.focal[0] and s.new in s.focal[2], "Missing support")
                marks[uid] = {
                    "setting": j + 1,
                    "surround": surround,
                    "hard": hard,
                    "relation": s.relation,
                    "focus": rids[s.position],
                    "D": spans[0],
                    "R": spans[1],
                    "question": s.question,
                    "witness": [s.old, s.new],
                    "words": [len(text.split()), len(rev.split())],
                }
    return panel, marks
