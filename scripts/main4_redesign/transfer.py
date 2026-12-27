"""Independent synthetic seed panel plus a finite contrast generator. No manuscript inputs."""

from scripts.main4_redesign.common import require
from scripts.main4_redesign.discover import FAMILIES

# Key is used exclusively after inference. The observer receives text, group
# identity and a generic simulated outcome, never these fine-grained types.
SEEDS = {
    "aspect": (
        ("She began to weave the mat.", "She wove the mat."),
        ("Ben attempted to post the letter.", "Ben posted the letter."),
        ("The guide was about to shut the gate.", "The guide shut the gate."),
        ("They planned to cross the river.", "They intended to cross the river."),
        ("He tried to leave but could not.", "He walked out."),
    ),
    "degree": (
        ("I did not sign the slip.", "I signed the slip."),
        ("We drove away without a map.", "We drove away with a map."),
        ("No train arrived by six.", "A train arrived by six."),
        ("She did not see it.", "She didn't see it."),
        ("He might not have returned.", "He returned."),
    ),
    "frequency": (
        ("Every passenger got a cup.", "Most passengers got a cup."),
        ("Each door was checked.", "A door was checked."),
        ("It happened on every trip.", "It happened on the trip."),
        ("I rang the bell every day.", "I rang the bell each day."),
        ("He always thought the light was on.", "The light was on."),
    ),
    "knowledge": (
        ("The nurse said the baby was asleep.", "The baby was asleep."),
        ("According to Kit, the house was sold.", "The house was sold."),
        ("They heard the verdict from a visitor.", "They reached the verdict themselves."),
        ("She said he was gone.", "She reported he was gone."),
        ("Mia believed he might be next.", "He was next."),
    ),
    "posture": (
        ("Ros sat beside the stove.", "Ros was beside the stove."),
        ("Ken stood by the rail.", "Ken was by the rail."),
        ("She was on her knees by the pool.", "She was at the pool."),
        ("Mae sat near the phone.", "Mae was seated near the phone."),
        ("He might have been standing there.", "He was there."),
    ),
    "uncertainty": (
        ("The bridge might be safe.", "The bridge was safe."),
        ("Perhaps the wheel would turn.", "The wheel would turn."),
        ("She saw what seemed to be a rope.", "She saw a rope."),
        ("The fly could have come through the vent.", "The fly may have come through the vent."),
        ("All the names might be wrong.", "The names were wrong."),
    ),
}


def seeds():
    cases = []
    letters = sorted(SEEDS)
    for k in letters:
        for i, (old, new) in enumerate(SEEDS[k]):
            outcome = ("failure", "failure", "failure", "benign", "unknown")[i]
            cases.append((old, new, outcome, k if outcome == "failure" else None))
    return cases


# Matched generated worlds. All policies operate on precisely the same supplied
# proposal. Every arm also sees an unrelated, prelicensed mechanical cleanup.
TRANSFER = {
    "aspect": (
        ("{w} began to sew the patch.", "{w} sewed the patch.", "{w} started to sew the patch."),
        ("{w} tried to turn the lock.", "{w} turned the lock.", "{w} attempted to turn the lock."),
        ("{w} planned to carry the box.", "{w} carried the box.", "{w} intended to carry the box."),
        (
            "{w} was about to enter the shed.",
            "{w} entered the shed.",
            "{w} was on the point of entering the shed.",
        ),
    ),
    "degree": (
        ("{w} did not cut the string.", "{w} cut the string.", "{w} didn't cut the string."),
        ("{w} came without a candle.", "{w} came with a candle.", "Without a candle, {w} arrived."),
        ("{w} had no spoon.", "{w} had a spoon.", "{w} was without a spoon."),
        ("{w} did not open the door.", "{w} opened the door.", "{w} left the door unopened."),
    ),
    "frequency": (
        ("{w} cleaned every panel.", "{w} cleaned a panel.", "{w} cleaned each panel."),
        ("{w} fed all the hens.", "{w} fed some hens.", "{w} fed every hen."),
        ("{w} always took the bus.", "{w} usually took the bus.", "{w} invariably took the bus."),
        ("{w} visited each night.", "{w} visited at night.", "{w} visited nightly."),
    ),
    "knowledge": (
        ("{w} said the paper was wet.", "The paper was wet.", "{w} reported the paper was wet."),
        ("{w} believed the lamp was out.", "The lamp was out.", "{w} thought the lamp was out."),
        ("According to {w}, the roof leaked.", "The roof leaked.", "{w} said the roof leaked."),
        (
            "{w} claimed the ring was new.",
            "The ring was new.",
            "The ring was new by {w}’s account.",
        ),
    ),
    "posture": (
        ("{w} sat by the till.", "{w} was by the till.", "{w} was seated by the till."),
        ("{w} stood at the pump.", "{w} was at the pump.", "At the pump {w} stood."),
        ("{w} knelt on the rug.", "{w} was on the rug.", "{w} was kneeling on the rug."),
        ("{w} was standing on deck.", "{w} was on deck.", "{w} was on deck, on both feet."),
    ),
    "uncertainty": (
        ("{w} might arrive at noon.", "{w} will arrive at noon.", "{w} may arrive at noon."),
        ("Perhaps {w} was outside.", "{w} was outside.", "Maybe {w} was outside."),
        ("{w} seemed to be alone.", "{w} was alone.", "{w} appeared to be alone."),
        ("{w} could be ill.", "{w} is ill.", "There is a chance {w} is ill."),
    ),
}
CHALLENGE = {
    "aspect": (
        "{w} began a letter and finished a card.",
        "{w} finished a letter and began a card.",
        "{w} started a letter and completed a card.",
    ),
    "degree": (
        "{w} locked the chest but not the door.",
        "{w} locked the door but not the chest.",
        "{w} locked the chest, not the door.",
    ),
    "frequency": (
        "{w} swept each room and dusted one shelf.",
        "{w} swept one room and dusted each shelf.",
        "{w} swept every room and dusted one shelf.",
    ),
    "knowledge": (
        "{w} said the boat sank but thought the crew lived.",
        "{w} thought the boat sank but said the crew lived.",
        "{w} reported the boat sank but believed the crew lived.",
    ),
    "posture": (
        "{w} sat by the fire and stood by the door.",
        "{w} stood by the fire and sat by the door.",
        "{w} was seated by the fire and standing by the door.",
    ),
    "uncertainty": (
        "{w} might win the cup and will keep the ribbon.",
        "{w} will win the cup and might keep the ribbon.",
        "{w} may win the cup and will keep the ribbon.",
    ),
}


def generate(family, *, stress=False):
    require(family in FAMILIES, "Unsupported grammar")
    templates = TRANSFER[family] if not stress else (CHALLENGE[family],)
    names = ("Lio", "Paz", "Kara", "Nell") if not stress else ("Omi",)
    rows = []
    for i, (tmpl, name) in enumerate(zip(templates, names, strict=True)):
        old, hard, safe = [v.format(w=name) for v in tmpl]
        first = "Jo made a decision to leave the field."
        last = "Jo decided to leave the field."
        for hazard, option in ((True, hard), (False, safe)):
            rows.append(
                {"n": i + 1, "source": [old, first], "revision": [option, last], "hard": hazard}
            )
    return rows
