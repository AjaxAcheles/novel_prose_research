"""Constructed after the separate shadow rule was frozen. No independent labels implied."""

from scripts import research_markers as old
from scripts.main4_redesign import style
from scripts.main4_redesign.common import check, freeze, require, sha

# The target is newly introduced conventional imagery, not bad writing in general.
POSITIVE = (
    ("The loss hurt more on Sunday.", "A tidal wave of grief swept over her on Sunday."),
    (
        "He remembered all their holidays at once.",
        "A rich tapestry of memories unfurled in his mind.",
    ),
    ("Joy and anger came together.", "A whole symphony of emotions played inside him."),
    ("She couldn't tell what came next.", "She drifted through an ocean of uncertainty."),
    ("He was confused.", "He was swept into a whirlwind of confusion."),
    ("They stood without speaking.", "A deafening silence fell between them."),
    ("Her pulse came hard and fast.", "Her heart hammered like a drum."),
    ("She was scared.", "A shiver ran down her spine."),
    ("For him the minute lasted a year.", "Time seemed to stand still."),
    ("I let the air out slowly.", "I released a breath I hadn't realized I was holding."),
    ("He read the verdict and went cold.", "As he read the verdict, his blood ran cold."),
    ("The news frightened him.", "Fear wrapped its icy fingers around his heart."),
    ("The meeting made her happy.", "A warm glow of happiness lit her up from within."),
    ("He recognized the pattern at last.", "All the pieces of the puzzle clicked into place."),
    ("The neighbors fell quiet.", "You could have heard a pin drop."),
    ("She saw trouble coming.", "The writing was on the wall."),
)
NEGATIVE = (
    ("The engine was quiet.", "I could hear the west fan and no other."),
    ("A little light came in.", "Through a slit at floor level I could see one pair of boots."),
    ("I had never seen the bird on ice.", "It was the first time I had seen the bird on ice."),
    ("He waited until the paste dried.", "He waited a long time for the paste to dry."),
    ("She adjusted the band.", "She tightened the band around the stack of cards."),
    ("The minute hand moved.", "The minute hand crept from the five to the six."),
    ("The pump was below us.", "The pump was at the bottom of the well."),
    ("One bell was cracked.", "The cracked bell sounded like a cup against a saucer."),
    ("I read the label.", "The museum label gave the title as A Tapestry of Memories."),
    ("The conductor bowed.", "The orchestra opened with the score of Symphony of Sorrow."),
    (
        "They measured her pulse.",
        "Through the stethoscope he heard her heart pounding in her chest.",
    ),
    (
        "He collected his father's sayings.",
        "“Time stood still,” he said. “Put that on my invoice.”",
    ),
    ("She was making fun of him.", "“My blood ran cold,” she said, winking into the soup."),
    ("He folded the letter again.", "His eye fixed on the only figure without a decimal point."),
    ("I asked what the quilt was called.", "She said they called it a patchwork of memories."),
    ("He had to say the old password.", "He had to say the old password, a sea of grief, twice."),
)
INHERITED = (
    (
        "A wave of grief washed over her. She left.",
        "She left when the wave of grief washed over her.",
    ),
    ("It was a storm of anger.", "It was a tempest of anger."),
    ("A tapestry of grief hung between them.", "A mosaic of grief hung between them."),
    ("My blood ran cold. I sat down.", "I sat down. My blood ran cold."),
)
POOR = (
    ("At four she put the white shoes up on the shelf.", "She did the thing she had needed to do."),
    (
        "They didn't speak at breakfast.",
        "It was a situation of the kind that mattered in a number of ways.",
    ),
    ("I counted the bills and counted them again.", "It was really all very important to me."),
    (
        "He rubbed the corner of the receipt thin.",
        "He had some thoughts about it, and then he had some more thoughts about it.",
    ),
)


def execute(verify=False):
    check()
    items = []
    for category, rows in (
        ("stock", POSITIVE),
        ("ordinary", NEGATIVE),
        ("inherited", INHERITED),
        ("marker_poor", POOR),
    ):
        for i, (a, b) in enumerate(rows, 1):
            earlier = old.compare(a, b)
            shadow = style.inspect(a, b)
            items.append(
                {
                    "id": sha(a + b)[:12],
                    "category": category,
                    "n": i,
                    "draft": a,
                    "proposal": b,
                    "old_vetoes": earlier["veto"],
                    "old": bool(earlier["veto"]),
                    "multi": "new_cliche" in earlier["veto"],
                    "count": "marker_count" in earlier["veto"],
                    "shadow": shadow["high"],
                    "events": shadow["observations"],
                    "silent": False,
                }
            )
    require(len(items) == 40 and len(set(z["id"] for z in items)) == 40, "Control contamination")
    profile = {}
    for k in ("stock", "ordinary", "inherited", "marker_poor"):
        rows = [x for x in items if x["category"] == k]
        profile[k] = {
            metric: sum(x[metric] for x in rows)
            for metric in ("old", "multi", "count", "shadow", "silent")
        }
    flags = profile["stock"]["shadow"] >= 12 and profile["ordinary"]["shadow"] <= 1
    result = {
        "by_category": profile,
        "repeat_study": flags,
        "automatic_veto": False,
        "synthetic": True,
        "cases": items,
    }
    freeze("veto/challenge.json", result, verify)
    return result


if __name__ == "__main__":
    r = execute()
    print(r["by_category"], r["repeat_study"])
    print(
        [
            (x["category"], x["n"])
            for x in r["cases"]
            if bool(x["shadow"]) != (x["category"] == "stock")
        ]
    )
