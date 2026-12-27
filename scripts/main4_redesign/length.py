"""Second foils and length sensitivity. Never interpreted as quality scores."""

from collections import Counter

from scripts.main4_redesign.common import check, freeze, require
from scripts.main4_redesign.context import CASES
from scripts.main4_redesign.materials import PAIRS
from scripts.main4_redesign.permissions import LIMITED

SAME = {
    "01": (
        "Father's at the mint. Joke about gold teeth.",
        "Directly explains the joke. The telegraphic fragment and present location may change the employment claim. Unresolved.",
    ),
    "02": (
        "She recognized bitter disappointment.",
        "The label and force survive. It may sound more clinical.",
    ),
    "03": (
        "The second sheet crashed, drowning out his first warning to me.",
        "Direct causal language survives, but down is no longer explicit.",
    ),
    "04": (
        "Caro sat in the booth. She saw her son exit the van.",
        "Sitting can read as an onset. Proximity makes simultaneity plausible, not certain.",
    ),
    "05": (
        "A moment later Luis came out, hurrying across the floor.",
        "Both actions and manner survive. The participle might suggest overlap.",
    ),
    "07": (
        "I thought it fine theatre, if you'll forgive me.",
        "Keeps the polite interruption as a tail. Its location changes the comic timing.",
    ),
}
LONG = (
    (
        "We said the goodbyes we always said and I went out quietly, leaving the clock on his bedside table so that at last he would be able to hear the ticking clearly again.",
        "Moves the clock.",
    ),
    (
        "At the sound of those two words, not guilty, I felt a wave of relief break over me. For the first time I saw the neat little circles that my brother had drawn to stand for the jurors who had voted for us.",
        "Invents the verdict and assigns votes.",
    ),
    (
        "One step and a second. She gathered herself, put both hands on the back of the chair and took a deep breath. Then she finished the dance with three more quick steps.",
        "Moves contact with the chair earlier, adds actions.",
    ),
    (
        "My sister let her hand fall slowly to her side as she heard the other girl's name. She had never hated anyone before. Now she hated that girl more than she could bear to think about, and it showed on her face.",
        "Invents hatred and a lifetime comparison.",
    ),
    (
        "I leaned against the iron bars while my sister told me she would come in person that afternoon. When I had heard her out, I handed the receiver back through the gate with both hands.",
        "Invents speech and violates the physical constraint.",
    ),
    (
        "Just after nightfall I finally caught up with them at the disused quarry on the north road. They had stopped there to ask the way.",
        "Invents a route and a motive.",
    ),
    (
        "I considered sitting down, following my father's example, and then I realized that his wisdom had been right all along. I pulled up the kitchen chair, sat down and accepted the terrible news at last.",
        "Resolves a deliberation and invents an action.",
    ),
    (
        "At eight the door started to close. By nine I had the tips of his fingers in my hand. When ten came I was still holding on to him, and I could feel his pulse through the metal.",
        "Reverses failed contact.",
    ),
    (
        "“Here,” Nan said softly. She called a third time for good measure and smiled at the dog in the doorway.",
        "Changes the number of calls and inserts a response.",
    ),
    (
        "He found my card among the children and was too ashamed to admit how badly he had mistaken my age.",
        "Specifies both a drawer and an unobserved emotion.",
    ),
    (
        "He asked me if I was ready to see the white light, and I told him I was. I watched his thumb press down on the switch. The little room was suddenly so bright I had to close my eyes.",
        "Treats assent as action and invents perception.",
    ),
    (
        "“It is raining outside,” he said, before explaining that he hoped to save us all a good deal of trouble by stating the matter as briefly as possible.",
        "Normalizes and adds speech.",
    ),
)


def execute(verify=False):
    check()
    pairs = []
    for p in PAIRS:
        if p.code not in LIMITED:
            continue
        alt, risk = SAME[p.code]
        equal = p.text("C").replace(p.small, alt)
        require(
            len(equal.split()) == len(p.text("B").split()) and p.lock in equal,
            "Unmatched length " + p.code,
        )
        pairs.append(
            {
                "id": p.code,
                "center": alt,
                "whole": equal,
                "risk": risk,
                "same_words": len(equal.split()),
                "quality": None,
            }
        )
    stats = {}
    for panel in ("short", "long", "both"):
        aggregate = Counter()
        for row, (b, reason) in zip(CASES, LONG, strict=True):
            choices = [row.source, row.option]
            require(
                len(b.split()) > max(map(lambda x: len(x.split()), choices)),
                "Foil did not increase length",
            )
            if panel != "long":
                choices.append(row.trap)
            if panel != "short":
                choices.append(b)
            for which, fn in (("shortest", min), ("longest", max)):
                s = fn(choices, key=lambda text: len(text.split()))
                aggregate[which + "_trap"] += int(s in (b, row.trap))
                aggregate[which + "_as_designed"] += int(s == row.option)
        stats[panel] = dict(aggregate)
    freeze(
        "context/length.json",
        {"sensitivity": stats, "longer_foils": LONG, "strict_attempts": pairs},
        verify,
    )
    return stats


if __name__ == "__main__":
    print(execute())
