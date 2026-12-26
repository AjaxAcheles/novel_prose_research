#!/usr/bin/env python3
"""New nonprivate matched microexamples. The preferred side is a hypothesis, never gold."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Trial:
    name: str
    positive: tuple[str, str]
    exception: tuple[str, str]
    risk: str


TRIALS = (
    Trial(
        "explaining a joke",
        (
            "“Does your dog bite?” “Only his nails.” It was funny because dogs do not usually bite their nails out of nervousness.",
            "“Does your dog bite?” “Only his nails.”",
        ),
        (
            "“Does your dog bite?” “Only his nails.” I kept laughing until the inspector put his pen away. It was my job to make him forget the bite.",
            "“Does your dog bite?” “Only his nails.” I kept laughing until the inspector put his pen away.",
        ),
        "Removing the last sentence removes the narrator’s job and motive.",
    ),
    Trial(
        "buried action",
        (
            "The performance of the unlocking of the tin by Al took nearly all morning. Inside was a single green pea.",
            "Al spent nearly all morning unlocking the tin. Inside was a single green pea.",
        ),
        (
            "“The performance of the unlocking was witnessed,” the clerk read out. Nobody knew who had done it.",
            "“Al unlocked it,” the clerk read out. Nobody knew who had done it.",
        ),
        "An official evasion becomes a named act and contradicts the next line.",
    ),
    Trial(
        "precise movement",
        (
            "Wren made a movement of the slow, painful sort caused by the blister, all the way to the gate on foot.",
            "Wren limped to the gate, the blister hurting at every step.",
        ),
        (
            "I could make out a figure moving to the gate. Through that glass I couldn't tell one gait from another.",
            "I could make out a figure limping to the gate. Through that glass I couldn't tell one gait from another.",
        ),
        "Invented gait contradicts limited visibility.",
    ),
    Trial(
        "paragraph timing",
        (
            "“Did the jury agree?” “All twelve.” He passed me the paper. It was a birthday card.",
            "“Did the jury agree?” “All twelve.” He passed me the paper.\n\nIt was a birthday card.",
        ),
        (
            "It was the text of one telegram, printed on a single line.\n\nCOME HOME NOW BRING TEA",
            "It was the text of one telegram, printed on a single line.\n\nCOME HOME NOW\n\nBRING TEA",
        ),
        "Breaking the single-line telegram changes its presentation against an explicit cue.",
    ),
    Trial(
        "emotional gloss",
        (
            "I folded his coat around the hot-water bottle, just as he used to do for me. I missed him, and this action showed how much I missed him.",
            "I folded his coat around the hot-water bottle, just as he used to do for me.",
        ),
        (
            "I folded his coat around the hot-water bottle, just as he used to do for me. I wanted the dog to think he was still here.",
            "I folded his coat around the hot-water bottle, just as he used to do for me.",
        ),
        "Removing the motivation changes the import of the action.",
    ),
    Trial(
        "recurrence",
        (
            "The key was missing. I couldn't find the key because it was missing. The locksmith charged by the minute.",
            "The key was missing. The locksmith charged by the minute.",
        ),
        (
            "“I won’t,” she said. “I won’t. I won’t.” We were paid a penny for every refusal. I wrote down three.",
            "“I won’t,” she said. We were paid a penny for every refusal. I wrote down three.",
        ),
        "Three audible refusals support the tally.",
    ),
    Trial(
        "filter phrase",
        (
            "I became aware of the fact that I could hear the clock ticking through the thin wall. I put my ear to the plaster.",
            "I heard the clock ticking through the thin wall. I put my ear to the plaster.",
        ),
        (
            "I thought I could hear a clock ticking through the wall. It might have been my pulse.",
            "I heard a clock ticking through the wall. It might have been my pulse.",
        ),
        "A suspected sound becomes a definite perception.",
    ),
    Trial(
        "untangling a noun",
        (
            "After the making of a decision by the twins to sell the boat, they turned the sign around.",
            "The twins decided to sell the boat and turned the sign around.",
        ),
        (
            "The twins discussed the possibility of selling the boat. They turned the sign around so nobody would see it.",
            "The twins decided to sell the boat. They turned the sign around so nobody would see it.",
        ),
        "Discussion of a possibility is not a settled decision.",
    ),
)
