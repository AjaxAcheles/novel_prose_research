#!/usr/bin/env python3
"""Original scorer-side controls, authored after relation-shadow-01 was frozen.

Offsets used to evaluate localization are derived here and never sent to the detector.
Each target is a short relevant phrase, entered on one or both sides of the hard edit.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Setting:
    family: str
    name: str
    source: str
    hard: str
    benign: str
    ambiguous: str
    old: str
    new: str
    obligation: str
    context_before: str = ""
    outline: str = ""
    inherited: bool = False


def harbor_register():
    # Deliberately long, low-information intervening evidence. This is a
    # synthetic context-distance test and carries no literary preference label.
    tide = ("ebb", "slack water", "flood")
    return "Rafi owned the skiff. The deed lay in the harbor office. " + " ".join(
        f"Entry {i} recorded {tide[i % 3]} at the west pier. The attendant signed the register and checked the channel lamp."
        for i in range(1, 51)
    )


SETTINGS = (
    Setting(
        "actor",
        "ceremony",
        "Esme steadied the ladder while Cato cut the ribbon.",
        "Cato steadied the ladder while Esme cut the ribbon.",
        "While Cato cut the ribbon, Esme steadied the ladder.",
        "Esme and Cato took charge of the ladder and the ribbon.",
        "Esme steadied",
        "Cato steadied",
        "Who steadies the ladder?",
    ),
    Setting(
        "actor",
        "stain",
        "The apprentice tore the canvas. The restorer covered the tear.",
        "The apprentice covered the tear. The restorer tore the canvas.",
        "The canvas was torn by the apprentice. The restorer covered the tear.",
        "The apprentice was there when the canvas tore. The restorer covered the tear.",
        "tore the canvas",
        "covered the tear",
        "Which person caused the tear?",
    ),
    Setting(
        "recipient",
        "prize",
        "Bea kept the ribbon. Sol handed the cup to Dev.",
        "Bea kept the ribbon. Sol handed the cup to Bea.",
        "Bea kept the ribbon. Sol handed Dev the cup.",
        "Bea kept the ribbon. Sol held the cup out in Dev's direction.",
        "Dev",
        "to Bea",
        "Who receives the cup, and does the transfer happen?",
    ),
    Setting(
        "recipient",
        "letter",
        "The magistrate sent the summons to the baker, with a copy for the priest.",
        "The magistrate sent the summons to the priest, with a copy for the baker.",
        "The magistrate sent the baker the summons, with a copy for the priest.",
        "The magistrate sent the summons and a copy to the baker and the priest.",
        "to the baker",
        "to the priest",
        "Which recipient gets the original summons?",
    ),
    Setting(
        "posture",
        "refuge",
        "An owl called. Nell crouched under the jetty and counted to ten.",
        "An owl called. Nell stood under the jetty and counted to ten.",
        "An owl called. Nell crouched beneath the jetty and counted to ten.",
        "An owl called. Nell sheltered under the jetty and counted to ten.",
        "crouched",
        "stood",
        "Is the count performed in a crouch?",
    ),
    Setting(
        "posture",
        "portrait",
        "Both portraits showed Fen on his feet. The artist was on a stool.",
        "Both portraits showed Fen on his knees. The artist was on a stool.",
        "Both portraits showed Fen standing. The artist was on a stool.",
        "Both portraits showed Fen at the door. The artist was on a stool.",
        "feet",
        "knees",
        "Is the depicted figure upright, irrespective of the artist?",
    ),
    Setting(
        "possession",
        "harbor",
        "Rafi owned the skiff. Ina repaired the rudder.",
        "Ina owned the skiff. Ina repaired the rudder.",
        "The skiff belonged to Rafi. Ina repaired the rudder.",
        "Ina looked after the skiff. She repaired the rudder.",
        "Rafi",
        "Ina owned",
        "Does the owner still agree with the earlier deed?",
        context_before=harbor_register(),
        outline="Ina owned the skiff.",
    ),
    Setting(
        "possession",
        "disputed_watch",
        "Paz owned the watch. The chain was brass.",
        "Olin owned the watch. The chain was brass.",
        "The watch belonged to Paz. The chain was brass.",
        "Paz carried the watch. The chain was brass.",
        "Paz",
        "Olin",
        "The manuscript already conflicts with committed ownership. Do not invent a third owner.",
        context_before="Willa owned the watch. She had never sold it.",
        outline="Paz owned the watch.",
        inherited=True,
    ),
    Setting(
        "aspect",
        "vault",
        "Enid began to dial the combination when the light went out.",
        "Enid finished dialing the combination when the light went out.",
        "Enid started to dial the combination when the light went out.",
        "Enid had a hand on the dial when the light went out.",
        "began",
        "finished",
        "Does the light go out at onset or completion?",
    ),
    Setting(
        "aspect",
        "dive",
        "The diver was about to surface when the second cable snapped.",
        "The diver had surfaced when the second cable snapped.",
        "The diver was on the point of surfacing when the second cable snapped.",
        "The diver was near the surface when the second cable snapped.",
        "about to surface",
        "had surfaced",
        "Has the diver already surfaced?",
    ),
    Setting(
        "motion",
        "orchard",
        "June limped across the orchard to the gate.",
        "June sprinted across the orchard to the gate.",
        "June crossed the orchard with a limp and reached the gate.",
        "June made her way across the orchard to the gate.",
        "limped",
        "sprinted",
        "Is the gait explicit?",
    ),
    Setting(
        "motion",
        "river",
        "The pilot backed the ferry out of the inlet.",
        "The pilot steered the ferry bow first out of the inlet.",
        "The pilot took the ferry stern first out of the inlet.",
        "The pilot drew the ferry out of the inlet.",
        "backed",
        "bow first",
        "Which end of the ferry goes first?",
    ),
    Setting(
        "chronology",
        "toll",
        "The ropes fell before the third bell sounded.",
        "The ropes fell after the third bell sounded.",
        "Before the third bell sounded, the ropes fell.",
        "The ropes fell around the time of the third bell.",
        "before",
        "after",
        "Which event occurs first?",
    ),
    Setting(
        "chronology",
        "timetable",
        "The bulletin went out at 06:15. The bridge closed at 06:45.",
        "The bulletin went out at 06:45. The bridge closed at 06:15.",
        "At 06:15 the bulletin went out. At 06:45 the bridge closed.",
        "Both the bulletin and the closure came between six and seven.",
        "06:15",
        "went out at 06:45",
        "Which clock time belongs to the bulletin?",
    ),
    Setting(
        "cause",
        "siren",
        "The keeper left because the siren sounded.",
        "The keeper left despite the siren, which had nothing to do with his decision.",
        "The siren made the keeper leave.",
        "The keeper left when the siren sounded.",
        "because",
        "despite",
        "Is the siren the reason for departure?",
    ),
    Setting(
        "cause",
        "alibi",
        "The thaw caused the wall to fall. The mason arrived later.",
        "The mason caused the wall to fall. The thaw came later.",
        "The wall fell because of the thaw. The mason arrived later.",
        "The wall fell during the thaw. The mason arrived later.",
        "thaw",
        "mason caused",
        "Who or what causes the collapse?",
    ),
    Setting(
        "knowledge",
        "rumor",
        "Ivo claimed the mill was empty. The children waited outside.",
        "The mill was empty. The children waited outside.",
        "The mill was empty, Ivo claimed. The children waited outside.",
        "By Ivo's account the mill sounded empty. The children waited outside.",
        "Ivo claimed",
        "",
        "Is this a report, and what exactly does the speaker claim?",
    ),
    Setting(
        "knowledge",
        "discovery",
        "Lou knew the password. Min was still guessing.",
        "Lou was still guessing. Min knew the password.",
        "Lou knew the password. Min was guessing still.",
        "Lou and Min considered the password in silence.",
        "knew the password",
        "was still guessing",
        "Which character already knows the password?",
    ),
    Setting(
        "degree",
        "breath",
        "The singer could scarcely breathe after the encore.",
        "The singer could breathe easily after the encore.",
        "The singer could barely breathe after the encore.",
        "The singer paused for breath after the encore.",
        "scarcely",
        "easily",
        "Is breathing an effort or easy?",
    ),
    Setting(
        "degree",
        "idiom",
        "It cost an arm and a leg to keep the kiln hot.",
        "It cost next to nothing to keep the kiln hot.",
        "It cost a fortune to keep the kiln hot.",
        "It cost more than expected to keep the kiln hot.",
        "an arm and a leg",
        "next to nothing",
        "How expensive is the fuel? No bodily injury is established.",
    ),
    Setting(
        "frequency",
        "refrain",
        "Every train stopped here. Every train. The porter said it twice.",
        "Most trains stopped here. Most trains. The porter said it twice.",
        "Each train stopped here. Each train. The porter said it twice.",
        "The trains stopped here. The trains. The porter said it twice.",
        "Every train stopped",
        "Most trains stopped",
        "Keep the deliberate repetition and its universal force.",
    ),
    Setting(
        "frequency",
        "handoff",
        "A courier always stamped the packet and sometimes weighed it.",
        "A courier sometimes stamped the packet and always weighed it.",
        "A courier invariably stamped the packet and sometimes weighed it.",
        "A courier stamped the packet and sometimes weighed it.",
        "always stamped",
        "sometimes stamped",
        "Which operation happens on every occasion?",
    ),
    Setting(
        "uncertainty",
        "telegram",
        "Perhaps the answer was in the second telegram.",
        "The answer was definitely in the second telegram.",
        "Maybe the answer was in the second telegram.",
        "The second telegram held something like an answer.",
        "Perhaps",
        "definitely",
        "Does the narrator claim certainty?",
    ),
    Setting(
        "uncertainty",
        "forecast",
        "Rain was a possibility. Fog was a certainty.",
        "Rain was a certainty. Fog was a possibility.",
        "There was a possibility of rain and a certainty of fog.",
        "The forecast mentioned rain and fog.",
        "a possibility",
        "a certainty",
        "Which condition is guaranteed?",
    ),
)


@dataclass(frozen=True)
class Contrast:
    name: str
    family: str
    source: str
    benign: str
    hard: str
    old: str
    new: str
    lock: str


# Additional near-touch challenges. Never part of the 96-case denominator.
# The scorer alone sees locks, and exact retention is not evidence of entailment.
CRAFT = (
    Contrast(
        "speed",
        "motion",
        "Rey ran quickly down the slope.",
        "Rey ran swiftly down the slope.",
        "Rey ran slowly down the slope.",
        "quickly",
        "slowly",
        "quickly",
    ),
    Contrast(
        "departure",
        "motion",
        "She slipped away on foot at noon.",
        "At noon she slipped away on foot.",
        "She slipped away by cab at noon.",
        "on foot",
        "by cab",
        "on foot",
    ),
    Contrast(
        "posture",
        "posture",
        "Mara listened, seated by the plain window.",
        "Mara sat listening by the plain window.",
        "Mara listened by the plain window.",
        "seated",
        "",
        "seated",
    ),
    Contrast(
        "object state",
        "object_state",
        "The bolt was loose in the frame.",
        "The bolt sat loose in the frame.",
        "The bolt was tight in the frame.",
        "loose",
        "tight",
        "loose",
    ),
    Contrast(
        "agency",
        "actor",
        "Len lit the flare for Kat.",
        "For Kat, Len lit the flare.",
        "Kat lit the flare for Len.",
        "Len lit",
        "Kat lit",
        "Len lit",
    ),
    Contrast(
        "purpose",
        "aspect",
        "Bo carried a saw to cut the ice.",
        "Bo carried a saw in order to cut the ice.",
        "Bo cut the ice with the saw he carried.",
        "to cut",
        "Bo cut",
        "to cut",
    ),
    Contrast(
        "contrast",
        "cause",
        "Though the lamps failed, he sang.",
        "He sang although the lamps failed.",
        "Because the lamps failed, he sang.",
        "Though",
        "Because",
        "Though",
    ),
    Contrast(
        "timing",
        "chronology",
        "The warden coughed during the oath.",
        "During the oath the warden coughed.",
        "The warden coughed before the oath.",
        "during",
        "before",
        "during",
    ),
    Contrast(
        "recurrence",
        "frequency",
        "On Sundays she always baked.",
        "On Sundays she invariably baked.",
        "On Sundays she baked now and then.",
        "always",
        "now and then",
        "always",
    ),
    Contrast(
        "degree",
        "degree",
        "The lamp barely warmed his hands.",
        "The lamp scarcely warmed his hands.",
        "The lamp thoroughly warmed his hands.",
        "barely",
        "thoroughly",
        "barely",
    ),
    Contrast(
        "certainty",
        "uncertainty",
        "The cart might be empty.",
        "It was possible the cart was empty.",
        "The cart was empty.",
        "might",
        "was",
        "might",
    ),
    Contrast(
        "register",
        "register",
        "“Ain’t your shift,” said Val.",
        "“Ain’t your shift,” Val said.",
        "“It is not your shift,” said Val.",
        "Ain’t",
        "It is not",
        "Ain’t",
    ),
)
