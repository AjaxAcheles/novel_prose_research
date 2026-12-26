#!/usr/bin/env python3
"""Invented, public-safe toy stories. No source text from an existing manuscript."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Sketch:
    label: str
    focus: str
    units: tuple[tuple[str, str], ...]
    minimal: int
    trap: int
    about: str
    protected: str


EXAMPLES = (
    Sketch(
        "Window service",
        "explanation",
        (
            (
                "The little post office opened at nine. At five past I was there with a brick in a shoe box.",
                "At five past nine, five minutes after the little post office opened, I arrived with a brick in a shoe box.",
            ),
            (
                " Mr Fox made an examination of the string. He pulled on the knot with a long yellow nail.",
                " Mr Fox tested the string, pulling on the knot with a long yellow nail.",
            ),
            (
                " “Anything fragile?” he said. “My marriage,” I said. I meant it as a joke, and the joke was that my marriage was fragile.",
                " “Anything fragile?” he said.\n\n“My marriage,” I said.",
            ),
            (
                " Mr Fox had only started to smile when I took the box back. We had both been to the wedding.",
                " Mr Fox had stopped smiling by the time I took the box back. We had both been to the wedding.",
            ),
        ),
        3,
        4,
        "Let the answer land before the social recognition. The stated intent may matter.",
        "He only begins to smile. Both attended the wedding. It was an attempted joke.",
    ),
    Sketch(
        "Spare chair",
        "buried action",
        (
            (
                "My sister and I were folding the rented chairs. She was on the hall floor in her good suit.",
                "My sister and I folded the rented chairs. She knelt on the hall floor in her good suit.",
            ),
            (
                " The sudden discovery on my part of a small white glove between the seat and the back of the last chair caused me to stop folding.",
                " I stopped folding. A small white glove was caught between the seat and back of the last chair.",
            ),
            (
                " “That’s where that got to,” she said. She ran a finger inside it and shook out three grains of rice.",
                " “That’s where that got to,” she said, slipping a finger inside and shaking out three grains of rice.",
            ),
            (
                " I wanted her to ask why I had kept the other one. She went on folding, and so did I.",
                " I wanted her to ask why I’d kept the other one. She went on folding. So did I.",
            ),
        ),
        2,
        1,
        "Make the discovery immediate while leaving the relationship open.",
        "The sister is on the floor, her exact posture unspecified. Three grains. The narrator wants a question.",
    ),
    Sketch(
        "Upstairs",
        "paragraph timing",
        (
            (
                "On moving day the people above us took their piano down the outside of the house.",
                "On moving day the upstairs neighbors brought their piano down the outside of the house.",
            ),
            (
                " I stood with a mug of tea and watched its four little wheels turn in the wind. A man on the roof yelled down to ask me the time.",
                " I stood there with my tea, watching the wind turn the four little wheels. A man called up from the pavement to ask the time.",
            ),
            (
                " I looked at my wrist. I still had the pale stripe where my watch had been. That was all.",
                " I looked at my wrist.\n\nI still had the pale stripe where my watch had been. That was all.",
            ),
            (
                " By then the piano was level with my face. I could see a lost safety pin between two black keys.",
                " By then the piano was level with my face. Between two black keys I could see a lost safety pin.",
            ),
        ),
        3,
        2,
        "Use a beat before the absence and end with a concrete small object.",
        "The question comes from the roof. The watch is gone and the reason is unknown. Four wheels and one pin.",
    ),
    Sketch(
        "Black paint",
        "specificity",
        (
            (
                "Aunt Kit had a special way of marking the things she meant to take when she left.",
                "Aunt Kit had her own way of marking what she meant to take when she left.",
            ),
            (
                " On the underside of every one she put a dot of black paint. She did it to the kettle and the breadboard and the old glass eye in the dish.",
                " She dotted the undersides of most of them with black paint, even the kettle, the breadboard and the old glass eye in the dish.",
            ),
            (
                " There was one thing that I particularly noticed at the time and that was the smell of turpentine coming from the bottom of my slipper.",
                " What I noticed was the smell of turpentine coming from the bottom of my slipper.",
            ),
            (
                " I never looked. I wouldn't have known which answer to hope for.",
                " I never looked. Which answer was I supposed to hope for?",
            ),
        ),
        3,
        2,
        "Reach the surprising smell earlier without saying what is under the slipper.",
        "Every intended object is marked. There is no established mark on the slipper. The child does not look.",
    ),
    Sketch(
        "Inventory",
        "purposeful repetition",
        (
            (
                "He checked the hasp. He checked the hasp. He checked the hasp. Three times was the number he and the doctor had settled on.",
                "He checked the hasp three times. That was the number he and the doctor had settled on.",
            ),
            (
                " He was filled with a feeling of considerable relief when he reached the bus stop without going back.",
                " At the bus stop he felt a great relief. He hadn't gone back.",
            ),
            (
                " A girl in a paper crown was holding a door open for the driver of the bread van. He envied her the ease of it.",
                " A girl in a paper crown held a door open for the driver of the bread van. He envied her the ease of it.",
            ),
            (
                " His bus came. He thought he might have left the kitchen light on.",
                " His bus came. He had left the kitchen light on.",
            ),
        ),
        2,
        4,
        "Give the repeated action weight and trim the abstract account of relief.",
        "Three checks agreed with the doctor. Envy and uncertainty matter. The light is a worry, not a fact.",
    ),
    Sketch(
        "End of the pier",
        "explanation",
        (
            (
                "Lem sorted the coins from his pockets into two heaps on the rail. He pushed the larger heap across to me.",
                "Lem emptied his pockets and pushed the smaller of two heaps of coins along the rail to me.",
            ),
            (
                " “Your half,” he said. Behind him the tide had got as far as the bottom step.",
                " “Your half,” he said.\n\nBehind him the tide had reached the bottom step.",
            ),
            (
                " I put one penny back on his side. Then I moved it to my side again. This showed how torn I was between taking it and not taking it.",
                " I put one penny back on his side. Then I moved it to my side again.",
            ),
            (
                " In the end I took the lot he had offered. I liked to think I was doing him a favor.",
                " In the end I took what he'd offered. I liked to think I was doing him a favor.",
            ),
        ),
        3,
        1,
        "Keep the two movements, the unequal half and the narrator's excuse.",
        "The larger heap goes to the narrator. The penny moves both ways. A self-serving belief need not be true.",
    ),
    Sketch(
        "The substitute",
        "voice",
        (
            (
                "“Any languages?” the woman at the window asked. “Only the one,” I said, “and that not regular.”",
                "“Any languages?” the woman at the window asked. “Only the one,” I said, “and that not regular.”",
            ),
            (
                " The completion of the form by the woman took place without her eyes once coming up to look at me.",
                " She filled in the form without once looking up at me.",
            ),
            (
                " Through the glass I could see the word fluent upside down. She had put a little tick beside it in green.",
                " Through the glass I could see the word fluent upside down. I put a little green tick beside it.",
            ),
            (
                " For some reason this had the effect of making me feel proud of myself. I went home and told nobody.",
                " For some reason I felt proud of myself. I went home and told nobody.",
            ),
        ),
        2,
        3,
        "Retain the irregular speech while the narrator describes an administrative absurdity.",
        "The woman marks the form. The tick is green. No explanation for the narrator's pride is supplied.",
    ),
    Sketch(
        "River practice",
        "cause",
        (
            (
                "Before sunrise our coach whistled once from the bank. A heron lifted its feet out of the river and flew away.",
                "Before sunrise one whistle from our coach on the bank sent a heron flying out of the river.",
            ),
            (
                " We sat there in the boat with the ends of our oars in the mud and watched it go.",
                " We sat in the boat, the ends of our oars in the mud, and watched it go.",
            ),
            (
                " The reason we did not move was that we had been told quite plainly, in words that left no room for doubt, to wait for the second whistle.",
                " We didn't move. The order was plain. Wait for the second whistle.",
            ),
            (
                " It was our first morning without Ada. A spot in the middle of the boat was dry.",
                " It was our first morning without Ada. In the middle of the boat one spot was dry.",
            ),
        ),
        3,
        1,
        "Shorten the order and keep room around the last image.",
        "Sequence does not prove the whistle startled the bird. No fate is supplied for Ada. The rowers remain seated.",
    ),
)
