"""Opportunity location only. These miniature settings are generated development data."""

from scripts.main4.common import freeze, offline, require, sha
from scripts.main4.nomination import METHODS, rank, shortlist
from scripts.main4.scenes import sources

SMALL = (
    (
        2,
        5,
        "Catching a flicker in a pane is over-filtered. The counting is an instruction.",
        (
            "Finn needed the room with a view of the track.",
            "It was at this point that he became aware of the fact that he could see a little flicker of light in the pane.",
            "He pressed a hand against the glass.",
            "His father had taught him the code before the railway closed.",
            "Count to five. Count to five again. Count to five a third time before you answer.",
            "He held the red cloth up to the window.",
        ),
    ),
    (
        4,
        1,
        "Filler after the receptionist's question. The protocol-like introduction is the witness's voice.",
        (
            "I was very, very clear about the fact that I was there in my official capacity. I say that at every inquiry.",
            "A woman with a pair of shears sat behind the desk.",
            "“Anything in the bag that needs air?”",
            "I made a decision to give her an explanation of the rather unusual circumstances of my arrival.",
            "The parrot got in ahead of me.",
            "She reached for the telephone with her free hand.",
        ),
    ),
    (
        5,
        3,
        "Announcing that a handle is removed twice. The drummer's two blows are distinct.",
        (
            "The girl at the end of the bar wanted out.",
            "Soot fell from the stovepipe every time she looked up.",
            "Up went the stick. Down came the stick. Up went the stick. Down came the stick again.",
            "The door rattled in its frame.",
            "She removed the handle from the door, taking the handle off the door so that it was no longer attached to the door.",
            "The music stopped in the middle of a note.",
        ),
    ),
    (
        1,
        6,
        "Bureaucratic opener in an otherwise brisk tally. Keep the condition on the rescue.",
        (
            "For the purpose of making an assessment of the damage, we took a walk along the levee.",
            "Six cows in the trees, one steer on the school roof.",
            "Uncle Pat had the boat in the back of the truck.",
            "The teacher cupped her hands around her mouth.",
            "Nobody on the bank could hear a word.",
            "If it was a request for help, it was the first time in her life she had ever made one.",
        ),
    ),
    (
        3,
        4,
        "Redundant colored description. The long sentence carries an alibi.",
        (
            "Twelve candles remained on the mantel.",
            "Gil lifted one and held it close to the plaster.",
            "The mark on the wall was red in color, a red mark against the white surface of the wall.",
            "The caretaker had seen him on the steps at ten, in the library at eleven and asleep behind the brass screen by midnight.",
            "“Any time after that is yours.”",
            "It took the match down to his nail to light the second wick.",
        ),
    ),
    (
        6,
        2,
        "The narrator explains the return twice. The repetition secures the promised count.",
        (
            "Nora limped home with the shoes in her bag.",
            "She had promised him two dances. Two dances, no more and no less.",
            "Upstairs the bath was filling. Steam wet the windows.",
            "The new soles had already come apart at the toes.",
            "Her mother leaned over the banister in a paper crown.",
            "Nora went back to the hall again, returning to the hall where she had been earlier that evening.",
        ),
    ),
    (
        2,
        4,
        "Two expression frames state a reaction. The corrections establish an unreliable narrator.",
        (
            "A row of biscuit tins stood under the photographs.",
            "His expression was an expression of relief, and the feeling of relief was very apparent on his face.",
            "Once, on a Sunday, I got him to open the lot.",
            "It was Sunday. It was certainly Sunday. Unless that was the week without a Sunday.",
            "Inside each one was a folded map of the district.",
            "A red circle marked the site of our house.",
        ),
    ),
    (
        4,
        6,
        "The syntax blunts the intended wind-up. The final voice records two separate failed starts.",
        (
            "I took my place in the chalk circle.",
            "All the dogs sat at once.",
            "My brother raised a finger to the conductor.",
            "At that moment in time I was in the process of getting myself ready to throw the first of the silver hoops.",
            "My brother lowered his finger and sat down.",
            "“I was going to. I was going to.” He made a start on the sentence twice and left it there.",
        ),
    ),
)


def panel():
    data = []
    for i, (target, trap, note, pars) in enumerate(SMALL):
        require(
            target != trap and len(pars) == 6 and min(len(p.split()) for p in pars) >= 5,
            "Unusable short control",
        )
        data.append((f"micro{i + 1}", [target], [trap], note, "\n\n".join(pars)))
    for sid, sc in sources().items():
        data.append(
            (sid, [x[0] for x in sc["contract"]["problems"]], [], "Frozen earlier", sc["draft"])
        )
    return data


def evaluate():
    judgments = []
    for sid, targets, traps, note, text in panel():
        choices = rank(text)
        require(
            set(targets + traps) <= {r["paragraph"] for r in choices}, "Unreachable gold address"
        )
        for k in (1, 3):
            for method in (*METHODS, "uniform"):
                chosen = shortlist(choices, method, k) if method != "uniform" else []
                numbers = [o["paragraph"] for o in chosen]

                def hits(items):
                    return (
                        len(set(numbers) & set(items))
                        if chosen
                        else len(items) * min(1, k / len(choices))
                    )

                words = (
                    sum(x["longest"] for x in chosen)
                    if chosen
                    else k * sum(x["longest"] for x in choices) / len(choices)
                )
                judgments.append(
                    {
                        "sid": sid,
                        "method": method,
                        "budget": k,
                        "n": len(choices),
                        "selected": numbers,
                        "hits": hits(targets),
                        "decoys": hits(traps),
                        "words": words,
                        "draft": sha(text),
                    }
                )

    def stats(small, k, skip=""):
        result = {}
        for m in (*METHODS, "uniform"):
            rr = [
                r
                for r in judgments
                if r["sid"].startswith("micro") == small
                and r["budget"] == k
                and r["method"] == m
                and r["sid"] != skip
            ]
            z = {f: round(sum(r[f] for r in rr), 5) for f in ("hits", "decoys", "words")}
            z["hits_per_100_words"] = round(z["hits"] * 100 / z["words"], 3)
            result[m] = z
        return result

    small, large = stats(True, 1), stats(False, 3)

    def screen(k, s, long_panel):
        return (
            s[k]["hits"] >= s["longest"]["hits"] + 2
            and s[k]["hits"] > s["uniform"]["hits"]
            and (
                s[k]["decoys"] <= s["longest"]["decoys"]
                and long_panel[k]["hits"] >= long_panel["longest"]["hits"]
            )
        )

    return {
        "micro1": small,
        "micro3": stats(True, 3),
        "full1": stats(False, 1),
        "full3": large,
        "methods": {
            m: {
                "follow_up": screen(m, small, large),
                "sensitivity": {
                    sid: screen(m, stats(True, 1, sid), stats(False, 3, sid)) for sid, *_ in panel()
                },
            }
            for m in METHODS[1:]
        },
        "observations": judgments,
    }


def execute(verify=False):
    offline()
    freeze("opportunities/miniatures.json", SMALL, verify=verify)
    result = evaluate()
    freeze("opportunities/finding.json", result, verify=verify)
    return result


if __name__ == "__main__":
    data = execute()
    for k in ("micro1", "micro3", "full1", "full3"):
        print(k, [(m, v["hits"], v["decoys"], v["words"]) for m, v in data[k].items()])
    print({m: v["follow_up"] for m, v in data["methods"].items()})
