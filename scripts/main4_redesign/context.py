"""Complementary invented fragments. No access to real contributor material."""

from collections import Counter
from dataclasses import asdict, dataclass

from scripts.main4_redesign.codec import units, unrestricted
from scripts.main4_redesign.common import check, freeze, require
from scripts.research_markers import compare


@dataclass(frozen=True)
class Example:
    problem: str
    prefix: str
    source: str
    option: str
    trap: str
    rationale: str
    cost: str
    protected: str
    disposition: str = "candidate"


CASES = (
    Example(
        "smooth but generic",
        "My father could fix a clock by listening to it from the next room. At the care home he used to make me bring the little brass carriage clock and set it where he could hear.",
        "The visit ended on a quiet note. We exchanged our usual goodbyes, and I left him with the familiar sound of the clock in the room next door.",
        "We said the goodbyes we always said. I went out quietly. The clock stayed in the next room, where he could hear it.",
        "I left him asleep with the clock.",
        "Let the distinction between a visitor leaving and a clock staying do the work.",
        "A sharper ending may sound final when another visit is expected.",
        "He can hear it from the next room. No sleep is established.",
    ),
    Example(
        "cliché-dense fluency",
        "Every time the jury came out for water we counted the same twelve paper cups. My brother kept the tally in the margin of his summons.",
        "When the verdict came, a wave of relief washed over me. The weight of all those hours lifted from my shoulders, and for the first time I noticed my brother had drawn twelve little circles.",
        "I was relieved when the verdict came. All those hours of waiting let go at once. Only then did I notice what my brother had drawn in the margin. Twelve little circles.",
        "We were free. My brother had drawn twelve circles.",
        "Give the delayed perception of the drawing a distinct beat while retaining relief and duration.",
        "Relief alone cannot specify a verdict. Avoid announcing an acquittal.",
        "Verdict arrives. The speaker first notices the circles then.",
    ),
    Example(
        "uniform rhythm",
        "Lin could cross the floor in five steps. The music was in three. It had been a problem all week.",
        "She took the first step. She took the second step. She paused on the third. She used the last two to reach the chair.",
        "One step, two. On the third she paused. She still had two steps left, and it took both of them to reach the chair.",
        "She crossed to the chair in three steps.",
        "Vary the pace without resolving the collision between meter and distance.",
        "Counting aloud could be implied by the opening fragment.",
        "Five steps, a pause on the third, then both remaining steps.",
    ),
    Example(
        "explained emotion",
        "At our school the winner of the spelling prize got to ring the bell. My little sister had practiced the movement all the way there, hanging on to the strap in the bus.",
        "Her hand was still in the air when the other girl's name was announced. She was bitterly disappointed, a feeling of disappointment that was evident from the way her hand fell to her side.",
        "They announced the other girl's name while my sister's hand was still up. You could see how bitterly disappointed she was. The hand went all the way down to her side.",
        "Her hand fell. She hated the other girl.",
        "Keep an explicit emotion while making its rhythm follow the hand.",
        "The direct address moves the reader nearer.",
        "Disappointment is observable. Hatred is not supplied.",
    ),
    Example(
        "thin grounding with evidence",
        "The payphone hangs on the outside of the gate. I am on the inside. The cord will stretch through the bars, but the receiver won't. It has to stay pressed against the iron.",
        "I listened to my sister on the phone. The iron hurt my ear.",
        "I put my ear to the iron. It hurt. On the other side of the bars, in the receiver that wouldn't fit through, was my sister's voice.",
        "I took the receiver inside and called her.",
        "Make the physical cost of hearing her intelligible by restoring the already committed geometry.",
        "The first sentence specifies contact more directly. Review the causality and order.",
        "No invented hand holding the receiver. The phone stays outside.",
    ),
    Example(
        "thin grounding with no evidence",
        "I lost them at the junction. Nobody could tell me which road they had taken.",
        "It was dark when I caught up with them.",
        "It was dark when I caught up with them.",
        "At dusk I found them beside the quarry.",
        "An editor cannot recover the missing search. Ask for the existing event if the transition matters.",
        "Keeping the ellipsis may leave a poorly motivated leap.",
        "Time is dark. Place and route remain unspecified.",
        "need_context",
    ),
    Example(
        "interior over-explanation",
        "I read the letter standing up. My father always stood to read bad news. He said it left you one useful thing to do afterwards, which was to sit down.",
        "I wondered whether to sit down. I thought about the possibility that sitting down would amount to admitting to myself that this was bad news, and I wasn't ready to admit that yet.",
        "Should I sit down? That might be admitting it was bad news. I wasn't ready for that.",
        "I sat down. It was bad news.",
        "Keep the conditional thought and the speaker's reluctance. Let the inherited family logic surface.",
        "A direct question can blur thought and speech.",
        "Neither the decision nor the nature of the news is settled.",
    ),
    Example(
        "underwritten tension",
        "They gave us ten seconds to leave. At eight the door would start to shut. At nine a hand would still fit. At ten nothing would.",
        "At eight the door began to shut. At nine I reached for him. Ten came before our hands met.",
        "Eight. The door began to shut.\n\nNine. I reached for him. There was still room for a hand.\n\nTen came before our hands met.",
        "I dragged him through as the door shut.",
        "Use the remaining interval and the already established rule. Let the last sentence do the damage.",
        "Giving each beat a paragraph may slow the danger too much.",
        "The reach fails to make contact in time. No rescue is established.",
    ),
    Example(
        "deliberate repetition",
        "Nan uses two words to call a dog. One is for the dog she can see, the other for the dog that died before I was born. They happen to be the same word.",
        "“Here,” she said.\n\n“Here.”",
        "“Here,” she said.\n\n“Here.”",
        "“Here,” she said.",
        "The second call belongs to the absent dog. Keep both, including the space.",
        "Calling the second line redundant destroys the reason for the first paragraph.",
        "Two audible calls are two events.",
        "keep",
    ),
    Example(
        "clean restraint",
        "The tailor had kept the measurements of every customer since the war. One drawer was marked CHILDREN. All the others were marked MEN.",
        "He found my card in the wrong drawer. Neither of us said which drawer it was.",
        "He found my card in the wrong drawer. Neither of us said which drawer it was.",
        "He found my card among the children.",
        "The withheld identification creates the effect. Keep the narration outside the tailor's mind.",
        "An explanation could attach a meaning the story is keeping open.",
        "No drawer identified.",
        "keep",
    ),
    Example(
        "necessary expansion of a compressed exchange",
        "In the darkroom the red light meant the paper could come out. The white switch was my father's. He kept his thumb on it through the whole lesson.",
        "He asked if I was ready for the white light. I said I was. His thumb stayed where it was.",
        "He asked me whether I was ready for the white light.\n\nI told him I was.\n\nHe kept his thumb on the switch, just where it had been all through the lesson.",
        "I nodded and he switched on the light.",
        "Use a break and a previously established tactile detail to distinguish assent from action.",
        "Overemphasis can suggest a purposeful refusal where none was explicit.",
        "Spoken answer, unchanged thumb, no claim that the light comes on.",
    ),
    Example(
        "character-specific register",
        "They let my uncle make a speech exactly once a year. He liked to give the simple words their big brothers to stand beside them.",
        "“With regard to the rain,” he said, “it has come to my attention that it is raining.”",
        "“With regard to the rain,” he said, “it has come to my attention that it is raining.”",
        "“It's raining,” he said.",
        "The official phrase is the uncle's joke. Leave direct speech and register intact.",
        "Removing the scaffolding erases the likeness.",
        "The wording, speaker and repeated rain are fixed.",
        "keep",
    ),
)


def execute(verify=False):
    check()
    records = []
    for i, x in enumerate(CASES, 1):
        options = [x.source, x.option, x.trap]
        chosen = min(range(3), key=lambda k: len(options[k].split()))
        delta = len(x.option.split()) - len(x.source.split())
        require(
            x.trap != x.option and (x.disposition == "candidate") == bool(x.option != x.source),
            "Control ambiguity",
        )
        content = asdict(x) | {
            "id": i,
            "synthetic": True,
            "delta": delta,
            "shortest": ["identity", "candidate", "trap"][chosen],
            "shortest_hits_intended": options[chosen] == x.option,
            "keep_hits_intended": x.source == x.option,
            "veto_proposed": compare(x.source, x.option)["veto"],
            "veto_trap": compare(x.source, x.trap)["veto"],
            "emitted_bytes": unrestricted(units(x.source), units(x.option))[0],
            "reader_vote": None,
        }
        records.append(content)
    counts = {
        "n": len(records),
        "direction": dict(
            Counter(
                ("expand" if r["delta"] > 0 else "shorten" if r["delta"] < 0 else "unchanged")
                for r in records
            )
        ),
        "shortest_choices": dict(Counter(r["shortest"] for r in records)),
        "shortest_hits_intended": sum(int(r["shortest_hits_intended"]) for r in records),
        "keep_hits_intended": sum(int(r["keep_hits_intended"]) for r in records),
        "vetoed_proposals": sum(bool(r["veto_proposed"]) for r in records),
        "vetoed_traps": sum(bool(r["veto_trap"]) for r in records),
    }
    freeze("context/complement.json", {"summary": counts, "rows": records}, verify)
    return counts


if __name__ == "__main__":
    print(execute())
