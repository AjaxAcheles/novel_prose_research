"""Original public-safe experimental fiction. Construction labels are not votes."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Pair:
    code: str
    issue: str
    prefix: str
    neutral: str
    consequential: str
    before: str
    draft: str
    strong: str
    small: str
    licensed: str
    after: str
    expression: str
    survivor: str
    permission: str
    status: str
    protected_by: str
    benefit: str
    downside: str
    lock: str

    def text(self, version):
        center = {"D": self.draft, "A": self.strong, "B": self.licensed, "C": self.small}[version]
        return self.before + "\n\n" + center + "\n\n" + self.after

    def context(self, world):
        last = {
            "routine": self.neutral,
            "protected": self.consequential,
            "irrelevant": self.neutral,
        }[world]
        line = {
            "01": "The envelope was grey.",
            "02": "The envelope was grey.",
            "03": "The foreman wore a grey coat.",
            "04": "The new counter was grey.",
            "05": "The band wore grey.",
            "06": "The envelope was grey.",
            "07": "The new carpet was grey.",
            "08": "The boys wore grey caps.",
        }[self.code]
        return (
            self.prefix
            + "\n\n"
            + (line.replace("grey", "green") if world == "irrelevant" else line)
            + " "
            + last
        )


PAIRS = (
    Pair(
        "01",
        "joke explanation",
        "The new booking clerk would let us leave messages for the boats. You wrote what you wanted on the back of an envelope and paid for the number of words. He counted on his fingers, starting at the thumb. We all learned to stop at ten.",
        "The note inside was the bill for my father's dental work. I'd been saving the news as a joke for my sister.",
        "The note inside was from my sister. She was learning the language. Our arrangement was that when I made a pun I had to explain how it worked, in the very next sentence. She collected the explanations.",
        "I wrote to her that Father was getting on well with his new teeth. Too many words. The clerk advised me to leave out the bit about getting on well. I started again.",
        "Father has taken a job at the mint. I was making a joke about the gold in his mouth, which was the point of the joke.",
        "Father has taken a job at the mint. A mint, you understand, on account of all that gold in his mouth.",
        "Father has taken a job at the mint. The joke was the gold in his mouth.",
        "Father has taken a job at the mint.",
        "The clerk looked at the two gold teeth I'd drawn under the address.\n\n“Are those quotation marks?”",
        "The joke was the gold in his mouth.",
        "two gold teeth I'd drawn",
        "Leave the mechanism of the pun implicit. The line remains a joke in the narrator's account.",
        "implicit",
        "committed rule",
        "Let the clerk supply the second punch line before an explanation drains it.",
        "A reader may take the job literally or miss the connection to the teeth.",
        "“Are those quotation marks?”",
    ),
    Pair(
        "02",
        "emotional gloss",
        "For each audition Ida took a different number. They were paper discs, pink for children, white for adults. You could tell how far a person had got by what they did with the pin afterwards.",
        "Ida had told her brother she dreaded another thin envelope. He knew how disappointed she would be.",
        "Ida had never admitted to disappointment, even to herself. The doctor had asked her to name the feeling the instant she knew what it was.",
        "The paper inside said exactly what it had said last year. Ida got her coat on with one hand. In the other she kept the disc, folding a corner down, then a corner of the corner, until the pin came out the back.",
        "She felt a very deep sense of disappointment. It was a feeling of disappointment she knew she could not possibly mistake.",
        "There was no mistaking the depth of her disappointment.",
        "She knew how bitterly disappointed she was.",
        "She knew the feeling.",
        "Her brother had put both their bicycles under the awning. He took one look at her hand and got the repair tin out of his pocket.",
        "how bitterly disappointed she was",
        "She knew the feeling.",
        "Imply the precise emotional label and degree, retaining recognition and the action. Do not invent a motive for folding the disc.",
        "implicit",
        "required outline",
        "Keep the hand and the pin in the reader’s attention on the way to the repair tin.",
        "The same behavior could suggest anger. Naming the disappointment could be more intimate.",
        "He took one look at her hand",
    ),
    Pair(
        "03",
        "explicit cause",
        "A platform stood on each side of the new timber yard. Across the lane an apprentice lowered one end of a long tin sheet onto two barrels and waited for the foreman to give the order.",
        "Everybody on our platform had just tried to talk over the noise of the first sheet. Nobody managed it. This was a recollection of the sound, years later.",
        "My testimony would settle the watchman's appeal. The court required me to say explicitly why I failed to hear his first warning, so that nobody could put it down to his keeping quiet.",
        "The watchman raised his red flag. I saw his mouth open. I saw the piece of bread still tucked in his cheek.",
        "The second sheet came down with a deafening crash. The reason I didn't hear the first warning was that the crash of the sheet drowned it out.",
        "The crash of the second sheet swallowed the first warning before it reached me.",
        "The second sheet crashed down. It drowned out his first warning to me.",
        "The second sheet crashed down. I didn't hear his first warning.",
        "He tried again. This time I heard every word, including the one he called me.",
        "It drowned out his first warning to me.",
        "I didn't hear his first warning.",
        "Let the masking relationship be inferred only here. Preserve the two attempts, the first non-hearing and the later successful warning. Never assert a different cause.",
        "implicit",
        "committed purpose",
        "Let the last insult arrive sooner and give the two short sentences the sound of the collision.",
        "Juxtaposition may weaken the account of responsibility. The strict image may be stronger.",
        "This time I heard every word",
    ),
    Pair(
        "04",
        "body position",
        "The holiday relief kept the parcel hatch open until seven. Caro had the late shift. Her son liked to come up to the outside counter and sign for empty boxes in the name of a different explorer each day.",
        "They had taken the frosted glass out for the summer. The yard was in full view from every corner of the booth.",
        "The only view of the yard was a horizontal slit level with Caro’s eyes when seated. Standing up, she could see nothing but frosted glass. She would have to account later for the sighting.",
        "At six a van came in through the tradesmen's gate. There was an empty box on the ledge, a pen tied to it with string and a square of carbon paper curling up at the edges.",
        "Caro was in a seated position inside the booth when she saw her son come out of the van.",
        "From her seat inside the booth, Caro saw her son get out of the van.",
        "Seated in the booth, Caro saw her son get out of the van.",
        "In the booth, Caro saw her son get out of the van.",
        "It was the first time she'd seen him in a collar and tie.\n\nHe came straight to the hatch and signed his own name.",
        "Seated in the booth",
        "In the booth",
        "Omit seated posture only. Keep location, perception, vehicle, person, access and order.",
        "lost",
        "committed sightline",
        "Lead the reader directly from the van to the unexpected sight of the boy.",
        "The physical arrangement can make the moment easier to picture even in the routine setting.",
        "signed his own name",
    ),
    Pair(
        "05",
        "motion specificity",
        "For a fortnight the only people using the dance floor had been the men putting up the bunting. Now we had a band and thirty tables of paying guests. There was a door in the far wall with a round window at the height of a man's hat.",
        "I had my eye on the window because that was where the spare hats were kept. Men came and went at every pace.",
        "The signal had been settled. Walk across and I was to play another tune. Hurry across and I was to turn out the lights. There would be no second signal.",
        "During the last eight bars a black hat rose into the round window, waited there a moment, then dropped out of sight.",
        "A moment later Luis came out and made his way across the floor in a hurry.",
        "A moment later Luis came out, crossing the floor in a hurry.",
        "A moment later Luis came out and hurried across the floor.",
        "A moment later Luis came out and crossed the floor.",
        "He wasn't wearing a hat.\n\nMy hand was still on the last chord when the lights went out.",
        "hurried across the floor",
        "crossed the floor",
        "Omit pace only if it conveys no instruction, danger, timing constraint or intention. Do not supply who switched the lights.",
        "lost",
        "committed signal",
        "Put the hat in the strong position, without a second stress on speed.",
        "Speed can carry threat or cause a listener to interpret the blackout as a response.",
        "My hand was still on the last chord",
    ),
    Pair(
        "06",
        "repetition",
        "There was no light on the stairs. I took an envelope from the mat and slid it under the door. Somebody on the other side turned it over and pushed it back.",
        "From the little inspection hole you could see the landing from the lift to the stairs.",
        "My sister could tell when I was afraid just by listening to me tell a story. Out came the last word again, on its own. Alone.",
        "I found the inspection hole by touch and put my eye to it. A little light came up from the street.",
        "The landing was empty. It was empty, completely empty.",
        "The landing was empty. Empty. I put it down twice for emphasis.",
        "The landing was empty. Empty.",
        "The landing was empty.",
        "I pushed the corner of the envelope under the door again and let go.\n\nOn the other side, a bolt slid back.",
        "Empty.",
        "The landing was empty.",
        "Remove a redundant narrator echo only if it records no distinct act or signal. Preserve every actual message and count.",
        "texture",
        "author lock",
        "Let the bolt answer the discovery without repeating the description.",
        "The repetition might be how fear sounds. A repeated message or two distinct acts could never be trimmed on this basis.",
        "a bolt slid back",
    ),
    Pair(
        "07",
        "narrative distance",
        "I have kept the minutes for the society for nine years. In all that time our president has been late twice. On both occasions the meeting was adjourned before she arrived.",
        "The president always said she preferred a plain account. I did my best to oblige her.",
        "My father used the same little apology before every criticism. I am ashamed to hear it in my own minutes.",
        "This year she arrived early, set a parcel in front of the treasurer and took the smaller of the two chairs on the platform.",
        "I thought it was, if I may be forgiven for expressing a personal opinion on the subject, a fine piece of theatre.",
        "A fine piece of theatre, I thought, if you'll forgive me.",
        "I thought it was, if you'll forgive me, a fine piece of theatre.",
        "I thought it was a fine piece of theatre.",
        "The parcel was empty. We thanked her for it by a show of hands.",
        "if you'll forgive me",
        "I thought it was",
        "Remove the courtesy aside. Preserve the narrator's ownership of the judgment and leave the president's motive open.",
        "texture",
        "author lock",
        "Let the contrast between a fine performance and an empty parcel work without interruption.",
        "Politeness can be the entire joke. A cleaner sentence may flatten the clerk’s voice.",
        "We thanked her for it by a show of hands.",
    ),
    Pair(
        "08",
        "summary around evidence",
        "The boys came to collect the wash on Tuesdays. The younger one did the carrying. The older one had a pencil behind each ear and could do the bill without taking either of them down.",
        "The two houses had been getting on better for a fortnight. We had even begun to lend each other small things again.",
        "Until that morning neither household had admitted that relations were improving. In the old days a penny over would have been an insult.",
        "My mother counted the money into the older boy's palm. He counted it back. She had given him a penny too much.",
        "She told him to keep the penny. This was an example of the way in which things were getting better between the two households.",
        "She told him to keep the penny. Such was the new ease between the houses.",
        "She told him to keep the penny. Things were getting better between the houses.",
        "She told him to keep the penny.",
        "He took a pencil down from behind his ear.\n\n“Do I put that on the bill?”",
        "Things were getting better between the houses.",
        "She told him to keep the penny.",
        "Leave the repeated relationship summary to the committed evidence and the penny. Keep the deliberate gift.",
        "elsewhere",
        "required outline",
        "Give the boy a chance to reply before the narrator comments.",
        "The summary may be the first sign that the change matters beyond a single afternoon.",
        "Do I put that on the bill?",
    ),
)
