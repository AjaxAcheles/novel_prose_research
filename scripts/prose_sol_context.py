#!/usr/bin/env python3
"""Original public-safe comprehension passage. All people, clubs and events are fictional."""

PREFIX = """On the morning of the sale I went to the Hall in my bicycle clips and found a fish on the piano. I ought to say at once that it was a paper fish, blue along the spine and pink about the gills. There was a wire hook in its mouth. The pianola roll beside it had instructions for a waltz, in French.

I put the fish on the ticket table and fetched the cash tin from the cupboard. Under the saucer for odd buttons lay a bronze seal about as long as my thumb. [TITLE] Its handle was shaped like a pear. Anyone on the ticket desk could use it to stamp the little certificates we issued with the lots. I took it out, breathed on its face and tried a print on the back of my hand.

Here was the first difficulty of the day. The pad had dried up. I knew there was a bottle of ink in the building, having paid the bill for it the previous Thursday. I knew too that it would have been put somewhere perfectly sensible by a person who would not be coming to the sale.

In the kitchen a row of empty milk bottles stood upside down on a [COLOR] towel. I turned them the right way up in case the ink was behind them. This made a little tune, rising from left to right. I tried it again from the other end. At the pantry door the chairman of the Hall committee cleared his throat.

“Looking for the ink,” I said.

“Any luck?”

“I can do the first few bars of the national anthem.”

He was a short man and had to stand on the bottom shelf of the dresser to look on top. He came down with a ball of string and a letter addressed to the last chairman but one. We left the letter where we found it. The string came in handy almost immediately.

A gust of wind had blown the side door wide open and a stack of programmes across the floor. We tied the door to a chair. By the time we had sorted the programmes into little heaps, the first members of the Kite Society were in the yard with a ladder and a bundle of bamboo. They called through the window to ask whether the roof would take a man.

The chairman said it would depend on the man. He went out to look at him. I went back to the ticket desk.

From there I had a good view of the things for sale. At the front stood the tall clock nobody could wind because the key had fallen through a crack in the stage. Behind the clock was a basket of tools, behind that a rocking horse and behind the horse a picture of the old bridge in winter. In the picture two small figures in red coats were skating under the arch. I had put in a bid for the picture before breakfast.

The woman who painted it had lived in the end house by the water. In summer she rented out boats by the hour. In winter, when she had the river to herself, she took her paints down to the landing and sat on an upturned boat. I remember how she used to tuck her brush behind her ear to warm the fingers of her painting hand against the side of her neck.

My brother and I were the skaters. That was my theory, anyway. We had red coats that winter and went under the bridge on the one afternoon the ice was thick enough. My brother said that half the children in town had red coats and the other half borrowed them. He had a way of making a perfectly good memory sound like a question in an arithmetic book.

There were people at the door now. We had advertised the sale for two, with viewing from twelve, and it was a quarter to eleven. A lady with a shopping trolley wanted to know if she might see the horses. I said there was only one. She asked if it was the sort with real hair.

I took her in. By then a boy was trying the high notes on the piano with one finger. The lady bent over the horse and lifted its tail. There were two round holes in the wood where a pair of wheels had once been fixed. She peered into one and gave a little cry.

“What have you got there?” I said.

She held out a black iron key. There was a piece of grey wool caught in the teeth.

The clock took some persuading. I was still turning the key when the chairman came in with the news that the roof had taken the man but the ladder had gone through the glass over the potting shed. We listened together to the sound of the clock getting up steam. It struck nine and a half.

“Near enough,” he said.

We put the key on a length of the string and tied it to the clock. I fetched the paper fish and hung it over the patch where the varnish had worn away. The lady with the trolley bought a programme, folded it into a fan and sat down in the front row to wait.

At noon a runner came from the print shop with a bottle wrapped in newspaper. The ink was blue. The bottle had been standing on the counter for a week, waiting for somebody to take it away."""

SCENE = """The first thing we sold was the basket. The buyer turned the tools out on the floor, took the basket by the handle and walked out. For a while all we could do was watch him go. Then everybody who had come for the tools began to call out prices.

I sat at the desk and wrote down the numbers. A hammer went for the price of a bus fare. A pair of pliers made enough to pay for a pane of glass. Three men bid for the same length of chain until the auctioneer held it up and showed them where the last link was open.

When a thing was paid for I wrote its name in the book and on a slip of paper. I pressed the bronze seal into the pad and stamped the slip. The print came out a little heavy on one side. I laid each slip on the windowsill until it was dry.

It was here that my brother found me. He had come straight from work and was eating a sandwich out of a twist of paper. He looked at the row of slips.

“Any chance of a receipt for the other half of this?” he said.

I moved the book so that he could sit on the corner of the table. He took a bite and looked over the heads of the bidders at the picture of the bridge.

“Have you seen the back of it?”

I hadn't. It was lot forty and we were only up to twelve. He wiped his fingers on his trousers and went round by the kitchen door. I saw him behind the auctioneer, lifting the picture down from its hook. He had to turn sideways to get it past the clock.

On the back somebody had pasted a cutting from the local paper. The glue had gone brown in streaks. There was a photograph of the river taken from the bridge and under it a list of names in small print. A corner of the cutting had come away and curled up like the toe of a slipper.

“Go on,” he said. “Read it.”

I found our names halfway down. They were in the wrong order. Below them were the names of six other children, all from the same street, all of us fined a penny apiece for going out on the ice after the warning bell.

The auctioneer called for a bid on the next lot. Somebody wanted change for a pound. My brother put his thumb on the loose corner of the cutting and held it flat while I counted out the coins.

“Still think that's us?” he asked.

There were crumbs of bread on his sleeve. I picked one off with a wet finger. He turned the picture round and we looked at the skaters again. One of them had fallen a little behind the other and was reaching out to catch the back of the other's coat.

“Put it back,” I said. “You'll have them all looking at it.”

He put the picture back on its hook. I went on writing out the slips. At the end of the afternoon I wiped the seal on a damp cloth and put it back in the tin under the saucer. There was a small blue mark on my wrist where my cuff had ridden up."""

TITLES = {
    "base": "The bronze seal belonged to the Kite Society.",
    "changed": "The bronze seal belonged to the Hall committee.",
    "cosmetic": "The bronze seal belonged to the Kite Society.",
    "absent": "There was a small scratch on the bronze seal.",
}


def version(k):
    return PREFIX.replace("[TITLE]", TITLES[k]).replace(
        "[COLOR]", "green" if k == "cosmetic" else "blue"
    ), SCENE
