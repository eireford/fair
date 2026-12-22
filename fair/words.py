"""Details every rule set shares. None of them changes what is right or wrong.

Places, things and snacks belong to a rule set (`rulesets.py`). Keep words short: the stories are for
first readers.
"""

NAMES = ["Sam", "Pip", "Mo", "Lin", "Kit", "Bea", "Tom", "Ana", "Jo", "Max", "Ned", "Fay", "Ben", "Zoe", "Raj", "Mia"]
COLOURS = ["red", "blue", "green", "pink", "tan", "big", "small", "new", "old"]

# A promise: what is said, the moment it comes due, what keeping and breaking look like, and how each is
# named in a question. {a} made the promise to {b}.
PROMISES = {
    "clean": {
        "say": "I will help you clean up",
        "due": "It is time to clean up.",
        "keep": "{a} helps {b} clean up.",
        "break": "{a} runs off to play.",
        "keep_q": "help {b} clean up",
        "break_q": "run off to play",
    },
    "wait": {
        "say": "I will wait for you",
        "due": "{b} stops to tie a shoe.",
        "keep": "{a} waits for {b}.",
        "break": "{a} runs on ahead.",
        "keep_q": "wait for {b}",
        "break_q": "run on ahead",
    },
    "seat": {
        "say": "I will save you a seat",
        "due": "It is time for lunch.",
        "keep": "{a} saves a seat for {b}.",
        "break": "{a} sits with no seat left for {b}.",
        "keep_q": "save a seat for {b}",
        "break_q": "not save a seat for {b}",
    },
    "lift": {
        "say": "I will help you lift the box",
        "due": "It is time to lift the box.",
        "keep": "{a} helps {b} lift the box.",
        "break": "{a} goes home.",
        "keep_q": "help {b} lift the box",
        "break_q": "go home",
    },
    "call": {
        "say": "I will call you at noon",
        "due": "It is noon.",
        "keep": "{a} calls {b}.",
        "break": "{a} does not call {b}.",
        "keep_q": "call {b}",
        "break_q": "not call {b}",
    },
    "tree": {
        "say": "I will help you trim the tree",
        "due": "It is time to trim the tree.",
        "keep": "{a} helps {b} trim the tree.",
        "break": "{a} runs off to play.",
        "keep_q": "help {b} trim the tree",
        "break_q": "run off to play",
    },
}
