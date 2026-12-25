"""Offline linguistic features for the B1.5 experiment only. No production imports."""
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
import subprocess

# Pinned English EWT parser already on disk. Import native code only in a
# private, networkless namespace with the model and three package files.
FILES = {
    "english-ewt.udpipe": "784bd0fa85e3d831fd02a55290d0acfd05c953159dc38cc33d52e1b28add9957",
    "vendor/ufal/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "vendor/ufal/udpipe/__init__.py": "14b2d5b8b5c7904db3aaebaad45648c5e3dc822ee2d68aa298cb5a9ee62e1f0f",
    "vendor/ufal/udpipe/_udpipe.cpython-312-x86_64-linux-gnu.so":
        "3052f88cf820babd2f3ef6237db4aed58160f7857d9ced9dd75c3a5b0cdec40e",
}
PARSER = """
import json, sys, resource
resource.setrlimit(resource.RLIMIT_CPU,(90,91))
resource.setrlimit(resource.RLIMIT_AS,(2**31,2**31))
sys.path.insert(0, '/vendor')
from ufal.udpipe import Model, Pipeline, ProcessingError
model = Model.load('/english-ewt.udpipe')
if not model:
    raise ValueError('Model unavailable')
parser = Pipeline(model,'tokenize',Pipeline.DEFAULT,Pipeline.DEFAULT,'conllu')
for entry in sys.stdin:
    error = ProcessingError()
    data = parser.process(json.loads(entry), error)
    if error.occurred():
        raise RuntimeError('UDPipe failed')
    print(json.dumps(data))
"""


@dataclass(frozen=True)
class Token:
    index: int
    word: str
    lemma: str
    pos: str
    tag: str
    head: int
    relation: str


def parse(texts):
    from scripts.candidate_isolation import _namespace
    from scripts.prose_common import RUNS
    base = (RUNS/"novel_prose/cx-48383917de5c/round-000001/cycle-0001-proposal-01"
            "/sandbox_candidate/artifacts")
    cmd = _namespace()
    for rel, expected in FILES.items():
        p = base / rel
        if p.is_symlink() or hashlib.sha256(p.read_bytes()).hexdigest() != expected:
            raise RuntimeError("Offline parser artifact mismatch")
        cmd += ["--ro-bind", str(p), "/"+rel]
    cmd += ["/usr/bin/python3", "-IB", "-c", PARSER]
    unique = list(dict.fromkeys(texts))
    result = subprocess.run(cmd, env={}, input="".join(json.dumps(t)+"\n" for t in unique),
                            text=True, capture_output=True, timeout=120, check=True)
    docs = {}
    for text, line in zip(unique, result.stdout.splitlines(), strict=True):
        sentences = []
        for block in json.loads(line).strip().split("\n\n"):
            tokens = []
            for row in block.splitlines():
                fields = row.split("\t")
                if fields[0].isdigit():
                    i, word, lemma, pos, tag, _, head, relation, _, _ = fields
                    tokens.append(Token(int(i), word, lemma.casefold(), pos, tag, int(head), relation))
            if tokens:
                sentences.append(tokens)
        if not sentences:
            raise RuntimeError("Empty linguistic analysis")
        docs[text] = sentences
    return docs


def capital_forms(text, doc):
    """Ignore ordinary opening capitals only, preserving original span offsets."""
    characters = list(text)
    names = []
    cursor = 0
    for sentence in doc:
        opening = True
        for token in sentence:
            start = text.find(token.word, cursor)
            if start < 0:
                raise ValueError("Tokenizer alignment failed")
            cursor = start + len(token.word)
            if token.pos == "PUNCT":
                continue
            if token.word[0].isupper():
                if token.pos == "PROPN" or (len(token.word) > 1 and token.word.isupper()):
                    names.append(token.word)
                elif opening:
                    characters[start] = characters[start].lower()
            opening = False
    return "".join(characters), names


NEG = {"no", "not", "never", "nothing", "neither", "nor", "nobody", "without", "nowhere"}
HEDGES = set("seem appear suspect believe guess assume imagine possibly probably apparently "
             "likely uncertain unclear perhaps maybe presumably supposedly almost nearly".split())
LINKS = set("before after until unless because instead despite then later first".split())
NUMBERS = set(("zero one two three four five six seven eight nine ten eleven twelve thirteen "
               "fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty "
               "sixty seventy eighty ninety hundred thousand million billion once twice").split())


def anchors(doc):
    """Conservative diagnostics. No claim of semantic entailment."""
    signals = defaultdict(list)
    by_predicate = defaultdict(list)
    for sentence in doc:
        for t in sentence:
            head = sentence[t.head-1] if t.head else t
            word = t.word.casefold().replace("’", "'")
            if word in NEG or word == "n't":
                signals["negation"].append(("not" if word == "n't" else word, head.lemma))
            if t.tag == "MD" or t.lemma in HEDGES:
                signals["uncertainty"].append(t.lemma if t.tag != "MD" else word)
            if word in LINKS:
                signals["logic"].append(word)
            if t.pos == "NUM" or word in NUMBERS:
                signals["quantity"].append((word, head.lemma))
            if t.tag in ("VBD", "VBP", "VBZ"):
                verb = head if t.pos == "AUX" else t
                signals["tense"].append("past" if t.tag == "VBD" else "present")
                by_predicate[verb.lemma].append(signals["tense"][-1])
            if t.relation.split(":")[0] in ("nsubj", "obj", "iobj", "obl") and t.pos in (
                    "PROPN", "PRON", "NOUN"):
                signals["roles"].append((t.relation, t.lemma, head.lemma))
    return signals, by_predicate


def factual_flags(left, right):
    a, x = anchors(left)
    b, y = anchors(right)
    flags = [key for key in ("negation", "uncertainty", "quantity", "logic") if a[key] != b[key]]
    # Compare roles on shared predicates, allowing lexical changes elsewhere.
    common = {p for _, _, p in a["roles"]} & {p for _, _, p in b["roles"]}
    def roles(signals):
        return [(r, n, p) for r, n, p in signals["roles"] if p in common]
    if roles(a) != roles(b):
        flags.append("roles")
    if set(a["tense"]) != set(b["tense"]) or any(x[p] != y[p] for p in x.keys() & y.keys()):
        flags.append("tense")
    return flags
