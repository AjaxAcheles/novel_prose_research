"""Validate publisher schemas before creating any research view."""

from .registry import require, canonical
from .isolation import fingerprint

LAMP = dict.fromkeys("original_id paragraph1 paragraph2 reference_preference sample_type text_input output id".split(), str)
WPB = dict(prompt=str, prompt_id=str, tag=str, chosen=dict, rejected=dict)
ANSWER = dict(response=str, score=int, model=str, completion_tokens=int, prompt_tokens=int, word_len=int)


def fields(obj, schema):
    require(type(obj) is dict and obj.keys() == schema.keys() and
            all(type(obj[key]) is kind for key, kind in schema.items()), "schema drift")


def normalize(asset, records):
    source = asset["source"]
    require(type(records) is list and records, "missing rows")
    for index, raw in enumerate(records):
        if source == "lamp":
            fields(raw, LAMP)
            require(raw["sample_type"] == "lamp-test" and raw["reference_preference"] in ("1", "2"),
                    "unexpected LAMP label")
            sides = [raw["paragraph1"], raw["paragraph2"]]
            preference = int(raw["reference_preference"]) - 1
            key = raw["id"]
            prompt = None  # original_id is constant in this release
        elif source == "wpb":
            fields(raw, WPB)
            for name in ("chosen", "rejected"):
                fields(raw[name], ANSWER)
            require(raw["chosen"]["score"] > raw["rejected"]["score"], "invalid score order")
            sides = [raw[name]["response"] for name in ("chosen", "rejected")]
            preference = 0
            key = str(index)
            prompt = raw["prompt"]
            require(prompt.strip() and raw["prompt_id"].strip(), "missing prompt")
        else:
            raise ValueError("no approved adapter")
        require(key and all(text.strip() for text in sides), "empty record")
        yield dict(id=fingerprint(canonical([asset["sha256"], key])), source=source,
                   asset=asset["sha256"], upstream_id=key, partition="eval", sides=sides,
                   preference=preference, prompt=prompt, prompt_id=raw.get("prompt_id"),
                   tag=raw.get("tag"), parents=[])


def professional_test(asset, records):
    """Only paired professional edits from the official test split. IDs repeat."""
    from collections import Counter
    from .isolation import tokens

    require(Counter(r["data-split"] for r in records) ==
            {"train": 1000, "validation": 67, "test": 215}, "LAMP inventory drift")
    partitions = {}
    for index, row in enumerate(records):
        split = row["data-split"]
        for field in ("instruction", "id", "type", "editor", "source", "preedit", "postedit"):
            require(isinstance(row[field], str) and row[field].strip(), "missing LAMP field")
        for field in ("instruction", "preedit", "postedit"):
            key = ("prompt" if field == "instruction" else "text", " ".join(tokens(row[field])))
            require(partitions.setdefault(key, split) == split, "cross-split professional pair")
        require(isinstance(row["fine_grained_edits"], list), "invalid annotations")
        for edit in row["fine_grained_edits"]:
            fields(edit, dict.fromkeys(("originalText", "editedText", "categorization"), str))
        if split != "test":
            continue
        record = str(index)
        yield dict(id=fingerprint(canonical([asset["sha256"], record])), source="lamp",
                   asset=asset["sha256"], upstream_id=record, partition="eval",
                   sides=[row["postedit"], row["preedit"]], preference=0,
                   direction="professional_edit_proxy", prompt=row["instruction"],
                   tag=row["type"], parents=[])
