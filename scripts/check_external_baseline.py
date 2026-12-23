"""Phase 1 free writer baseline. Generate story revisions; judge only with Codex."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
import os
import re
import difflib

from harness2.benchmarks.novel_prose import NovelProseAdapter
from sandbox.rewrite_tools import beat_span, boundary_context
from sandbox.edit_policy import tagged_blocks
from scripts import evolution, writer_providers as providers
from scripts.candidate_isolation import CodexJudge
from scripts.diversity import audit_corpus
from scripts.evaluate_prose import constraints, evaluate, preferences
from scripts.prose_common import RUNS, read_json, write_json
from scripts.reconstruction_pilot import private_directory

ROUTES = {
    "nvidia/moonshotai/kimi-k3.1-pro": (
        "https://integrate.api.nvidia.com/v1/chat/completions", "NVIDIA_API_KEY",
        "https://build.nvidia.com/moonshotai/kimi-k3_1-pro/build"),
    "nvidia/thinkingmachines/inkling-2-small": (
        "https://integrate.api.nvidia.com/v1/chat/completions", "NVIDIA_API_KEY",
        "https://build.nvidia.com/thinkingmachines/inkling-2-small"),
    "nvidia/minimaxai/minimax-m3.1-flash": (
        "https://integrate.api.nvidia.com/v1/chat/completions", "NVIDIA_API_KEY",
        "https://build.nvidia.com/minimaxai/minimax-m3.1-flash"),
    "nvidia/z-ai/glm-5.3-flash": (
        "https://integrate.api.nvidia.com/v1/chat/completions", "NVIDIA_API_KEY",
        "https://build.nvidia.com/z-ai/glm-5-3-flash/build"),
    "nvidia/nvidia/nemotron-3-ultra-550b-a55b": (
        "https://integrate.api.nvidia.com/v1/chat/completions", "NVIDIA_API_KEY",
        "https://build.nvidia.com/nvidia/nemotron-3-ultra-550b-a55b/build"),
    "cline/google/gemma-4-26b-a4b-it:free": ("https://api.cline.bot/api/v1/chat/completions", "CLINE_API_KEY",
                               "https://docs.cline.bot/getting-started/cline-provider"),
    "cline/z-ai/glm-5.3:free": ("https://api.cline.bot/api/v1/chat/completions", "CLINE_API_KEY",
                               "https://docs.cline.bot/getting-started/cline-provider"),
    "nvidia/nvidia/nemotron-3.5-lightning-30b-a3b": (
        "https://integrate.api.nvidia.com/v1/chat/completions", "NVIDIA_API_KEY",
        "https://build.nvidia.com/nvidia/nemotron-3.5-lightning-30b-a3b/build"),
}


def request(inputs, strategy="context"):
    draft = inputs["ai_draft"]
    if strategy in ("sentence-blocks", "sentence-alternatives", "structural-paraphrase", "few-shot-recast"):
        targets = sentence_targets(draft)
        if strategy in ("sentence-alternatives", "structural-paraphrase", "few-shot-recast") and sum(b-a for a,b in targets) < .10 * len(draft):
            targets = []
        if not targets:
            return (0, len(draft)), "", 0
        block_text = "\n".join(f"[P{i+1}]{draft[a:b]}[/P{i+1}]" for i,(a,b) in enumerate(targets))
        prompt = (
            "Write a complete alternative for each selected fiction sentence or short passage. "
            "Improve direct narrative action and natural sentence rhythm. Restructure awkward, explanatory wording "
            "into fluent fiction using exactly the facts and perceptions already expressed. Keep actors, actions, "
            "specific objects, chronology, uncertainty, tense, and viewpoint unchanged. Preserve names, numbers, "
            "and deliberate style. For polished lines, use the original. For mechanical lines, alter sentence "
            "structure substantially where appropriate. Return all tagged passages in the same order; each must "
            "have its original opening and closing tag. No commentary or untagged prose.\n\n" + block_text
        )
        if strategy == "sentence-alternatives":
            prompt = prompt.replace("For polished lines, use the original. For mechanical lines, alter sentence structure substantially where appropriate.",
                                    "Each supplied line has been selected as a possible craft defect. Write a distinct alternative sentence, retaining its exact meaning. Focus on syntax, rhythm and immediacy; avoid merely changing punctuation.")
        if strategy == "structural-paraphrase":
            prompt = (
                "Create a fresh literary paraphrase for each labeled source sentence. "
                "Recast the clause structure and phrasing so the prose feels less report-like and more immediate. "
                "Use only facts and perceptions stated in the source. Preserve the actor, action, object, names, "
                "tense, viewpoint, specificity, uncertainty and any causal relation. Keep length similar. "
                "For each ID output one single line [P1] followed by the complete newly phrased sentence. "
                "Use the original ID, one per line. No explanations.\n\n" + block_text
            )
        if strategy == "few-shot-recast":
            prompt = (
                "Write fresh, natural fiction sentences from the supplied originals. Each sentence is an independent "
                "line-edit exercise. Recast the syntax and use a genuinely different sentence opening wherever possible, "
                "while keeping the exact dramatic information. Here are examples using unrelated fictional text:\n"
                "Source: Rina notices that the blue kettle is rattling on the stove and realizes that the water has boiled.\n"
                "Revision: The blue kettle rattles on the stove, and Rina realizes the water has boiled.\n"
                "Source: The fact that the door had been locked again made him suspect that somebody had returned.\n"
                "Revision: Someone might have returned, he suspected, because the door was locked again.\n"
                "Source: Jae had no way of knowing whether his sister had arrived, so he decided to wait beside the car.\n"
                "Revision: Unsure whether his sister had arrived, Jae decided to wait beside the car.\n"
                "Apply this operation to the labeled originals: preserve the subject, every distinct action, "
                "dialogue meaning, tense, perspective, facts and uncertainty. Do not invent anything. "
                "Return exactly one line per source ID in this format: [P1] New sentence. "
                "Use the matching ID for every line. No closing tags, explanation, or extra lines.\n\n" + block_text
            )
        return (0, len(draft)), prompt, sum(len(draft[a:b].split()) for a,b in targets)
    start, end = (0, len(draft)) if strategy in ("whole-scene", "bounded-line") else beat_span(draft)
    passage = draft[start:end]
    before, after = boundary_context(draft, start, end, inputs["context_before"], inputs["context_after"])
    count = len(passage.split())
    prompt = (
        "You are a fiction line editor. Return the complete edited passage only. "
        "If it already reads as effective fiction, reproduce it verbatim. "
        "Otherwise revise the flat or mechanical sentences so they feel like immediate experience, using sentence rhythm, "
        "syntax, and the passage's existing concrete actions and perceptions. Preserve the narrator and tense. "
        "Keep all dialogue verbatim, all names, locations, actions, objects, quantities, motives, uncertainty, and order. "
        "Every factual clause in the original must survive, with the same actor and meaning. "
        "Do not add gestures, sensations, thoughts, causal explanations, or facts that the passage does not explicitly state. "
        "Avoid substituting an invented specific for a generic detail. Retain deliberately unusual diction and repetition. "
        f"Keep approximately {count} words, close to the original length. "
        "Before returning the passage, silently compare each revised sentence to the source and restore any changed fact. "
        "The surrounding context is for continuity only. Output exclusively the passage, no commentary or markup.\n"
        f"Before: {before}\nAfter: {after}\nPassage:\n{passage}"
    )
    if strategy in ("source-only", "active-edit"):
        prompt = (
            "Revise only the fiction inside SOURCE below. Return the entire SOURCE passage, and nothing else. "
            "Keep each paragraph and every distinct event in its original order. Preserve every noun naming a specific "
            "person, place, object or action; keep all dialogue exactly as written. Preserve viewpoint, tense and uncertainty. "
            "Where the passage tells the reader what an action means or reads like a report, improve sentence structure "
            "and rhythm to present the same information directly through the narrator's voice. Use only the actions, "
            "perceptions and thoughts already stated. Avoid new gestures, descriptions, motives, or interpretations. "
            "Avoid wholesale deletion, continuation or summary. If the prose is already effective in its own voice, "
            "copy it exactly. Otherwise make meaningful structural improvements where warranted. "
            f"Keep about {count} words. Do not include the SOURCE markers.\n\n"
            f"<SOURCE>\n{passage}\n</SOURCE>"
        )
    if strategy == "active-edit":
        prompt = prompt.replace("If the prose is already effective in its own voice, copy it exactly. Otherwise make meaningful structural improvements where warranted.",
            "Use a deliberate craft edit: recast summary-like sentences, vary sentence openings, move the viewpoint closer to already stated action, and reshape clause rhythm without altering facts. If a sentence is working, keep it; if several sentences sound procedural or reportorial, rewrite those sentences substantially. Preserve distinctive deliberate voice. Leave a genuinely polished passage unchanged.")
    if strategy in ("whole-scene", "bounded-line"):
        prompt = (
            "You are revising an existing fiction scene for publication. Rewrite the full scene. "
            "Improve flat, explanatory or report-like narration through more direct sentence structure, rhythm and viewpoint. "
            "Keep every event, statement, dialogue line, fact, specific detail, viewpoint and chronological sequence exactly equivalent. "
            "Never invent actions, dialogue, thoughts or sensations. Preserve the narrator's distinctive voice and any intentional roughness. "
            "An already effective scene may be returned verbatim. For a flat draft, revise multiple sentences substantially "
            "while keeping all its information intact. Avoid summarizing or continuing the scene. "
            f"Return approximately {count} words, only the revised scene, no commentary.\n\n"
            f"<SOURCE>\n{passage}\n</SOURCE>"
        )
    if strategy == "bounded-line":
        prompt = (
            "Copy the fiction scene below, editing selected weak sentences as a careful line editor. "
            "Preserve every paragraph break and exactly the same number of paragraphs. "
            "Keep strong sentences verbatim. Where the language is awkward or report-like, revise the sentence "
            "to read naturally in its existing voice, using the same information and detail. "
            "Prefer local changes to sentence structure and phrasing. Leave dialogue, names, specific facts, "
            "events, and their order unchanged. Do not replace or summarize the entire paragraph. "
            "Make each changed sentence a complete replacement that expresses the same facts. "
            "Copy the full scene including untouched paragraphs. Output prose only. "
            f"Approximately {count} words.\n\n<SOURCE>\n{passage}\n</SOURCE>"
        )
    return (start, end), prompt, count


def sentence_targets(text):
    """Choose potentially mechanical narration by generic source features."""
    candidates = []
    pattern = re.compile(r"[^.!?\n]+[.!?](?=\s|$)")
    report = re.compile(r"\b(?:narrator|explains?|describes?|indicates?|acknowledges?|reflects?|realizes?|notices?|observes?|recognizes?|suggests?|remembers?|considers?|contemplates?|decides?|figures?|feels?|understands?|concludes?|recounts?|mentions?|expresses?)\b",re.I)
    for m in pattern.finditer(text):
        before = m.group()
        start = m.start()+len(before)-len(before.lstrip())
        end=m.end()
        piece=text[start:end]
        n=len(piece.split())
        if n < 12 or n > 65 or any(c in piece for c in ('"', '“', '”')):
            continue
        hits=len(report.findall(piece))
        if hits or n>=25 and re.search(r",\s*(?:giving|leaving|making|suggesting|indicating|allowing|causing|revealing|reflecting|knowing|feeling)\b",piece,re.I):
            candidates.append((hits*100+n,start,end))
    chosen=sorted(candidates,reverse=True)[:16]
    return sorted((start,end) for _,start,end in chosen)


def protected_sentence_anchors(original, replacement):
    """Reject new proper-name tokens and lost explicitly qualified observations."""
    def proper_tokens(text):
        tokens = list(re.finditer(r"\b[A-Z][a-z]+(?:['’]s)?\b", text))
        return {match[0].casefold() for match in tokens if match.start() > 0}
    original_words = set(re.findall(r"\b[\w’'-]+\b", original.casefold()))
    if any(name not in original_words for name in proper_tokens(replacement)):
        return False
    replacement_words = set(re.findall(r"\b[\w’'-]+\b", replacement.casefold()))
    if any(name not in replacement_words for name in proper_tokens(original)):
        return False
    qualifiers = re.compile(
        r"\b(?:[a-z]+-(?:looking|seeming|ish)|apparently|seem(?:s|ed|ing)?|"
        r"may|might|could|possibly|probably|perhaps|likely|supposedly|almost|approximately|"
        r"around|roughly|about|uncertain|unclear|suspect(?:s|ed|ing)?|"
        r"imagine(?:s|d)?|guess(?:es|ed)?|assume(?:s|d)?|believe(?:s|d)?)\b", re.I)
    required = {m[0].casefold() for m in qualifiers.finditer(original)}
    retained = {m[0].casefold() for m in qualifiers.finditer(replacement)}
    return required <= retained


def recover_sentence_blocks(source, response):
    spans=sentence_targets(source)
    targets={f"P{i+1}": (a,b) for i,(a,b) in enumerate(spans)}
    replacements=list(tagged_blocks(response,targets))
    if not replacements:
        # A separate one-line-per-ID protocol is unambiguous when every line
        # contains one unique original ID, with no extra untagged material.
        lines=[line.strip() for line in response.splitlines() if line.strip()]
        matches=[re.fullmatch(r"\[(P\d+)\]([^\[\]]+)",line) for line in lines]
        if all(matches) and len(matches)==len(targets):
            keys=[match[1] for match in matches]
            if len(set(keys))==len(keys) and set(keys)==set(targets):
                replacements=[(targets[match[1]],match[2].strip()) for match in matches]
    if targets and not replacements:
        raise ValueError("No complete, uniquely source-bound sentence responses")
    for (start,end),replacement in sorted(replacements,key=lambda item: item[0][0],reverse=True):
        original=source[start:end]
        if not .70 <= len(replacement.split()) / max(1,len(original.split())) <= 1.30:
            continue
        if re.findall(r"\b\d+(?:[.,]\d+)?\b",original) != re.findall(r"\b\d+(?:[.,]\d+)?\b",replacement):
            continue
        if not protected_sentence_anchors(original, replacement):
            continue
        source=source[:start]+replacement+source[end:]
    return source


def recover_paragraphs(source, revision):
    """Retain only aligned, modest paragraph edits; preserve dialogue and numbers."""
    def split(text):
        return re.split(r"(\n\s*\n)", text)
    original, changed = split(source), split(revision)
    if len(original) != len(changed):
        return source
    for i in range(0, len(original), 2):
        before, after = original[i], changed[i]
        if not before.strip() or not after.strip():
            continue
        ratio = 1 - difflib.SequenceMatcher(None,before,after,autojunk=False).ratio()
        length = len(after.split()) / max(1,len(before.split()))
        if not .80 <= length <= 1.20 or not .025 <= ratio <= .40:
            continue
        anchors = r'“[^”]*”|"[^"]*"|\b\d+(?:[.,]\d+)?\b'
        if re.findall(anchors,before) != re.findall(anchors,after):
            continue
        original[i] = after
    return "".join(original)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private", required=True)
    parser.add_argument("--model", choices=ROUTES, action="append", required=True)
    parser.add_argument("--generate-only", action="store_true")
    parser.add_argument("--replay", type=Path, help="Replay a single model from saved private replies")
    parser.add_argument("--strategy", choices=("context", "source-only", "active-edit", "whole-scene", "bounded-line", "sentence-blocks", "sentence-alternatives", "structural-paraphrase", "few-shot-recast"), default="context")
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=.4)
    args = parser.parse_args()
    adapter = NovelProseAdapter()
    tasks = evolution.stratified(adapter, adapter.tasks("dev"), 0)
    cases = [(task, *request(adapter.inputs(task), args.strategy)) for task in tasks]
    # Private manifest and raw provider output. Public report contains aggregate outcomes only.
    private = private_directory(Path(args.private))
    now = datetime.now(timezone.utc)
    routes = {}
    for model in args.model:
        endpoint, key, terms = ROUTES[model]
        # A static catalog entry alone cannot certify a free endpoint.
        if not args.replay and model != providers.LIGHTNING:
            routes[model] = providers.route_for(model, "pilot", providers.fingerprint(["", cases[0][2]]))
            continue
        if args.replay:
            routes[model] = read_json(args.replay.parent / "routes.json")[model]
            if routes[model]["approved_payloads"] != [providers.fingerprint(["", p]) for _, _, p, _ in cases]:
                raise ValueError("Replay prompt hashes differ")
            continue
        proof = providers.verify_lightning()
        routes[model] = dict(pricing_page_sha256=proof, endpoint=endpoint, key_env=key, model_id=model.split("/", 1)[1],
                            upstream=model.split("/",1)[0], revision="catalog-pinned model ID", zero_cost=True,
                            training_retention_accepted=True, terms=terms, retention="User accepted provider training and retention",
                            verified_at=now.isoformat(), expires_at=(now+timedelta(days=1)).isoformat(),
                            purposes=["pilot"], approved_payloads=[providers.fingerprint(["", prompt])
                                                                   for _, _, prompt, _ in cases])
    if args.replay:
        if len(args.model)!=1:
            raise ValueError("Replay requires a single model")
        prior = read_json(args.replay.parent / "routes.json").get(args.model[0], {})
        if prior.get("approved_payloads") != routes[args.model[0]]["approved_payloads"]:
            raise ValueError("Replay prompt hashes differ")
    manifest = private / "routes.json"
    write_json(manifest, routes)
    os.environ["NOVEL_PROSE_VERIFIED_ROUTES"] = str(manifest)

    def generate(model):
        identity = providers.fingerprint([model, cases, args.temperature, adapter.judge_model, preferences(), providers.fingerprint(Path(providers.__file__).read_text()), providers.fingerprint(Path(__file__).read_text())])
        root = private_directory(private / identity[:16])
        public = RUNS / "reconstruction-pilots" / ("external-baseline-" + identity[:16])
        print(model, public, flush=True)
        for index, (task, span, prompt, count) in enumerate(cases):
            path = root / f"{index}.json"
            if path.exists():
                continue
            write_json(path, {"status": "pending"})
            try:
                draft = adapter.scene(task)["ai_draft"]
                if args.replay:
                    answer=read_json(args.replay / f"{index}-response.json")["response"]
                else:
                    answer = (providers.external_complete(model, prompt, purpose="pilot", target_words=count,
                                                     timeout=args.timeout, audit=root / f"{index}-transport.json", temperature=args.temperature)
                          if prompt else draft)
                start, end = span
                write_json(root / f"{index}-response.json", {"response": answer})
                replacement = answer.strip()
                if args.strategy in ("sentence-blocks", "sentence-alternatives", "structural-paraphrase", "few-shot-recast") and prompt:
                    replacement = recover_sentence_blocks(draft, replacement)
                if args.strategy == "bounded-line":
                    replacement = recover_paragraphs(draft[start:end], replacement)
                rewritten = draft[:start] + replacement + draft[end:]
                result = dict(rewritten_text=rewritten, llm_calls=int(bool(prompt)), local_cpu_seconds=0,
                              runtime_error="", budget_exceeded=False, rewrite_model=model)
                write_json(path, {"status": "generated", "result": result})
                print(model, index, "generated", flush=True)
            except (RuntimeError, ValueError) as exc:
                reason = str(exc) if isinstance(exc, (providers.RouteBlocked, ValueError)) else type(exc).__name__
                write_json(path, {"status": "failed", "reason": reason})
                print(model, index, reason, flush=True)
                if any(token in reason for token in ("HTTP 401", "HTTP 402", "HTTP 403", "HTTP 404", "HTTP 429", "nonzero cost", "wall-clock deadline", "External request failed: timeout")):
                    break
        return model, root, public

    with ThreadPoolExecutor(max_workers=min(2, len(args.model))) as pool:
        generated = list(pool.map(generate,args.model))
    for model, root, public in generated:
        prepared = []
        for index, (task, _, _, _) in enumerate(cases):
            path = root / f"{index}.json"
            record = read_json(path) if path.exists() else {"status": "unissued"}
            scene = adapter.scene(task)
            result = record.get("result")
            prepared.append((index, task, scene, result, record.get("status"), record.get("reason")))
        valid = [(task, scene, result) for _, task, scene, result, _, _ in prepared if result and not constraints(scene,result)]
        diversity = audit_corpus([{"scene_id": task,"book_id": scene["metadata"]["book_id"],
                                  "draft": scene["ai_draft"],"rewrite": result["rewritten_text"],
                                  "quality_tier": scene["quality_tier"],
                                  "context": (scene.get("context_before") or "")+"\n"+(scene.get("context_after") or "")}
                                 for task,scene,result in valid])
        judge = CodexJudge(adapter.judge_model, audit=root/"judges",timeout=args.timeout)
        rows=[]
        for index,task,scene,result,status,reason in prepared:
            row={"index":index,"tier":scene["quality_tier"],"status":status}
            if reason:
                row["reason"]=reason
            if result:
                row["edit_ratio"]=evolution._edit_ratio(scene["ai_draft"],result["rewritten_text"])
                errors=constraints(scene,result)
                verdict_path=root/f"{index}-verdict.json"
                if errors:
                    row["gate"]="constraints"
                elif verdict_path.exists():
                    verdict=read_json(verdict_path)
                    row.update(gate=verdict["gate"],quality_delta=verdict.get("quality_delta"),
                               material_win=verdict.get("comparisons",{}).get("draft",{}).get("material_win",False),
                               craft_losses=verdict.get("comparisons",{}).get("draft",{}).get("losses",[]),
                               votes=len(verdict.get("comparisons",{}).get("draft",{}).get("votes",[])))
                else:
                    row["gate"]="unjudged"
            rows.append(row)
        def report():
            controls=[r for r in rows if r["tier"]=="strong"]
            qualifying=sum(r["tier"]!="strong" and r.get("gate")=="passed" and r.get("edit_ratio",0)>=.03
                           and r.get("votes")==2 for r in rows)
            passed=(len(valid)==6 and qualifying>=2 and diversity["passed"] and len(controls)==1
                    and controls[0].get("gate")=="passed" and controls[0].get("quality_delta",0)>=0
                    and not controls[0].get("craft_losses"))
            write_json(public/"summary.json",dict(model=model,valid_executions=len(valid),qualifying=qualifying,
                       diversity_passed=diversity["passed"],passed=passed,rows=rows))
        report()
        if args.generate_only:
            continue
        for index,task,scene,result,status,reason in prepared:
            row=rows[index]
            if row.get("gate")!="unjudged":
                continue
            if row["tier"] != "strong" and row.get("edit_ratio", 0) < .03 and row.get("edit_ratio", 0) != 0:
                row["gate"] = "skipped"
                row["reason"] = "minimum_edit"
                report()
                continue
            try:
                verdict=evaluate(scene,result,scene["ai_draft"],judge,label=f"baseline-{index}",seed=task,
                                 calibration=preferences(),include_gold=False,always_swap=True)
                write_json(root/f"{index}-verdict.json",verdict)
                row.update(gate=verdict["gate"],quality_delta=verdict.get("quality_delta"),
                           material_win=verdict.get("comparisons",{}).get("draft",{}).get("material_win",False),
                               craft_losses=verdict.get("comparisons",{}).get("draft",{}).get("losses",[]),
                           votes=len(verdict.get("comparisons",{}).get("draft",{}).get("votes",[])))
                print(model,index,row["gate"],row.get("quality_delta"),flush=True)
            except (RuntimeError,ValueError) as exc:
                row["judge_error"]=type(exc).__name__
            report()
        print(model, "report",public/"summary.json",flush=True)


if __name__=="__main__":
    main()
