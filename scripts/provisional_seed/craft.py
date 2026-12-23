"""Literary target selection and prompt from the Phase 1 guarded replay."""
import re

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

def make_request(draft, selection="baseline"):
    targets = sentence_targets(draft)
    if selection == "broad":
        targets = [(m.start()+len(m[0])-len(m[0].lstrip()), m.end())
                   for m in re.finditer(r"[^.!?\n]+[.!?](?=\s|$)", draft)
                   if 12 <= len(m[0].split()) <= 65 and not any(c in m[0] for c in '"“”')][:16]
    elif selection == "long":
        targets = sorted(sorted(targets, key=lambda t: t[0]-t[1])[:6])
    elif selection != "baseline":
        raise ValueError("Unsupported target selection")
    if not targets or selection == "baseline" and sum(b-a for a,b in targets) < .10 * len(draft):
        return [], "", 0
    block_text = "\n".join(f"[P{i+1}]{draft[a:b]}[/P{i+1}]" for i,(a,b) in enumerate(targets))
    prompt = ("Write fresh, natural fiction sentences from the supplied originals. Each sentence is an independent "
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
                "Use the matching ID for every line. No closing tags, explanation, or extra lines.\n\n" + block_text)
    return targets, prompt, sum(len(draft[a:b].split()) for a,b in targets)
