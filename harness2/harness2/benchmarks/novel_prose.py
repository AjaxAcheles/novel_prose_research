"""Novel scene infilling behind the Harness2 benchmark adapter contract."""
from __future__ import annotations

import json
import re
import shutil
import sys
from dataclasses import dataclass, replace
from pathlib import Path

from .. import config
from ..core.spec import BenchPrompts, BenchSpec, resolve_channel_model
from ..substrate.codex import CODEX_SURFACE

PROSE_SURFACE = replace(
    CODEX_SURFACE, name="novel_prose", always_on=("pipeline.py",), hooks_file=None,
    stubs=(), compile_skill_scripts=False,
)


@dataclass(frozen=True)
class ProseSubstrate:
    name: str

    def surface(self):
        return PROSE_SURFACE


def workspace() -> Path:
    root = config.NOVEL_PROSE_WORKSPACE
    if not (root / "sandbox" / "pipeline.py").is_file():
        raise config.ConfigError(f"Novel-prose sandbox not found under {root}")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


class NovelProseAdapter:
    def __init__(self, *, substrate: str = "cx", split_file: Path | None = None, benchmark_version=None, rewrite_research=False):
        if split_file is not None:
            raise config.ConfigError("novel_prose uses the finalized dev/test manifest")
        if substrate != "cx":
            raise config.ConfigError("novel_prose requires --substrate cx")
        root = workspace()
        self.rewrite_research = rewrite_research
        if rewrite_research:
            # No provider, mixed manifest, scoring namespace or promotion state.
            self.root = root
            self.benchmark_version = "challenge-v2"
            self._catalog = {}
            self._scenes = {}
            return
        from scripts.local_rewriter import DEFAULT_MODEL
        from scripts.writer_providers import model_names

        self.executor_model = config.env("NOVEL_PROSE_EXECUTOR_MODEL", DEFAULT_MODEL)
        try:
            model_names(self.executor_model)
        except ValueError as exc:
            raise config.ConfigError("NOVEL_PROSE_EXECUTOR_MODEL requires a local Ollama pool or a qualified external route") from exc
        self.judge_model = config.env("NOVEL_PROSE_JUDGE_MODEL", "codex_cli/gpt-6.2-sol")
        self.proposer_model = config.env("NOVEL_PROSE_PROPOSER_MODEL", "codex_cli/gpt-6.2-sol")
        for role, model in (("JUDGE", self.judge_model), ("PROPOSER", self.proposer_model)):
            if not model.startswith("codex_cli/") or not model.split("/", 1)[1].strip():
                raise config.ConfigError(f"NOVEL_PROSE_{role}_MODEL must be codex_cli/<model>")
        proposer = resolve_channel_model(*self.proposer_model.split("/", 1))
        self.substrate = ProseSubstrate(substrate)
        self.data = root / "benchmark_data"
        self.benchmark_version = benchmark_version or config.env("NOVEL_PROSE_BENCHMARK_VERSION", "original")
        self.derived = None
        if self.benchmark_version != "original":
            from scripts.challenge_benchmark import VERSION, DIRECTORY, HUMAN_CONTROL_VERSION, HUMAN_CONTROL_DIRECTORY
            from scripts.prose_common import read_json
            directories = {VERSION: DIRECTORY, HUMAN_CONTROL_VERSION: HUMAN_CONTROL_DIRECTORY}
            if self.benchmark_version not in directories:
                raise config.ConfigError("Unknown novel-prose benchmark version")
            self.derived_directory = directories[self.benchmark_version]
            self.derived = read_json(self.derived_directory / "manifest.json")
            if self.derived.get("status") != "frozen" or self.derived.get("version") != self.benchmark_version:
                raise config.ConfigError("Challenge benchmark must be independently assessed and frozen")
        self.spec = BenchSpec(
            name="novel_prose", runs_root=root / "runs" / "novel_prose", install_mode="codex_root",
            prompts=BenchPrompts(
                work="Improve the prose of an existing fiction scene while preserving its story.",
                domain_word="genre", deliverable_word="rewritten scene",
            ),
            channels={"proposer": proposer, "selector": resolve_channel_model(*self.judge_model.split("/", 1))},
            domain_word="genre",
        )
        self._scenes = {}
        self._catalog = None

    def editorial_research_hooks(self, *, experimental_failure_memory: bool = False):
        """Explicit opt-in, synthetic-only observation and design boundaries.

        Do not attach the experiment to a live, enrolled or ordinary benchmark.
        The default path imports no study modules and creates no files.
        """
        if experimental_failure_memory is False:
            return None
        if (experimental_failure_memory is not True or self.rewrite_research is not True
                or self._catalog or self._scenes):
            raise ValueError("Use a fresh, empty rewrite-research adapter for this experiment")
        from scripts.main4_redesign.host import Boundaries
        return Boundaries(self, experimental_failure_memory=True)

    def preflight_dev(self):
        if not self.rewrite_research:
            raise ValueError("Requires the isolated development adapter")
        from scripts.research_cases import load_dev
        self._scenes = load_dev(self.root)
        self._catalog = {task: scene["revision"] for task, scene in self._scenes.items()}
        return dict(self._catalog)

    def revision_inputs(self, task_id, *, context=True, supplied_outline=None):
        if not self.rewrite_research or task_id not in self._catalog:
            raise ValueError("Unapproved revision task")
        from scripts.research_cases import project_inputs
        return project_inputs(self._scenes[task_id], context=context, supplied_outline=supplied_outline)

    def catalog(self):
        from scripts.build_benchmark import sources

        if self._catalog is None:
            self._catalog = {f"{split}/{excerpt['excerpt_id']}": excerpt for split, excerpt, _ in sources()}
        return self._catalog

    def preflight(self):
        if getattr(self, "rewrite_research", False):
            raise ValueError("Ordinary benchmark access disabled for rewrite research")
        if shutil.which("codex") is None:
            raise config.ConfigError("Official Codex CLI missing from PATH")
        from scripts.writer_providers import model_digests

        self.writer_digests = model_digests(self.executor_model)
        missing = [task for task in self.catalog() if not (self.data / (task + ".json")).is_file()]
        if missing:
            raise config.ConfigError(
                f"{len(missing)} frozen scenes are missing. Run scripts/build_benchmark.py before research."
            )
        if not self.tasks("dev") or not self.tasks("test"):
            raise config.ConfigError("Both splits need usable scenes after overlap screening")

    def tasks(self, split: str = "all") -> list[str]:
        if getattr(self, "rewrite_research", False):
            raise ValueError("Ordinary benchmark access disabled for rewrite research")
        if split not in ("all", "train", "dev", "test"):
            raise ValueError(f"Unknown novel_prose split: {split}")
        partitions = ("dev", "test") if split == "all" else ("dev" if split == "train" else split,)
        return [task for task in sorted(self.catalog()) if task.split("/", 1)[0] in partitions
                and (self.data / (task + ".json")).is_file()
                and not self.scene(task)["anti_memorization"]["final"]["flagged"]]

    def scene(self, task_id: str) -> dict:
        if getattr(self, "rewrite_research", False):
            raise ValueError("Ordinary benchmark access disabled for rewrite research")
        from scripts.prose_common import read_json

        if not re.fullmatch(r"(dev|test)/[a-zA-Z0-9][a-zA-Z0-9_-]*", task_id):
            raise ValueError(f"Invalid prose task ID: {task_id!r}")
        if task_id not in self._scenes:
            selected = self.catalog().get(task_id)
            if selected is None:
                raise ValueError(f"Scene is not in the frozen manifest: {task_id}")
            scene = read_json(self.data / (task_id + ".json"))
            if (scene["schema_version"] != 1 or scene["split"] != task_id.split("/", 1)[0]
                    or scene["scene_id"] != selected["excerpt_id"]
                    or scene["metadata"]["book_id"] != selected["book_id"]):
                raise ValueError(f"Frozen scene differs from its manifest entry: {task_id}")
            if self.derived is not None:
                from scripts.challenge_benchmark import source_hash
                path = self.derived_directory / "drafts" / (task_id + ".json")
                if self.derived["records"].get(task_id) != source_hash(path):
                    raise ValueError(f"Derived draft changed for {task_id}")
                record = read_json(path)
                if record["source_sha256"] != source_hash(self.data / (task_id + ".json")):
                    raise ValueError(f"Derived draft source changed for {task_id}")
                control = task_id in self.derived.get("human_controls", [])
                if control and (not record.get("human_control") or record["quality_tier"] != "strong"
                                or record["ai_draft"] != scene["human_gold"]):
                    raise ValueError(f"Published control differs from original: {task_id}")
                if record.get("human_control") and not control:
                    raise ValueError(f"Unregistered published control: {task_id}")
                scene = {**scene, "ai_draft": record["ai_draft"], "quality_tier": record["quality_tier"],
                         "draft_generator": record["generator"], "baseline_assessment": record["assessment"],
                         "anti_memorization": {"final": record["anti_memorization"]}}
                if control:
                    scene["human_control"] = True
            self._scenes[task_id] = scene
        return self._scenes[task_id]

    def domain_of(self, task_id: str) -> str:
        return self.scene(task_id)["metadata"]["genre"]

    def inputs(self, task_id: str) -> dict:
        if getattr(self, "rewrite_research", False):
            raise ValueError("Ordinary benchmark access disabled for rewrite research")
        scene = self.scene(task_id)
        metadata = {key: scene["metadata"][key] for key in
                    ("genre", "era", "pov", "tense", "tone", "character_notes")}
        return {key: scene[key] for key in ("ai_draft", "context_before", "context_after")} | {"metadata": metadata}

    def task_prompt(self, task_id: str) -> str:
        return json.dumps(self.inputs(task_id), ensure_ascii=False)

    def task_files(self, task_id: str) -> None:
        return None

    def base_harness(self) -> Path:
        return workspace() / "sandbox"

    def validate_tree(self, tree: dict[str, str]) -> None:
        if "pipeline.py" not in tree:
            raise ValueError("Novel-prose candidates require pipeline.py")

    def execute(self, task_id, harness_dir, run_id, *, timeout=None) -> Path:
        from scripts.evolution import _run_result, tree_files
        from scripts.prose_common import read_json

        candidate = Path(harness_dir) if harness_dir else self.base_harness()
        tree_files(candidate)
        proposal = candidate.parent / "proposal.json"
        spec = read_json(proposal) if proposal.is_file() else {
            "family": "algorithmic", "planned_llm_calls": 0,
        }
        run = self._rollout_directory(task_id, run_id)
        _run_result(self, candidate, spec, task_id, run / "result.json", timeout or 900)
        return run

    def _rollout_directory(self, task_id, run_id):
        root = self.spec.runs_root / "rollouts"
        run = (root / run_id / task_id).resolve()
        if not run.is_relative_to(root.resolve()):
            raise ValueError(f"Invalid rollout ID: {run_id!r}")
        return run

    def execute_recipe(self, task_id, recipe, run_id, *, timeout=None) -> Path:
        """Compatibility for the baseline pilot using the committed seed in isolation."""
        if recipe.get("family") != "baseline":
            raise ValueError("JSON recipe evolution was replaced by isolated code proposals")
        from scripts.evolution import _run_result

        seed = config.ROOT / "baselines" / "novel_prose" / "sandbox"
        run = self._rollout_directory(task_id, run_id)
        _run_result(self, seed, {"family": "algorithmic", "planned_llm_calls": 0},
                    task_id, run / "result.json", timeout or 900)
        return run

    def delivered(self, run_dir):
        return bool(self.deliverable_text(run_dir).strip())

    def trajectory(self, run_dir, *, obs_trunc):
        from scripts.prose_common import read_json

        result = read_json(run_dir / "result.json")
        return json.dumps({"calls": result["llm_calls"], "error": result.get("runtime_error", "")})[:obs_trunc]

    def deliverable_files(self, run_dir):
        return {"scene.txt": self.deliverable_text(run_dir)}

    def deliverable_text(self, run_dir):
        from scripts.prose_common import read_json

        return read_json(run_dir / "result.json")["rewritten_text"] if (run_dir / "result.json").exists() else ""

    def score(self, run_dir, task_id):
        from scripts.evaluate_prose import evaluate, preferences
        from scripts.candidate_isolation import CodexJudge
        from scripts.prose_common import read_json

        scene = self.scene(task_id)
        judge = CodexJudge(self.judge_model, audit=run_dir / "judge_audit")
        return evaluate(scene, read_json(run_dir / "result.json"), scene["ai_draft"],
                        judge, label=task_id, seed=0, calibration=preferences())
