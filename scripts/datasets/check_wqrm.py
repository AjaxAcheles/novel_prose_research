"""Run the published WQRM inference pattern using only verified local weights."""
import json
import os

from .acquire_portfolio import save, verify
from .registry import ROOT, require


def main():
    entry = json.loads((ROOT / "acquisition.json").read_text())["wqrm"]
    for name, asset in entry["files"].items():
        if name.endswith((".safetensors", ".json")):
            require("sha256" in asset and not asset.get("issue"), "missing verified model asset")
            verify(ROOT / asset["path"], asset["bytes"], asset["sha256"])
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    import torch
    from transformers import AutoModel, AutoTokenizer

    folder = ROOT / "models" / "wqrm" / entry["revision"]
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
    model, info = AutoModel.from_pretrained(
        folder, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        output_loading_info=True)
    require(not info["missing_keys"] and not info["mismatched_keys"], "base model did not load exactly")
    hidden_size = model.config.hidden_size
    nn = torch.nn
    head = nn.Sequential(nn.Dropout(0.1), nn.Linear(hidden_size, hidden_size // 2),
                         nn.GELU(), nn.Linear(hidden_size // 2, 1), nn.Sigmoid())
    head_record = json.loads((ROOT / "wqrm-head-verification.json").read_text())
    verify(folder / "heads.pth", head_record["bytes"], head_record["sha256"])
    weights = torch.load(folder / "heads.pth", map_location="cpu", weights_only=True)
    head.load_state_dict(weights["regression_head"], strict=True)
    model.eval()
    head.eval()
    left = tokenizer.encode("The latch clicked.", add_special_tokens=False)
    right = tokenizer.encode("None", add_special_tokens=False)
    inputs = torch.tensor([left + [tokenizer.sep_token_id] + right])
    with torch.inference_mode():
        states = model(input_ids=inputs, attention_mask=torch.ones_like(inputs)).last_hidden_state
        scores = head(states[:, :len(left), :].mean(dim=1)) * 10
    require(scores.numel() > 0 and torch.isfinite(scores).all().item(), "non-finite WQRM scores")
    result = {"revision": entry["revision"], "device": "cpu", "output_shape": list(scores.shape),
              "regression_head_verified": True}
    save(ROOT / "wqrm-smoke.json", result)
    print(result)


if __name__ == "__main__":
    main()
