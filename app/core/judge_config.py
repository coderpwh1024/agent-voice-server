"""Read the Bailian judge policy from evaluations in the main Nacos document."""

import re

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

# The judge returns evidence for an entire turn. Its deadline is off the chat path.
JUDGE_TIMEOUT_SECONDS = 60

ONLINE_JUDGE_MODELS = frozenset(
    {
        "deepseek-v4-pro",
        "deepseek-v4-pro-0813",
        "deepseek-v4-flash-0731",
        "deepseek-v4.1-flash",
        "deepseek-v4.1-flash-1017",
        "deepseek-v4.1-flash-1214",
    }
)


class OnlineJudgePolicy(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid", hide_input_in_errors=True)

    model: str | None = None
    max_concurrency: int = Field(default=4, ge=1, le=32)
    daily_max_calls: int | None = Field(default=None, gt=0)

    @field_validator("model")
    @classmethod
    def approved_model(cls, model: str | None) -> str | None:
        if model is not None and model not in ONLINE_JUDGE_MODELS:
            raise ValueError("Unapproved online judge")
        return model


_JUDGE_FIELDS = {"enabled", "judge_model", "max_concurrency", "daily_max_calls"}
EVALUATION_FIELDS = {
    "enabled": "EVAL_ENABLED",
    "dataset_prefix": "EVAL_DATASET_PREFIX",
    "judge_model": "EVAL_JUDGE_MODEL",
    "vlm_judge_model": "EVAL_VLM_JUDGE_MODEL",
    "max_concurrency": "EVAL_MAX_CONCURRENCY",
    "daily_max_calls": "EVAL_DAILY_MAX_CALLS",
    "upload_to_langfuse": "EVAL_UPLOAD_TO_LANGFUSE",
    "allow_live_media_generation": "EVAL_ALLOW_LIVE_MEDIA_GENERATION",
    "pass_k": "EVAL_PASS_K",
}


def _fields(node: yaml.Node) -> dict[str, yaml.Node]:
    if not isinstance(node, yaml.MappingNode) or node.tag != "tag:yaml.org,2002:map":
        raise ValueError
    result = {}
    for key, value in node.value:
        if (
            not isinstance(key, yaml.ScalarNode)
            or key.tag != "tag:yaml.org,2002:str"
            or key.value in result
        ):
            raise ValueError
        result[key.value] = value
    return result


def _scalar(node: yaml.Node) -> object:
    if isinstance(node, yaml.ScalarNode):
        if node.tag == "tag:yaml.org,2002:str":
            return node.value
        if node.tag == "tag:yaml.org,2002:null":
            return None
        # Reject ambiguous YAML 1.1 booleans (yes, no, on, off) and octal literals.
        if node.tag == "tag:yaml.org,2002:bool" and node.value in ("true", "false"):
            return node.value == "true"
        if node.tag == "tag:yaml.org,2002:int" and re.fullmatch(r"[1-9][0-9]*", node.value):
            return int(node.value)
    raise ValueError


def parse_online_judge_config(content: str, default_concurrency: int = 4) -> OnlineJudgePolicy:
    """A removed policy disables judging. Malformed publications never expose YAML in errors."""
    disabled = OnlineJudgePolicy(max_concurrency=default_concurrency)
    try:
        if not isinstance(content, str):
            raise ValueError
        root = yaml.compose(content, Loader=yaml.SafeLoader)
        section = _fields(root).get("evaluations") if root else None
        if section is None or section.tag == "tag:yaml.org,2002:null":
            return disabled
        fields = _fields(section)
        if fields.keys() - EVALUATION_FIELDS.keys():
            raise ValueError
        enabled = _scalar(fields["enabled"]) if "enabled" in fields else False
        if type(enabled) is not bool:
            raise ValueError
        if not enabled or "judge_model" not in fields:
            return disabled
        values = {k: _scalar(v) for k, v in fields.items() if k in _JUDGE_FIELDS and k != "enabled"}
        values["model"] = values.pop("judge_model")
        if values["model"] is None:
            return disabled
        values.setdefault("max_concurrency", default_concurrency)
        return OnlineJudgePolicy.model_validate(values)
    except (ValueError, yaml.YAMLError, RecursionError, OverflowError):
        pass
    raise ValueError("Invalid online judge configuration")
