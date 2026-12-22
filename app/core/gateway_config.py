"""Validated snapshots for the separate model gateway configuration."""

import re
from ipaddress import ip_address
from typing import Annotated, Any, Literal, Self
from urllib.parse import urlsplit

import yaml
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator

type GatewayPurpose = Literal[
    "chat", "ws_text", "ws_asr", "memory", "digest", "eval_target", "eval_judge", "eval_vision"
]
type _Alias = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$")]
type _ModelName = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_./:-]{0,127}$")]
type _Provider = Literal["dashscope", "openai-compatible"]


class GatewayAlternative(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True, hide_input_in_errors=True)

    alias: _Alias
    provider: _Provider
    fallback_alias: _Alias | None = None
    allow_sensitive: bool = False

    @model_validator(mode="after")
    def check_fallback(self) -> Self:
        if self.fallback_alias == self.alias:
            raise ValueError("Gateway fallback must differ from the primary alias")
        return self


class GatewayRoute(GatewayAlternative):
    model: _ModelName
    api_key: SecretStr = Field(repr=False)
    provider: _Provider = "dashscope"
    alternatives: dict[_ModelName, GatewayAlternative] = Field(default_factory=dict)

    @field_validator("api_key")
    @classmethod
    def validate_key(cls, value: SecretStr) -> SecretStr:
        if not re.fullmatch(r"[!-~]{1,1024}", value.get_secret_value()):
            raise ValueError("Gateway virtual key must contain only printable non-space ASCII")
        return value

    @model_validator(mode="after")
    def check_alternatives(self) -> Self:
        if self.model in self.alternatives:
            raise ValueError("Gateway alternative cannot override the primary model")
        aliases = [
            alias
            for target in (self, *self.alternatives.values())
            for alias in (target.alias, target.fallback_alias)
            if alias is not None
        ]
        if len(set(aliases)) != len(aliases):
            raise ValueError("Gateway aliases must be distinct within a purpose")
        return self

    def resolve(self, model: str) -> Self | None:
        if model == self.model:
            return self.model_copy(update={"alternatives": {}}) if self.alternatives else self
        alternative = self.alternatives.get(model)
        if alternative is None:
            return None
        return self.model_copy(
            update={"model": model, "alternatives": {}, **alternative.model_dump()}
        )

    def __hash__(self) -> int:
        return hash((super().__hash__(), self.model, self.api_key))


class GatewayConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True, hide_input_in_errors=True)

    enabled: bool = False
    base_url: str = "http://127.0.0.1:4000/v1"
    routes: dict[GatewayPurpose, GatewayRoute] = Field(default_factory=dict)

    @field_validator("base_url")
    @classmethod
    def validate_base_url(cls, value: str) -> str:
        if not re.fullmatch(
            r"https?://(?:[A-Za-z0-9.-]+|\[[0-9a-fA-F:]+\])(?::[0-9]{1,5})?"
            r"(?:/[A-Za-z0-9._~-]+)*/?",
            value,
        ):
            raise ValueError("Invalid gateway base URL")
        parsed = urlsplit(value)
        host = parsed.hostname
        if not host or parsed.port == 0 or {".", ".."}.intersection(parsed.path.split("/")):
            raise ValueError("Invalid gateway base URL")
        try:
            ip = ip_address(host)
        except ValueError:
            ip = None
            if ":" in host or any(
                not part or part.startswith("-") or part.endswith("-") for part in host.split(".")
            ):
                raise ValueError("Invalid gateway base URL") from None
        if parsed.scheme == "http" and host != "localhost" and not (ip and ip.is_loopback):
            raise ValueError("Gateway HTTP is restricted to loopback addresses")
        return value.rstrip("/")

    @model_validator(mode="after")
    def check_routes(self) -> Self:
        if self.enabled and not self.routes:
            raise ValueError("An enabled gateway requires at least one route")
        if len({route.api_key for route in self.routes.values()}) != len(self.routes):
            raise ValueError("Gateway purposes must use distinct virtual keys")
        return self


def _read_node(node: yaml.Node, seen: set[yaml.Node], depth: int = 0) -> Any:
    # Routing policy only needs five mapping levels. Reject duplicate keys, YAML
    # merges and implicit yes/no booleans that could change policy unintentionally.
    if node in seen:
        raise ValueError("Repeated gateway node")
    seen.add(node)
    if isinstance(node, yaml.MappingNode) and node.tag == "tag:yaml.org,2002:map" and depth < 5:
        values: dict[str, Any] = {}
        for key, value in node.value:
            if (
                not isinstance(key, yaml.ScalarNode)
                or key.tag != "tag:yaml.org,2002:str"
                or key.value in values
            ):
                raise ValueError("Invalid gateway key")
            values[key.value] = _read_node(value, seen, depth + 1)
        return values
    if isinstance(node, yaml.ScalarNode):
        if node.tag == "tag:yaml.org,2002:str":
            return node.value
        if node.tag == "tag:yaml.org,2002:bool" and node.value in ("true", "false"):
            return node.value == "true"
        if node.tag == "tag:yaml.org,2002:null" and node.value == "null":
            return None
    raise ValueError("Invalid gateway value")


def parse_gateway_config(content: str) -> GatewayConfig:
    """Parse a full policy without exposing YAML fragments or key values on errors."""
    try:
        if isinstance(content, str) and len(content) <= 32_768:
            node = yaml.compose(content, Loader=yaml.SafeLoader)
            if isinstance(node, yaml.MappingNode):
                values = _read_node(node, set())
                if "enabled" in values:
                    return GatewayConfig.model_validate(values)
    except (ValueError, yaml.YAMLError, RecursionError):
        pass
    raise ValueError("Invalid model gateway configuration")
