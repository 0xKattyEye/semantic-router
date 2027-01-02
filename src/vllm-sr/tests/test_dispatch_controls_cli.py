"""Tests for operator dispatch control fields in CLI config models."""

from __future__ import annotations

import pytest
from cli.models import Model, RequestParamsPluginConfig
from pydantic import ValidationError


def test_request_params_accepts_valid_dispatch_controls():
    cfg = RequestParamsPluginConfig(default_service_tier="flex", default_priority=0)
    assert cfg.default_service_tier == "flex"
    assert cfg.default_priority == 0

    neg = RequestParamsPluginConfig(default_priority=-2147483648)
    assert neg.default_priority == -2147483648

    high = RequestParamsPluginConfig(default_priority=2147483647)
    assert high.default_priority == 2147483647


@pytest.mark.parametrize("bad_tier", ["", "   ", "auto", "AUTO", "default", "Default"])
def test_request_params_rejects_invalid_default_service_tier(bad_tier: str):
    with pytest.raises(ValidationError):
        RequestParamsPluginConfig(default_service_tier=bad_tier)


@pytest.mark.parametrize("bad_priority", [-2147483649, 2147483648, True])
def test_request_params_rejects_invalid_default_priority(bad_priority):
    with pytest.raises(ValidationError):
        RequestParamsPluginConfig(default_priority=bad_priority)


def test_provider_model_service_tiers_and_priority_scheduling():
    model = Model(
        name="hosted",
        service_tiers=["flex", "priority"],
        priority_scheduling=True,
    )
    assert model.service_tiers == ["flex", "priority"]
    assert model.priority_scheduling is True


@pytest.mark.parametrize(
    "bad_tiers", [[""], ["auto"], ["default"], ["flex", "flex"], [" flex"]]
)
def test_provider_model_rejects_invalid_service_tiers(bad_tiers):
    with pytest.raises(ValidationError):
        Model(name="hosted", service_tiers=bad_tiers)
