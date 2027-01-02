package config

import (
	"slices"
	"testing"
)

func TestDispatchControlsConfigValidationAndMaterialization(t *testing.T) {
	yamlData := []byte(`
providers:
  defaults:
    model: hosted-flex
  models:
    - name: hosted-flex
      service_tiers: [flex, priority]
      backend_refs:
        - endpoint: https://api.example.com/v1
          protocol: openai
    - name: local-vllm
      priority_scheduling: true
      backend_refs:
        - endpoint: http://127.0.0.1:8000/v1
          protocol: openai
recipes:
  - name: default
    decisions:
      - name: background
        rules:
          operator: AND
          conditions: []
        plugins:
          - type: request_params
            configuration:
              default_service_tier: flex
              default_priority: 10
        modelRefs:
          - model: hosted-flex
`)

	cfg, err := ParseYAMLBytes(yamlData)
	if err != nil {
		t.Fatalf("ParseYAMLBytes failed: %v", err)
	}
	hosted := cfg.ModelConfig["hosted-flex"]
	if !slices.Equal(hosted.ServiceTiers, []string{"flex", "priority"}) || hosted.PriorityScheduling {
		t.Fatalf("unexpected hosted-flex ModelParams: %+v", hosted)
	}
	local := cfg.ModelConfig["local-vllm"]
	if !local.PriorityScheduling || len(local.ServiceTiers) != 0 {
		t.Fatalf("unexpected local-vllm ModelParams: %+v", local)
	}

	exported := CanonicalConfigFromRouterConfig(cfg)
	var exportedHosted *CanonicalProviderModel
	for i := range exported.Providers.Models {
		if exported.Providers.Models[i].Name == "hosted-flex" {
			exportedHosted = &exported.Providers.Models[i]
		}
	}
	if exportedHosted == nil || !slices.Equal(exportedHosted.ServiceTiers, []string{"flex", "priority"}) {
		t.Fatalf("expected exported service_tiers preserved, got %+v", exportedHosted)
	}
}

func TestDispatchControlsConfigRejectsInvalidValues(t *testing.T) {
	badTier := ""
	for _, invalid := range []string{"", "   ", "auto", "default", "AUTO", "Default"} {
		v := invalid
		if err := ValidateRequestParamsPluginConfig(&RequestParamsPluginConfig{DefaultServiceTier: &v}); err == nil {
			t.Fatalf("expected default_service_tier=%q to fail validation", invalid)
		}
	}
	valid := "flex"
	zero := int32(0)
	neg := int32(-1)
	if err := ValidateRequestParamsPluginConfig(&RequestParamsPluginConfig{
		DefaultServiceTier: &valid,
		DefaultPriority:    &zero,
	}); err != nil {
		t.Fatalf("expected valid config, got %v", err)
	}
	if err := ValidateRequestParamsPluginConfig(&RequestParamsPluginConfig{
		DefaultPriority: &neg,
	}); err != nil {
		t.Fatalf("expected negative int32 priority valid, got %v", err)
	}
	_ = badTier

	for _, tiers := range [][]string{{""}, {"auto"}, {"default"}, {"flex", "flex"}, {" flex"}} {
		if err := validateModelServiceTiers("m", tiers); err == nil {
			t.Fatalf("expected model service_tiers=%v to fail validation", tiers)
		}
	}
	if err := validateModelServiceTiers("m", []string{"flex", "priority"}); err != nil {
		t.Fatalf("expected valid model service_tiers, got %v", err)
	}
}
