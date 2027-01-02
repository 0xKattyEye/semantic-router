package dsl

import (
	"reflect"
	"strings"
	"testing"
)

func TestRequestParamsDispatchControlsDSLRoundTrip(t *testing.T) {
	source := `MODEL hosted {
  backend_refs: [{endpoint: "https://api.example.com/v1", protocol: "openai"}]
  service_tiers: ["flex", "priority"]
}

ROUTE background {
  PRIORITY 100
  PLUGIN request_params {
    default_service_tier: "flex"
    default_priority: 0
  }
  MODEL hosted
}
`
	cfg, errs := Compile(source)
	if len(errs) > 0 {
		t.Fatalf("Compile failed: %v", errs)
	}
	decompiled, err := DecompileConfig(cfg)
	if err != nil {
		t.Fatalf("DecompileConfig failed: %v", err)
	}
	for _, want := range []string{`default_service_tier: "flex"`, `default_priority: 0`} {
		if !strings.Contains(decompiled, want) {
			t.Fatalf("decompiled DSL missing %q:\n%s", want, decompiled)
		}
	}
	recompiled, errs := Compile(decompiled)
	if len(errs) > 0 {
		t.Fatalf("recompile failed: %v\n%s", errs, decompiled)
	}
	want := cfg.Decisions[0].GetRequestParamsConfig()
	if want == nil || want.DefaultServiceTier == nil || *want.DefaultServiceTier != "flex" ||
		want.DefaultPriority == nil || *want.DefaultPriority != 0 {
		t.Fatalf("unexpected compiled request_params: %+v", want)
	}
	if !reflect.DeepEqual(want, recompiled.Decisions[0].GetRequestParamsConfig()) {
		t.Fatalf("DSL roundtrip changed request_params: want=%+v got=%+v", want, recompiled.Decisions[0].GetRequestParamsConfig())
	}

	ast := DecompileRoutingToAST(cfg)
	astCfg, errs := CompileAST(ast)
	if len(errs) > 0 || !reflect.DeepEqual(want, astCfg.Decisions[0].GetRequestParamsConfig()) {
		t.Fatalf("AST roundtrip changed dispatch controls: errs=%v got=%+v", errs, astCfg.Decisions[0].GetRequestParamsConfig())
	}
}

func TestRequestParamsDispatchControlsDSLRejectsInvalidValues(t *testing.T) {
	source := `MODEL hosted {
  backend_refs: [{endpoint: "https://api.example.com/v1", protocol: "openai"}]
}

ROUTE background {
  PRIORITY 100
  PLUGIN request_params {
    default_service_tier: "auto"
  }
  MODEL hosted
}
`
	if _, errs := Compile(source); len(errs) == 0 {
		t.Fatal("expected Compile to reject default_service_tier: auto")
	}
	huge := strings.Replace(source, `default_service_tier: "auto"`, `default_priority: 3000000000`, 1)
	if _, errs := Compile(huge); len(errs) == 0 {
		t.Fatal("expected Compile to reject out-of-range int32 default_priority")
	}
}
