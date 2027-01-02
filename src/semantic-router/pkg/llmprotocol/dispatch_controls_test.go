package llmprotocol

import (
	"encoding/json"
	"testing"
)

func TestValidateServiceTier(t *testing.T) {
	for _, valid := range []string{"flex", "priority", "scale", "performance"} {
		if err := ValidateServiceTier(valid); err != nil {
			t.Fatalf("expected tier %q to be valid, got %v", valid, err)
		}
	}
	for _, invalid := range []string{"", "   ", "auto", "AUTO", "default", "Default"} {
		if err := ValidateServiceTier(invalid); err == nil {
			t.Fatalf("expected tier %q to be rejected", invalid)
		}
	}
}

func TestDefaultServiceTierAndPriority(t *testing.T) {
	tier := "flex"
	prio := int32(10)
	zero := int32(0)

	req := &Request{}
	if !DefaultServiceTier(req, &tier) || req.ServiceTier == nil || *req.ServiceTier != "flex" {
		t.Fatalf("expected default service_tier flex, got %+v", req.ServiceTier)
	}
	other := "priority"
	if DefaultServiceTier(req, &other) || *req.ServiceTier != "flex" {
		t.Fatalf("expected existing service_tier to be preserved, got %+v", req.ServiceTier)
	}
	if !DefaultPriority(req, &zero) || req.Priority == nil || *req.Priority != 0 {
		t.Fatalf("expected zero default_priority to apply, got %+v", req.Priority)
	}
	if DefaultPriority(req, &prio) || *req.Priority != 0 {
		t.Fatalf("expected existing priority to be preserved, got %+v", req.Priority)
	}

	withExt := &Request{
		ExtensionFields: map[string]json.RawMessage{
			"priority": json.RawMessage(`7`),
		},
	}
	if DefaultPriority(withExt, &prio) || withExt.Priority != nil {
		t.Fatalf("expected default_priority to skip when priority extension is present, got %+v", withExt.Priority)
	}
}

func TestBlockRequestFieldServiceTierAndPriority(t *testing.T) {
	tier := "flex"
	prio := int32(-5)
	req := &Request{ServiceTier: &tier, Priority: &prio}

	changed, err := BlockRequestField(req, "service_tier")
	if err != nil || !changed || req.ServiceTier != nil {
		t.Fatalf("expected service_tier blocked, changed=%v err=%v tier=%v", changed, err, req.ServiceTier)
	}
	changed, err = BlockRequestField(req, "priority")
	if err != nil || !changed || req.Priority != nil {
		t.Fatalf("expected priority blocked, changed=%v err=%v priority=%v", changed, err, req.Priority)
	}
}

func TestProjectDispatchControls(t *testing.T) {
	tier := "flex"
	prio := int32(10)
	base := Request{
		Generation:  1,
		ServiceTier: &tier,
		Priority:    &prio,
		Trusted:     TrustedMetadata{SourceFormat: OpenAIChatV1},
	}

	kept, diags := ProjectDispatchControls(base, OpenAIResponsesV1, []string{"flex", "priority"}, true)
	if kept.ServiceTier == nil || *kept.ServiceTier != "flex" || kept.Priority == nil || *kept.Priority != 10 || len(diags) != 0 {
		t.Fatalf("expected both controls kept, got tier=%v prio=%v diags=%+v", kept.ServiceTier, kept.Priority, diags)
	}

	dropped, diags := ProjectDispatchControls(base, OpenAIChatV1, nil, false)
	if dropped.ServiceTier != nil || dropped.Priority != nil || len(diags) != 2 || dropped.Generation != 2 {
		t.Fatalf("expected both controls dropped and generation bumped, got tier=%v prio=%v gen=%d diags=%+v",
			dropped.ServiceTier, dropped.Priority, dropped.Generation, diags)
	}
	if diags[0].Field != "service_tier" || diags[0].Action != DiagnosticDropped ||
		diags[1].Field != "priority" || diags[1].Action != DiagnosticDropped {
		t.Fatalf("unexpected diagnostics: %+v", diags)
	}

	messagesFormat := WireFormat("messages.v1")
	droppedFmt, diags := ProjectUnsupportedDispatchControlsForFormat(base, messagesFormat)
	if droppedFmt.ServiceTier != nil || droppedFmt.Priority != nil || len(diags) != 2 || droppedFmt.Generation != 2 {
		t.Fatalf("expected non-chat/responses format to drop controls, got tier=%v prio=%v gen=%d diags=%+v",
			droppedFmt.ServiceTier, droppedFmt.Priority, droppedFmt.Generation, diags)
	}
}
