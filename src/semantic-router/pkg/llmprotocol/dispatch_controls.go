package llmprotocol

import (
	"fmt"
	"slices"
	"strings"
)

// ValidateServiceTier verifies that a configured service_tier value is a
// non-empty string other than auto or default.
func ValidateServiceTier(tier string) error {
	trimmed := strings.TrimSpace(tier)
	if trimmed == "" {
		return fmt.Errorf("service_tier must be a non-empty string")
	}
	if strings.EqualFold(trimmed, "auto") || strings.EqualFold(trimmed, "default") {
		return fmt.Errorf("service_tier must not be auto or default, got %q", tier)
	}
	return nil
}

// SupportsDispatchControlFormat reports whether target can encode operator-set
// service_tier and priority fields.
func SupportsDispatchControlFormat(target WireFormat) bool {
	return target == OpenAIChatV1 || target == OpenAIResponsesV1
}

// ProjectDispatchControls keeps operator-set ServiceTier and Priority only when
// target can carry them and the backend model declares support for the value.
// Unsupported fields are cleared and reported as dropped diagnostics.
func ProjectDispatchControls(
	request Request,
	target WireFormat,
	serviceTiers []string,
	priorityScheduling bool,
) (Request, Diagnostics) {
	if request.ServiceTier == nil && request.Priority == nil {
		return request, nil
	}
	projected := request
	var diagnostics Diagnostics
	formatSupported := SupportsDispatchControlFormat(target)
	if projected.ServiceTier != nil {
		tier := *projected.ServiceTier
		if !formatSupported || !slices.Contains(serviceTiers, tier) {
			projected.ServiceTier = nil
			reason := fmt.Sprintf("model does not declare service_tier %q", tier)
			if !formatSupported {
				reason = "target wire format does not support operator service_tier"
			}
			diagnostics = append(diagnostics, Diagnostic{
				Source: request.Trusted.SourceFormat,
				Target: target,
				Field:  "service_tier",
				Action: DiagnosticDropped,
				Reason: reason,
			})
		}
	}
	if projected.Priority != nil {
		if !formatSupported || !priorityScheduling {
			projected.Priority = nil
			reason := "model does not declare priority_scheduling"
			if !formatSupported {
				reason = "target wire format does not support operator priority"
			}
			diagnostics = append(diagnostics, Diagnostic{
				Source: request.Trusted.SourceFormat,
				Target: target,
				Field:  "priority",
				Action: DiagnosticDropped,
				Reason: reason,
			})
		}
	}
	if len(diagnostics) > 0 {
		projected.Generation++
	}
	return projected, diagnostics
}

// ProjectUnsupportedDispatchControlsForFormat drops ServiceTier and Priority
// when target is not a Chat Completions or Responses wire format.
func ProjectUnsupportedDispatchControlsForFormat(request Request, target WireFormat) (Request, Diagnostics) {
	if SupportsDispatchControlFormat(target) || (request.ServiceTier == nil && request.Priority == nil) {
		return request, nil
	}
	projected := request
	var diagnostics Diagnostics
	if projected.ServiceTier != nil {
		projected.ServiceTier = nil
		diagnostics = append(diagnostics, Diagnostic{
			Source: request.Trusted.SourceFormat,
			Target: target,
			Field:  "service_tier",
			Action: DiagnosticDropped,
			Reason: "target wire format does not support operator service_tier",
		})
	}
	if projected.Priority != nil {
		projected.Priority = nil
		diagnostics = append(diagnostics, Diagnostic{
			Source: request.Trusted.SourceFormat,
			Target: target,
			Field:  "priority",
			Action: DiagnosticDropped,
			Reason: "target wire format does not support operator priority",
		})
	}
	if len(diagnostics) > 0 {
		projected.Generation++
	}
	return projected, diagnostics
}
