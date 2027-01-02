package protocolcodec

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

func messagesWireFormat(t *testing.T) llmprotocol.WireFormat {
	t.Helper()
	for format := range NewBuiltinRegistry().codecs {
		if strings.HasSuffix(string(format), ".messages.v1") {
			return format
		}
	}
	t.Fatal("messages wire format not registered")
	return ""
}

func TestEncodeAndTranslateOperatorDispatchControls(t *testing.T) {
	engine := NewBuiltinEngine()
	chatBody := []byte(`{"model":"m","messages":[{"role":"user","content":"hello"}]}`)
	respBody := []byte(`{"model":"m","input":"hello"}`)

	tier := "flex"
	negPrio := int32(-3)

	for _, tc := range []struct {
		name   string
		source llmprotocol.WireFormat
		target llmprotocol.WireFormat
		body   []byte
		tier   string
		prio   int32
	}{
		{"chat_to_chat_zero_priority", llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, chatBody, "flex", 0},
		{"chat_to_responses_negative_priority", llmprotocol.OpenAIChatV1, llmprotocol.OpenAIResponsesV1, chatBody, "priority", -3},
		{"responses_to_chat", llmprotocol.OpenAIResponsesV1, llmprotocol.OpenAIChatV1, respBody, "flex", 10},
		{"responses_to_responses", llmprotocol.OpenAIResponsesV1, llmprotocol.OpenAIResponsesV1, respBody, "scale", -3},
	} {
		t.Run(tc.name, func(t *testing.T) {
			result, err := engine.TranslateRequest(tc.source, tc.target, tc.body, func(req *llmprotocol.Request) error {
				tierCopy := tc.tier
				prioCopy := tc.prio
				req.ServiceTier = &tierCopy
				req.Priority = &prioCopy
				return nil
			})
			if err != nil {
				t.Fatalf("TranslateRequest failed: %v", err)
			}
			var wire map[string]any
			if err := json.Unmarshal(result.Body, &wire); err != nil {
				t.Fatalf("decode encoded body: %v", err)
			}
			if got, ok := wire["service_tier"].(string); !ok || got != tc.tier {
				t.Fatalf("expected service_tier=%q, got %#v", tc.tier, wire["service_tier"])
			}
			if got, ok := wire["priority"].(float64); !ok || int32(got) != tc.prio {
				t.Fatalf("expected priority=%d, got %#v", tc.prio, wire["priority"])
			}
		})
	}

	// Verify direct EncodeRequest also preserves both fields across Chat and Responses.
	req, _, _, err := engine.DecodeRequest(llmprotocol.OpenAIChatV1, chatBody)
	if err != nil {
		t.Fatal(err)
	}
	req.ServiceTier = &tier
	req.Priority = &negPrio
	encoded, err := engine.EncodeRequest(llmprotocol.OpenAIResponsesV1, req, llmprotocol.Envelope{})
	if err != nil {
		t.Fatal(err)
	}
	var wire map[string]any
	if err := json.Unmarshal(encoded.Body, &wire); err != nil {
		t.Fatal(err)
	}
	if wire["service_tier"] != "flex" || wire["priority"] != float64(-3) {
		t.Fatalf("expected translated fields, got %+v", wire)
	}
}

func TestClientDecodeDispatchControlsUnchanged(t *testing.T) {
	engine := NewBuiltinEngine()

	for _, body := range [][]byte{
		[]byte(`{"model":"m","messages":[{"role":"user","content":"hi"}],"service_tier":"flex"}`),
		[]byte(`{"model":"m","messages":[{"role":"user","content":"hi"}],"priority":5}`),
		[]byte(`{"model":"m","input":"hi","service_tier":"priority"}`),
		[]byte(`{"model":"m","input":"hi","priority":5}`),
	} {
		format := llmprotocol.OpenAIChatV1
		if strings.Contains(string(body), `"input"`) {
			format = llmprotocol.OpenAIResponsesV1
		}
		if _, _, _, err := engine.DecodeRequestForMutation(format, body); err == nil {
			t.Fatalf("expected client request %s on %s to be rejected", string(body), format)
		}
	}

	for _, tc := range []struct {
		format llmprotocol.WireFormat
		body   string
	}{
		{llmprotocol.OpenAIChatV1, `{"model":"m","messages":[{"role":"user","content":"hi"}],"service_tier":"auto"}`},
		{llmprotocol.OpenAIResponsesV1, `{"model":"m","input":"hi","service_tier":"default"}`},
	} {
		req, _, _, err := engine.DecodeRequestForMutation(tc.format, []byte(tc.body))
		if err != nil {
			t.Fatalf("expected no-op tier to be accepted on %s: %v", tc.format, err)
		}
		if req.ServiceTier != nil || req.Priority != nil {
			t.Fatalf("expected no-op client decode to leave dispatch controls nil, got tier=%v prio=%v", req.ServiceTier, req.Priority)
		}
	}
}

func TestAllowRequestExtensionPriorityNotCapturedByWireStruct(t *testing.T) {
	policy := llmprotocol.DefaultPolicy()
	policy.AllowedRequestExtensions = []string{"priority"}
	engine, err := NewEngine(NewBuiltinRegistry(), policy)
	if err != nil {
		t.Fatal(err)
	}

	for _, tc := range []struct {
		format llmprotocol.WireFormat
		body   string
	}{
		{llmprotocol.OpenAIChatV1, `{"model":"m","messages":[{"role":"user","content":"hi"}],"priority":5}`},
		{llmprotocol.OpenAIResponsesV1, `{"model":"m","input":"hi","priority":5}`},
	} {
		req, env, _, err := engine.DecodeRequestForMutation(tc.format, []byte(tc.body))
		if err != nil {
			t.Fatalf("expected allowlisted priority extension to decode on %s, got %v", tc.format, err)
		}
		if string(req.ExtensionFields["priority"]) != "5" {
			t.Fatalf("expected ExtensionFields[\"priority\"] == \"5\" on %s, got %q", tc.format, string(req.ExtensionFields["priority"]))
		}
		// Applying a default_priority must not duplicate priority in encoded output.
		defaultPrio := int32(10)
		if llmprotocol.DefaultPriority(&req, &defaultPrio) {
			t.Fatal("expected DefaultPriority to skip when priority extension is present")
		}
		encoded, err := engine.EncodeRequest(tc.format, req, env)
		if err != nil {
			t.Fatalf("encode %s: %v", tc.format, err)
		}
		if count := strings.Count(string(encoded.Body), `"priority"`); count != 1 {
			t.Fatalf("expected single priority key in %s body, got %d: %s", tc.format, count, string(encoded.Body))
		}
		if !strings.Contains(string(encoded.Body), `"priority":5`) {
			t.Fatalf("expected client extension priority 5 preserved, got %s", string(encoded.Body))
		}
	}
}

func TestMessagesEncodeDropsOperatorDispatchControls(t *testing.T) {
	engine := NewBuiltinEngine()
	messagesFmt := messagesWireFormat(t)

	tier := "flex"
	prio := int32(10)
	req := llmprotocol.Request{
		Generation:  1,
		Model:       "m",
		ServiceTier: &tier,
		Priority:    &prio,
		Messages: []llmprotocol.Message{{
			Role:    llmprotocol.RoleUser,
			Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "hello"}},
		}},
	}

	result, err := engine.EncodeRequest(messagesFmt, req, llmprotocol.Envelope{})
	if err != nil {
		t.Fatalf("EncodeRequest to messages failed: %v", err)
	}
	if strings.Contains(string(result.Body), `"service_tier"`) || strings.Contains(string(result.Body), `"priority"`) {
		t.Fatalf("messages backend must not receive service_tier or priority: %s", string(result.Body))
	}
	fields := map[string]bool{}
	for _, diag := range result.Diagnostics {
		if diag.Action == llmprotocol.DiagnosticDropped {
			fields[diag.Field] = true
		}
	}
	if !fields["service_tier"] || !fields["priority"] {
		t.Fatalf("expected dropped diagnostics for both fields, got %+v", result.Diagnostics)
	}
}
