package extproc

import (
	"bytes"
	"encoding/json"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
)

func dispatchControlsPayload(t *testing.T, cfg map[string]any) *config.StructuredPayload {
	t.Helper()
	payload, err := config.NewStructuredPayload(cfg)
	if err != nil {
		t.Fatal(err)
	}
	return payload
}

func warningsHeader(ctx *RequestContext) string {
	builder := newResponseHeaderMutationBuilder()
	builder.addWarnings(ctx)
	for _, header := range builder.setHeaders {
		if header.Header.Key == headers.VSRWarnings {
			return string(header.Header.RawValue)
		}
	}
	return ""
}

func TestDispatchControlsPerModelFilteringChatAndResponses(t *testing.T) {
	for _, tc := range []struct {
		name         string
		clientFormat llmprotocol.WireFormat
		targetFormat llmprotocol.WireFormat
		stream       bool
		declareTier  bool
		declarePrio  bool
		prio         int32
	}{
		{"chat_declaring_both", llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, false, true, true, 10},
		{"chat_stream_declaring_both", llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, true, true, true, 0},
		{"chat_undeclaring_drops_with_warning", llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, false, false, false, 10},
		{"chat_stream_undeclaring_drops_with_warning", llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, true, false, false, 10},
		{"responses_to_responses_declaring", llmprotocol.OpenAIResponsesV1, llmprotocol.OpenAIResponsesV1, false, true, true, -2},
		{"responses_to_chat_undeclaring", llmprotocol.OpenAIResponsesV1, llmprotocol.OpenAIChatV1, false, false, false, 10},
		{"chat_to_responses_declaring", llmprotocol.OpenAIChatV1, llmprotocol.OpenAIResponsesV1, true, true, true, 5},
	} {
		t.Run(tc.name, func(t *testing.T) {
			router, model := routingTestRouterForFormat(tc.targetFormat)
			params := router.Config.ModelConfig[model]
			if tc.declareTier {
				params.ServiceTiers = []string{"flex"}
			}
			params.PriorityScheduling = tc.declarePrio
			router.Config.ModelConfig[model] = params

			tier := "flex"
			prio := tc.prio
			decision := &config.Decision{
				Name: "tiered",
				Plugins: []config.DecisionPlugin{{
					Type: config.DecisionPluginRequestParams,
					Configuration: dispatchControlsPayload(t, map[string]any{
						"default_service_tier": tier,
						"default_priority":     prio,
					}),
				}},
			}

			var body []byte
			if tc.clientFormat == llmprotocol.OpenAIResponsesV1 {
				body = []byte(`{"model":"auto","input":"hello"}`)
			} else {
				body = []byte(`{"model":"auto","messages":[{"role":"user","content":"hello"}]}`)
			}
			if tc.stream {
				var raw map[string]any
				_ = json.Unmarshal(body, &raw)
				raw["stream"] = true
				body, _ = json.Marshal(raw)
			}
			request, envelope, _, err := protocolcodec.NewBuiltinEngine().DecodeRequest(tc.clientFormat, body)
			if err != nil {
				t.Fatal(err)
			}
			ctx := routingTestContext(tc.clientFormat, &request)
			ctx.ProtocolEnvelope = envelope
			ctx.VSRSelectedDecision = decision
			ctx.VSRSelectedDecisionName = decision.Name
			ctx.ExpectStreamingResponse = tc.stream

			if _, prepErr := router.prepareProviderDispatch(&request, model, decision.Name, false, ctx); prepErr != nil {
				t.Fatalf("prepareProviderDispatch failed: %v", prepErr)
			}
			encoded, encErr := router.encodeDispatchRequest(ctx)
			if encErr != nil {
				t.Fatalf("encodeDispatchRequest failed: %v", encErr)
			}

			var wire map[string]any
			if unmarshalErr := json.Unmarshal(encoded, &wire); unmarshalErr != nil {
				t.Fatalf("unmarshal encoded body: %v (body=%s)", unmarshalErr, string(encoded))
			}
			hasTier := wire["service_tier"] == "flex"
			hasPrio := wire["priority"] == float64(tc.prio)
			if hasTier != tc.declareTier {
				t.Fatalf("service_tier present=%v, want %v; body=%s", hasTier, tc.declareTier, string(encoded))
			}
			if hasPrio != tc.declarePrio {
				t.Fatalf("priority present=%v, want %v; body=%s", hasPrio, tc.declarePrio, string(encoded))
			}

			warnings := warningsHeader(ctx)
			if !tc.declareTier && !strings.Contains(warnings, `field="service_tier"`) {
				t.Fatalf("expected dropped service_tier in x-vsr-warnings, got %q", warnings)
			}
			if !tc.declarePrio && !strings.Contains(warnings, `field="priority"`) {
				t.Fatalf("expected dropped priority in x-vsr-warnings, got %q", warnings)
			}
			if tc.declareTier && tc.declarePrio && warnings != "" {
				t.Fatalf("expected no warnings when model declares both, got %q", warnings)
			}
		})
	}
}

func TestDispatchControlsNeverSentToMessagesShadowOrLooper(t *testing.T) {
	tier := "flex"
	prio := int32(10)
	plugin := config.DecisionPlugin{
		Type: config.DecisionPluginRequestParams,
		Configuration: dispatchControlsPayload(t, map[string]any{
			"default_service_tier": tier,
			"default_priority":     prio,
		}),
	}

	t.Run("messages_backend", func(t *testing.T) {
		router, model := routingTestRouterForFormat(wireFormatForModelMust(t, config.APIFormatMessages))
		params := router.Config.ModelConfig[model]
		params.ServiceTiers = []string{"flex"}
		params.PriorityScheduling = true
		router.Config.ModelConfig[model] = params

		decision := &config.Decision{Name: "tiered", Plugins: []config.DecisionPlugin{plugin}}
		request, envelope, _, err := protocolcodec.NewBuiltinEngine().DecodeRequest(
			llmprotocol.OpenAIChatV1,
			[]byte(`{"model":"auto","max_tokens":16,"messages":[{"role":"user","content":"hello"}]}`),
		)
		if err != nil {
			t.Fatal(err)
		}
		ctx := routingTestContext(llmprotocol.OpenAIChatV1, &request)
		ctx.ProtocolEnvelope = envelope
		ctx.VSRSelectedDecision = decision

		if _, prepErr := router.prepareProviderDispatch(&request, model, decision.Name, false, ctx); prepErr != nil {
			t.Fatal(prepErr)
		}
		encoded, encErr := router.encodeDispatchRequest(ctx)
		if encErr != nil {
			t.Fatal(encErr)
		}
		if bytes.Contains(encoded, []byte(`"service_tier"`)) || bytes.Contains(encoded, []byte(`"priority"`)) {
			t.Fatalf("messages backend must never receive service_tier or priority: %s", encoded)
		}
	})

	t.Run("shadow_copy", func(t *testing.T) {
		router, model := routingTestRouterForFormat(llmprotocol.OpenAIChatV1)
		params := router.Config.ModelConfig[model]
		params.ServiceTiers = []string{"flex"}
		params.PriorityScheduling = true
		router.Config.ModelConfig[model] = params

		request, envelope, _, err := protocolcodec.NewBuiltinEngine().DecodeRequest(
			llmprotocol.OpenAIChatV1,
			[]byte(`{"model":"auto","messages":[{"role":"user","content":"hello"}]}`),
		)
		if err != nil {
			t.Fatal(err)
		}
		request.ServiceTier = &tier
		request.Priority = &prio
		ctx := routingTestContext(llmprotocol.OpenAIChatV1, &request)
		ctx.ProtocolEnvelope = envelope

		encodeShadow := router.shadowRequestEncoder(ctx, &providerDispatch{decisionName: "d"}, protocolcodec.NewBuiltinEngine())
		body, err := encodeShadow(request, &shadowTarget{
			logicalModel:  model,
			upstreamModel: model,
			format:        llmprotocol.OpenAIChatV1,
		})
		if err != nil {
			t.Fatal(err)
		}
		if bytes.Contains(body, []byte(`"service_tier"`)) || bytes.Contains(body, []byte(`"priority"`)) {
			t.Fatalf("shadow copy must never carry service_tier or priority: %s", body)
		}
	})

	t.Run("looper_internal_hop", func(t *testing.T) {
		router, model := routingTestRouterForFormat(llmprotocol.OpenAIChatV1)
		params := router.Config.ModelConfig[model]
		params.ServiceTiers = []string{"flex"}
		params.PriorityScheduling = true
		router.Config.ModelConfig[model] = params

		decision := &config.Decision{Name: "looper_decision", Plugins: []config.DecisionPlugin{plugin}}
		request, envelope, _, err := protocolcodec.NewBuiltinEngine().DecodeRequest(
			llmprotocol.OpenAIChatV1,
			[]byte(`{"model":"auto","messages":[{"role":"user","content":"hello"}]}`),
		)
		if err != nil {
			t.Fatal(err)
		}
		ctx := routingTestContext(llmprotocol.OpenAIChatV1, &request)
		ctx.ProtocolEnvelope = envelope
		ctx.LooperRequest = true
		ctx.VSRSelectedDecision = decision

		if _, prepErr := router.prepareProviderDispatch(&request, model, "", false, ctx); prepErr != nil {
			t.Fatal(prepErr)
		}
		encoded, encErr := router.encodeDispatchRequest(ctx)
		if encErr != nil {
			t.Fatal(encErr)
		}
		if bytes.Contains(encoded, []byte(`"service_tier"`)) || bytes.Contains(encoded, []byte(`"priority"`)) {
			t.Fatalf("looper internal call must never carry service_tier or priority: %s", encoded)
		}
	})
}

func TestDispatchControlsFallbackPerAttemptFiltering(t *testing.T) {
	router, plainModel := routingTestRouterForFormat(llmprotocol.OpenAIChatV1)
	declaringModel := plainModel + "-flex"
	plainParams := router.Config.ModelConfig[plainModel]
	declaringParams := plainParams
	declaringParams.ServiceTiers = []string{"flex"}
	declaringParams.PriorityScheduling = true
	if len(plainParams.PreferredEndpoints) > 0 {
		srcEP := plainParams.PreferredEndpoints[0]
		flexEPName := srcEP + "-flex"
		declaringParams.PreferredEndpoints = []string{flexEPName}
		for _, ep := range router.Config.VLLMEndpoints {
			if ep.Name == srcEP {
				flexEP := ep
				flexEP.Name = flexEPName
				flexEP.Model = declaringModel
				router.Config.VLLMEndpoints = append(router.Config.VLLMEndpoints, flexEP)
				break
			}
		}
	}
	router.Config.ModelConfig[declaringModel] = declaringParams

	tier := "flex"
	prio := int32(10)
	decision := &config.Decision{
		Name: "tiered",
		Plugins: []config.DecisionPlugin{{
			Type: config.DecisionPluginRequestParams,
			Configuration: dispatchControlsPayload(t, map[string]any{
				"default_service_tier": tier,
				"default_priority":     prio,
			}),
		}},
	}
	request, envelope, _, err := protocolcodec.NewBuiltinEngine().DecodeRequest(
		llmprotocol.OpenAIChatV1,
		[]byte(`{"model":"auto","messages":[{"role":"user","content":"hello"}]}`),
	)
	if err != nil {
		t.Fatal(err)
	}
	ctx := routingTestContext(llmprotocol.OpenAIChatV1, &request)
	ctx.ProtocolEnvelope = envelope
	ctx.VSRSelectedDecision = decision
	ctx.VSRSelectedDecisionName = decision.Name

	// Primary goes to plainModel (drops both controls with warnings), while
	// FallbackRequest retains the operator defaults for fallback candidates.
	if _, prepErr := router.prepareProviderDispatch(&request, plainModel, decision.Name, false, ctx); prepErr != nil {
		t.Fatal(prepErr)
	}
	primaryBody, encErr := router.encodeDispatchRequest(ctx)
	if encErr != nil {
		t.Fatal(encErr)
	}
	if bytes.Contains(primaryBody, []byte(`"service_tier"`)) || bytes.Contains(primaryBody, []byte(`"priority"`)) {
		t.Fatalf("plain primary must not receive dispatch controls: %s", primaryBody)
	}
	fallbackBase, err := cloneSemanticRequestForReplay(ctx.SemanticRequest)
	if err != nil {
		t.Fatal(err)
	}
	ctx.FallbackRequest = fallbackBase

	// Fallback candidate goes to declaringModel and carries both controls.
	ctx.projectionObservations = new([]func())
	dispatch, err := router.resolveProviderDispatchForCandidate(declaringModel, decision.Name, false, ctx)
	if err != nil {
		t.Fatal(err)
	}
	fallbackBody, _, err := router.prepareFallbackCandidateBody(protocolcodec.NewBuiltinEngine(), fallbackBase, dispatch, ctx)
	if err != nil {
		t.Fatal(err)
	}
	var wire map[string]any
	if err := json.Unmarshal(fallbackBody, &wire); err != nil {
		t.Fatal(err)
	}
	if wire["service_tier"] != "flex" || wire["priority"] != float64(10) {
		t.Fatalf("fallback candidate declaring support must receive both controls, got %s", fallbackBody)
	}
}

func TestDispatchControlsPassthroughUsesGlobalPluginsAndFiltersModel(t *testing.T) {
	router, plainModel := routingTestRouterForFormat(llmprotocol.OpenAIChatV1)
	router.Config.GlobalPlugins = []config.DecisionPlugin{{
		Type: config.DecisionPluginRequestParams,
		Configuration: dispatchControlsPayload(t, map[string]any{
			"default_service_tier": "flex",
			"default_priority":     5,
		}),
	}}

	request, envelope, _, err := protocolcodec.NewBuiltinEngine().DecodeRequest(
		llmprotocol.OpenAIChatV1,
		[]byte(`{"model":"`+plainModel+`","messages":[{"role":"user","content":"hello"}]}`),
	)
	if err != nil {
		t.Fatal(err)
	}
	ctx := routingTestContext(llmprotocol.OpenAIChatV1, &request)
	ctx.ProtocolEnvelope = envelope

	if _, prepErr := router.prepareProviderDispatch(&request, plainModel, "", false, ctx); prepErr != nil {
		t.Fatal(prepErr)
	}
	encoded, encErr := router.encodeDispatchRequest(ctx)
	if encErr != nil {
		t.Fatal(encErr)
	}
	if bytes.Contains(encoded, []byte(`"service_tier"`)) || bytes.Contains(encoded, []byte(`"priority"`)) {
		t.Fatalf("passthrough to non-declaring model must drop controls: %s", encoded)
	}
	warnings := warningsHeader(ctx)
	if !strings.Contains(warnings, `field="service_tier"`) || !strings.Contains(warnings, `field="priority"`) {
		t.Fatalf("expected dropped warnings on passthrough, got %q", warnings)
	}
}

func wireFormatForModelMust(t *testing.T, apiFormat string) llmprotocol.WireFormat {
	t.Helper()
	format, err := wireFormatForModel(apiFormat)
	if err != nil {
		t.Fatal(err)
	}
	return format
}
