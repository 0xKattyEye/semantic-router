package llmprotocol

import (
	"encoding/json"
	"fmt"
	"strings"
	"testing"
)

func benchAgentRequest(turns int) *Request {
	schema := json.RawMessage(`{"type":"object","properties":{"path":{"type":"string","description":"File path relative to the repository root"},"start_line":{"type":"integer","minimum":1},"end_line":{"type":"integer","minimum":1},"pattern":{"type":"string"},"recursive":{"type":"boolean"}},"required":["path"],"additionalProperties":false}`)
	desc := strings.Repeat("Reads or searches files in the working tree. ", 4)
	tools := make([]Tool, 0, 12)
	for i := range 12 {
		tools = append(tools, Tool{
			Kind:        "",
			Name:        fmt.Sprintf("tool_%d", i),
			Description: desc,
			Strict:      Bool(true),
			InputSchema: schema,
		})
	}
	result := strings.Repeat("func handler(w http.ResponseWriter, r *http.Request) {\n\tif err := decode(r.Body); err != nil {\n\t\treturn\n\t}\n}\n", 16)
	req := &Request{
		Generation: 1,
		Model:      "agent-model",
		Stream:     true,
		Sampling: Sampling{
			MaxOutputTokens: Int64(4096),
			Temperature:     Float64(0.2),
			TopP:            Float64(0.95),
			Seed:            Int64(42),
			Stop:            []string{"END", "STOP"},
			LogitBias:       map[string]float64{"100": -1.5, "200": 0.5},
		},
		Tools: tools,
		ToolChoice: ToolChoice{
			Mode: ToolChoiceAuto,
		},
		ParallelToolCalls: Bool(true),
		Metadata:          map[string]string{"trace": "bench-trace", "env": "prod"},
		ExtensionFields: map[string]json.RawMessage{
			"priority": json.RawMessage(`5`),
		},
		ExtensionFieldsFormat: OpenAIChatV1,
		Instructions: []InstructionBlock{{
			Role: RoleSystem,
			Content: []Content{{
				Kind: ContentText,
				Text: strings.Repeat("You are a careful coding agent. Follow the repository conventions and explain changes briefly. ", 24),
			}},
		}},
		Messages: make([]Message, 0, turns*3),
	}
	for i := range turns {
		req.Messages = append(req.Messages,
			Message{
				Role: RoleUser,
				Content: []Content{{
					Kind: ContentText,
					Text: "Look at the request handler and find where the body is decoded.",
				}},
			},
			Message{
				Role: RoleAssistant,
				Content: []Content{{
					Kind: ContentToolCall,
					ToolCall: &ToolCall{
						ID:        fmt.Sprintf("call_%d", i),
						Name:      fmt.Sprintf("tool_%d", i%12),
						Arguments: `{"path":"src/server/handler.go","start_line":1,"end_line":200}`,
					},
				}},
			},
			Message{
				Role: RoleTool,
				Content: []Content{{
					Kind: ContentToolResult,
					ToolResult: &ToolResult{
						CallID: fmt.Sprintf("call_%d", i),
						Content: []Content{{
							Kind: ContentText,
							Text: result,
						}},
					},
				}},
			},
		)
	}
	return req
}

func benchStrPtr(value string) *string { return &value }

func benchRichMultimodalRequest() *Request {
	req := benchAgentRequest(4)
	req.Store = Bool(false)
	req.AutoStore = Bool(true)
	req.CandidateCount = Int64(2)
	req.ReasoningBudgetTokens = Int64(1024)
	req.ReasoningMode = ReasoningModeEnabled
	req.ReasoningEffort = "high"
	req.ReasoningSummary = "concise"
	req.ReasoningContext = "all_turns"
	req.IncludeEncryptedReasoning = true
	req.StreamOptions = StreamOptions{
		IncludeUsage:       Bool(true),
		IncludeObfuscation: Bool(false),
	}
	req.OutputFormat = OutputFormat{
		Kind:   OutputJSONSchema,
		Name:   "answer",
		Strict: Bool(true),
		Schema: json.RawMessage(`{"type":"object","properties":{"ok":{"type":"boolean"}}}`),
	}
	req.ChatTemplateKwargs = json.RawMessage(`{"enable_thinking":true}`)
	req.ContextManagement = json.RawMessage(`{"edits":[]}`)
	req.Safeguards = json.RawMessage(`{"mode":"standard"}`)
	req.CacheSalt = benchStrPtr("salt-1")
	req.ToolNameOrigins = ToolNameOrigins{"mcp__search": toolNamespaceOrigin{namespace: "mcp", name: "search"}}
	req.ImageGeneration = &ImageGenerationOptions{
		Model:             "img-model",
		Size:              "1024x1024",
		Quality:           "high",
		OutputFormat:      "png",
		OutputCompression: Int64(80),
		PartialImages:     Int64(2),
		InputImageMask: &ImageGenerationMask{
			EncodedImage: "AAAA",
			FileID:       "file_mask",
		},
	}
	req.SpeechGeneration = &SpeechGenerationOptions{
		Fields: map[string]json.RawMessage{
			"voice": json.RawMessage(`"alloy"`),
			"speed": json.RawMessage(`1.1`),
		},
	}
	req.InputToolItems = []InputToolItem{{
		Raw:          json.RawMessage(`{"type":"additional_tools","tools":["tool_0"]}`),
		Instructions: 1,
		Messages:     2,
		Names:        []string{"tool_0", "tool_1"},
	}}
	req.Tools[0].Cache = &CacheDirective{Type: "ephemeral", TTL: "5m"}
	req.Tools[1].CustomFormat = &CustomToolFormat{Syntax: "lark", Definition: "start: WORD"}
	req.Tools[2].Replaced = &Tool{
		Name:        "tool_2",
		Description: "previous definition",
		Strict:      Bool(false),
		InputSchema: json.RawMessage(`{"type":"object"}`),
	}
	req.ToolChanges = &ToolChanges{
		Declared: []Tool{{Name: "tool_0", InputSchema: json.RawMessage(`{"type":"object"}`)}},
		Offered:  []string{"tool_0"},
		Names:    []string{"tool_0"},
		Blocks:   2,
	}
	req.Messages[0].ID = "msg_0"
	req.Messages[0].Name = "alice"
	req.Messages[0].Phase = PhaseCommentary
	req.Messages[0].WithToolResults = true
	req.Messages[0].ToolResultMedia = true
	req.Messages[0].SourcePosition = 3
	req.Messages[0].ReasoningEffort = "medium"
	req.Messages[0].ClearAt = "next_user_message"
	req.Messages[0].ExtraContent = json.RawMessage(`{"thought_signature":"sig"}`)
	req.Messages[0].JoiningTools = []string{"tool_0", "tool_1"}
	req.Messages[0].ToolChanges = []ToolChange{{
		Raw:     json.RawMessage(`{"type":"tool_addition","name":"tool_0"}`),
		Name:    "tool_0",
		Removes: false,
	}}
	req.Messages[0].Content[0].Cache = &CacheDirective{Type: "ephemeral"}
	req.Messages[0].Content[0].Citations = []Citation{{
		URL:        "https://example.invalid/doc",
		Title:      "Doc",
		StartIndex: 0,
		EndIndex:   12,
	}}
	req.Messages[0].Content = append(req.Messages[0].Content,
		Content{
			Kind:      ContentGeneratedImage,
			Signature: "img-sig",
			GeneratedImage: &GeneratedImage{
				Status:       ImageGenerationCompleted,
				Result:       benchStrPtr("base64data"),
				PartialIndex: Int64(1),
				PartialImage: "1",
				Size:         "1024x1024",
				Quality:      "high",
				Background:   "transparent",
				OutputFormat: "png",
			},
		},
		Content{
			Kind:      ContentReasoning,
			Signature: "enc-sig",
			Reasoning: ReasoningScopeSummary,
			ReasoningDetail: &ReasoningDetail{
				Type:       ReasoningDetailEncrypted,
				ID:         OptionalString{Value: "rd_1", Present: true},
				Format:     OptionalString{Value: ReasoningFormatResponses, Present: true},
				Index:      Int64(0),
				Text:       OptionalString{Value: "summary", Present: true},
				Signature:  OptionalString{Value: "sig", Present: true},
				Summary:    OptionalString{Value: "sum", Present: true},
				Data:       OptionalString{Value: "opaque", Present: true},
				ToolName:   OptionalString{Value: "web_search", Present: true},
				ToolCallID: OptionalString{Value: "call_0", Present: true},
				Arguments:  OptionalString{Value: "{}", Present: true},
				Result:     OptionalString{Value: "ok", Present: true},
			},
		},
		Content{
			Kind:      ContentServerTool,
			Raw:       json.RawMessage(`{"type":"server_tool_use","name":"web_search"}`),
			RawFormat: AnthropicMessagesV1,
		},
	)
	req.Messages[1].Content[0].ToolCall.Kind = ToolKindCustom
	req.Messages[1].Content[0].ToolCall.KindKnown = true
	req.Messages[1].Content[0].ToolCall.Namespace = "mcp"
	req.Messages[1].Content[0].ToolCall.ExtraContent = json.RawMessage(`{"thought":"sig"}`)
	req.Messages[2].Content[0].ToolResult.IsError = Bool(false)
	req.Messages[2].Content[0].ToolResult.Kind = ToolKindCustom
	req.Messages[2].Content[0].ToolResult.DeferredLink = true
	return req
}

func BenchmarkRequestClone(b *testing.B) {
	cases := []struct {
		name string
		req  *Request
	}{
		{"empty", &Request{Generation: 1, Model: "agent-model"}},
		{"1turn_12tools", benchAgentRequest(1)},
		{"20turns_12tools", benchAgentRequest(20)},
		{"75turns_12tools", benchAgentRequest(75)},
		{"rich_multimodal", benchRichMultimodalRequest()},
	}
	for _, tc := range cases {
		b.Run(tc.name, func(b *testing.B) {
			b.ReportAllocs()
			var sink *Request
			for b.Loop() {
				sink = tc.req.Clone()
			}
			if sink == nil {
				b.Fatal("nil clone")
			}
		})
	}
}

func BenchmarkCloneConversation(b *testing.B) {
	cases := []struct {
		name string
		req  *Request
	}{
		{"empty", &Request{Generation: 1, Model: "agent-model"}},
		{"1turn_12tools", benchAgentRequest(1)},
		{"20turns_12tools", benchAgentRequest(20)},
		{"75turns_12tools", benchAgentRequest(75)},
		{"rich_multimodal", benchRichMultimodalRequest()},
	}
	for _, tc := range cases {
		b.Run(tc.name, func(b *testing.B) {
			b.ReportAllocs()
			var inst []InstructionBlock
			var msgs []Message
			for b.Loop() {
				inst, msgs = CloneConversation(tc.req.Instructions, tc.req.Messages)
			}
			if tc.name != "empty" && len(msgs) == 0 && len(inst) == 0 {
				b.Fatal("empty clone")
			}
		})
	}
}
