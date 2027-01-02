package llmprotocol

import (
	"encoding/json"
	"reflect"
	"sync"
	"testing"

	"github.com/stretchr/testify/require"
)

func requireNoSharedMutable(t *testing.T, a, b reflect.Value, path string) {
	t.Helper()
	switch a.Kind() {
	case reflect.Pointer, reflect.Map:
		if a.IsNil() || b.IsNil() {
			return
		}
		require.NotEqual(t, a.Pointer(), b.Pointer(), "%s is shared", path)
	case reflect.Slice:
		if a.IsNil() || b.IsNil() {
			return
		}
		// Zero-length, zero-capacity slices share Go's immutable runtime.zerobase sentinel.
		if a.Len() == 0 && a.Cap() == 0 && b.Len() == 0 && b.Cap() == 0 {
			return
		}
		require.NotEqual(t, a.Pointer(), b.Pointer(), "%s is shared", path)
	}
	switch a.Kind() {
	case reflect.Pointer:
		requireNoSharedMutable(t, a.Elem(), b.Elem(), path)
	case reflect.Slice:
		for i := range a.Len() {
			requireNoSharedMutable(t, a.Index(i), b.Index(i), path+"[]")
		}
	case reflect.Map:
		for _, key := range a.MapKeys() {
			requireNoSharedMutable(t, a.MapIndex(key), b.MapIndex(key), path+"[]")
		}
	case reflect.Struct:
		for i := range a.NumField() {
			requireNoSharedMutable(t, a.Field(i), b.Field(i), path+"."+a.Type().Field(i).Name)
		}
	}
}

func TestCloneTypedSlabIsolation(t *testing.T) {
	orig := benchRichMultimodalRequest()
	cloneA := orig.Clone()
	cloneB := orig.Clone()

	if !reflect.DeepEqual(cloneA, orig) {
		t.Fatal("cloneA is not DeepEqual to orig")
	}
	if !reflect.DeepEqual(cloneB, orig) {
		t.Fatal("cloneB is not DeepEqual to orig")
	}
	requireNoSharedMutable(t, reflect.ValueOf(cloneA), reflect.ValueOf(orig), "CloneA")
	requireNoSharedMutable(t, reflect.ValueOf(cloneB), reflect.ValueOf(orig), "CloneB")
	requireNoSharedMutable(t, reflect.ValueOf(cloneA), reflect.ValueOf(cloneB), "CloneA")

	// Every slab-backed cloned slice uses a 3-index slice cap==len so appending
	// to one slice cannot overwrite an adjacent element in the backing slab.
	assertFullSliceCap(t, "CloneA.Instructions", cloneA.Instructions)
	assertFullSliceCap(t, "CloneA.Messages", cloneA.Messages)
	assertFullSliceCap(t, "CloneA.Tools", cloneA.Tools)
	assertFullSliceCap(t, "CloneA.Sampling.Stop", cloneA.Sampling.Stop)
	assertFullSliceCap(t, "CloneA.InputToolItems", cloneA.InputToolItems)
	assertFullSliceCap(t, "CloneA.InputToolItems[0].Names", cloneA.InputToolItems[0].Names)
	assertFullSliceCap(t, "CloneA.ToolChanges.Declared", cloneA.ToolChanges.Declared)
	assertFullSliceCap(t, "CloneA.ToolChanges.Offered", cloneA.ToolChanges.Offered)
	assertFullSliceCap(t, "CloneA.ToolChanges.Names", cloneA.ToolChanges.Names)
	for i := range cloneA.Messages {
		assertFullSliceCap(t, "CloneA.Messages[].Content", cloneA.Messages[i].Content)
		assertFullSliceCap(t, "CloneA.Messages[].JoiningTools", cloneA.Messages[i].JoiningTools)
		assertFullSliceCap(t, "CloneA.Messages[].ToolChanges", cloneA.Messages[i].ToolChanges)
		if cap(cloneA.Messages[i].ExtraContent) != 0 {
			if cap(cloneA.Messages[i].ExtraContent) != len(cloneA.Messages[i].ExtraContent) {
				t.Fatalf("CloneA.Messages[%d].ExtraContent cap=%d len=%d", i, cap(cloneA.Messages[i].ExtraContent), len(cloneA.Messages[i].ExtraContent))
			}
		}
		for j := range cloneA.Messages[i].Content {
			c := &cloneA.Messages[i].Content[j]
			assertFullSliceCap(t, "Content.Citations", c.Citations)
			assertFullSliceCap(t, "Content.Raw", c.Raw)
			if c.ToolCall != nil {
				assertFullSliceCap(t, "ToolCall.ExtraContent", c.ToolCall.ExtraContent)
			}
			if c.ToolResult != nil {
				assertFullSliceCap(t, "ToolResult.Content", c.ToolResult.Content)
			}
		}
	}

	// Mutate every reference-bearing structure in cloneA and confirm orig and cloneB stay intact.
	cloneA.Generation = 999
	cloneA.Model = "mutated"
	cloneA.Instructions[0].Role = RoleDeveloper
	cloneA.Instructions[0].Content[0].Text = "mutated-inst"
	cloneA.Instructions[0].Content = append(cloneA.Instructions[0].Content, Content{Kind: ContentText, Text: "extra"})

	cloneA.Messages[0].ID = "mutated-msg"
	cloneA.Messages[0].ExtraContent[0] = 'X'
	cloneA.Messages[0].ExtraContent = append(cloneA.Messages[0].ExtraContent, '}')
	cloneA.Messages[0].JoiningTools[0] = "mutated-tool"
	cloneA.Messages[0].JoiningTools = append(cloneA.Messages[0].JoiningTools, "extra-tool")
	cloneA.Messages[0].ToolChanges[0].Name = "mutated-change"
	cloneA.Messages[0].ToolChanges[0].Raw[0] = 'X'
	cloneA.Messages[0].Content[0].Text = "mutated-text"
	cloneA.Messages[0].Content[0].Cache.TTL = "1h"
	cloneA.Messages[0].Content[0].Citations[0].Title = "Mutated"
	cloneA.Messages[0].Content[0].Citations = append(cloneA.Messages[0].Content[0].Citations, Citation{Title: "Another"})
	*cloneA.Messages[0].Content[1].GeneratedImage.Result = "mutated-img"
	*cloneA.Messages[0].Content[1].GeneratedImage.PartialIndex = 99
	cloneA.Messages[0].Content[2].ReasoningDetail.ID.Value = "mutated-rd"
	*cloneA.Messages[0].Content[2].ReasoningDetail.Index = 77
	cloneA.Messages[0].Content[3].Raw[0] = 'X'

	cloneA.Messages[1].Content[0].ToolCall.Name = "mutated-call"
	cloneA.Messages[1].Content[0].ToolCall.Arguments = "{}"
	cloneA.Messages[1].Content[0].ToolCall.ExtraContent[0] = 'X'

	*cloneA.Messages[2].Content[0].ToolResult.IsError = true
	cloneA.Messages[2].Content[0].ToolResult.CallID = "mutated-result"
	cloneA.Messages[2].Content[0].ToolResult.Content[0].Text = "mutated-result-body"
	cloneA.Messages[2].Content[0].ToolResult.Content = append(cloneA.Messages[2].Content[0].ToolResult.Content, Content{Kind: ContentText, Text: "more"})

	cloneA.Tools[0].Name = "mutated-tool-0"
	*cloneA.Tools[0].Strict = false
	cloneA.Tools[0].InputSchema[0] = 'X'
	cloneA.Tools[0].Cache.TTL = "1h"
	cloneA.Tools[1].CustomFormat.Definition = "mutated"
	cloneA.Tools[2].Replaced.Name = "mutated-replaced"
	cloneA.Tools[2].Replaced.InputSchema[0] = 'X'
	cloneA.Tools = append(cloneA.Tools, Tool{Name: "appended"})

	*cloneA.ParallelToolCalls = false
	*cloneA.CandidateCount = 99
	*cloneA.Sampling.Temperature = 1.5
	*cloneA.Sampling.MaxOutputTokens = 1
	cloneA.Sampling.Stop[0] = "MUTATED"
	cloneA.Sampling.LogitBias["100"] = 99.0
	cloneA.Metadata["trace"] = "mutated"
	*cloneA.OutputFormat.Strict = false
	cloneA.OutputFormat.Schema[0] = 'X'
	*cloneA.Store = true
	*cloneA.AutoStore = false
	*cloneA.StreamOptions.IncludeUsage = false
	*cloneA.StreamOptions.IncludeObfuscation = true
	cloneA.ChatTemplateKwargs[0] = 'X'
	cloneA.ContextManagement[0] = 'X'
	cloneA.Safeguards[0] = 'X'
	*cloneA.CacheSalt = "mutated-salt"
	cloneA.ExtensionFields["priority"][0] = '9'
	cloneA.ExtensionFields["added"] = json.RawMessage(`true`)
	cloneA.ToolNameOrigins["mcp__search"] = toolNamespaceOrigin{namespace: "other", name: "other"}
	cloneA.InputToolItems[0].Raw[0] = 'X'
	cloneA.InputToolItems[0].Names[0] = "mutated-item-tool"
	cloneA.ToolChanges.Declared[0].Name = "mutated-decl"
	cloneA.ToolChanges.Offered[0] = "mutated-offered"
	cloneA.ToolChanges.Names[0] = "mutated-name"
	*cloneA.ImageGeneration.OutputCompression = 1
	*cloneA.ImageGeneration.PartialImages = 9
	cloneA.ImageGeneration.InputImageMask.FileID = "mutated-mask"
	cloneA.SpeechGeneration.Fields["voice"][0] = 'X'

	if !reflect.DeepEqual(cloneB, orig) {
		t.Fatal("mutating cloneA affected cloneB")
	}
	if orig.Generation != 1 || orig.Messages[0].Content[0].Text == "mutated-text" {
		t.Fatal("mutating cloneA affected orig")
	}
}

func TestClonePreservesNilVsEmpty(t *testing.T) {
	var nilReq *Request
	if nilReq.Clone() != nil {
		t.Fatal("nil request must clone to nil")
	}

	emptyNonNil := &Request{
		Instructions:     []InstructionBlock{},
		Messages:         []Message{},
		Tools:            []Tool{},
		Metadata:         map[string]string{},
		ExtensionFields:  map[string]json.RawMessage{},
		ToolNameOrigins:  ToolNameOrigins{},
		InputToolItems:   []InputToolItem{},
		SpeechGeneration: &SpeechGenerationOptions{Fields: map[string]json.RawMessage{}},
		Sampling: Sampling{
			Stop:      []string{},
			LogitBias: map[string]float64{},
		},
		ChatTemplateKwargs: json.RawMessage{},
		ContextManagement:  json.RawMessage{},
		Safeguards:         json.RawMessage{},
		OutputFormat: OutputFormat{
			Schema: json.RawMessage{},
		},
		ToolChanges: &ToolChanges{
			Declared: []Tool{},
			Offered:  []string{},
			Names:    []string{},
		},
	}
	clonedEmpty := emptyNonNil.Clone()
	if !reflect.DeepEqual(clonedEmpty, emptyNonNil) {
		t.Fatalf("empty non-nil containers not preserved:\ngot:  %#v\nwant: %#v", clonedEmpty, emptyNonNil)
	}
	requireNoSharedMutable(t, reflect.ValueOf(clonedEmpty), reflect.ValueOf(emptyNonNil), "EmptyRequest")

	// Non-nil empty nested slices and OptionalString edge states (null vs empty string vs absent).
	nested := &Request{
		Messages: []Message{{
			Role: RoleAssistant,
			Content: []Content{
				{
					Kind:      ContentText,
					Text:      "hi",
					Citations: []Citation{},
					Raw:       json.RawMessage{},
				},
				{
					Kind: ContentToolCall,
					ToolCall: &ToolCall{
						ID:           "c1",
						Name:         "f",
						ExtraContent: json.RawMessage{},
					},
				},
				{
					Kind: ContentToolResult,
					ToolResult: &ToolResult{
						CallID:  "c1",
						Content: []Content{},
					},
				},
				{
					Kind: ContentReasoning,
					ReasoningDetail: &ReasoningDetail{
						Type:      ReasoningDetailEncrypted,
						ID:        OptionalString{Present: true, Null: true},
						Format:    OptionalString{Present: true, Value: ""},
						Text:      OptionalString{},
						Signature: OptionalString{Present: true, Value: "sig"},
					},
				},
			},
			ToolChanges:  []ToolChange{},
			JoiningTools: []string{},
			ExtraContent: json.RawMessage{},
		}},
	}
	clonedNested := nested.Clone()
	if !reflect.DeepEqual(clonedNested, nested) {
		t.Fatalf("nested nil-vs-empty or OptionalString states not preserved:\ngot:  %#v\nwant: %#v", clonedNested, nested)
	}
	if clonedNested.Messages[0].Content[0].Citations == nil {
		t.Fatal("non-nil empty Citations collapsed to nil")
	}
	if clonedNested.Messages[0].Content[0].Raw == nil {
		t.Fatal("non-nil empty Content.Raw collapsed to nil")
	}
	if clonedNested.Messages[0].Content[1].ToolCall.ExtraContent == nil {
		t.Fatal("non-nil empty ToolCall.ExtraContent collapsed to nil")
	}
	if clonedNested.Messages[0].Content[2].ToolResult.Content == nil {
		t.Fatal("non-nil empty ToolResult.Content collapsed to nil")
	}
	if !clonedNested.Messages[0].Content[3].ReasoningDetail.ID.Null || !clonedNested.Messages[0].Content[3].ReasoningDetail.ID.Present {
		t.Fatal("OptionalString explicit null state lost")
	}
	if !clonedNested.Messages[0].Content[3].ReasoningDetail.Format.Present || clonedNested.Messages[0].Content[3].ReasoningDetail.Format.Null {
		t.Fatal("OptionalString present empty string state lost")
	}
	if clonedNested.Messages[0].Content[3].ReasoningDetail.Text.Present || clonedNested.Messages[0].Content[3].ReasoningDetail.Text.Null {
		t.Fatal("OptionalString absent state mutated")
	}
}

func TestCloneConcurrentIsolation(t *testing.T) {
	orig := benchRichMultimodalRequest()
	const workers = 16
	const iterations = 50

	var wg sync.WaitGroup
	wg.Add(workers)
	for w := range workers {
		go func(id int) {
			defer wg.Done()
			for range iterations {
				cloned := orig.Clone()
				cloned.Messages[0].Content[0].Text = "mutated"
				*cloned.Messages[2].Content[0].ToolResult.IsError = true
				cloned.Metadata["worker"] = "yes"
				cloned.ExtensionFields["priority"][0] = '1'
				cloned.Tools[0].InputSchema[0] = ' '
				cloned.Messages[0].Content = append(cloned.Messages[0].Content, Content{Kind: ContentText, Text: "tail"})
				if cloned.Generation != orig.Generation {
					t.Errorf("worker %d saw mutated generation", id)
					return
				}
			}
		}(w)
	}
	wg.Wait()

	if orig.Messages[0].Content[0].Text == "mutated" {
		t.Fatal("concurrent mutation leaked into orig")
	}
	if _, ok := orig.Metadata["worker"]; ok {
		t.Fatal("concurrent metadata write leaked into orig")
	}
}

func assertFullSliceCap[T any](t *testing.T, name string, s []T) {
	t.Helper()
	if len(s) > 0 && cap(s) != len(s) {
		t.Fatalf("%s has cap=%d != len=%d (appending could overwrite sibling in backing slab)", name, cap(s), len(s))
	}
}

func TestClonePreservesNilSubfields(t *testing.T) {
	req := &Request{
		SpeechGeneration: &SpeechGenerationOptions{},
		ToolChanges:      &ToolChanges{Blocks: 2},
	}
	cloned := req.Clone()
	if cloned.SpeechGeneration == nil {
		t.Fatal("SpeechGeneration should remain non-nil")
	}
	if cloned.SpeechGeneration.Fields != nil {
		t.Fatalf("SpeechGeneration.Fields nil was not preserved: got %#v", cloned.SpeechGeneration.Fields)
	}
	if cloned.ToolChanges == nil {
		t.Fatal("ToolChanges should remain non-nil")
	}
	if cloned.ToolChanges.Declared != nil || cloned.ToolChanges.Offered != nil || cloned.ToolChanges.Names != nil {
		t.Fatalf("ToolChanges nil slices were not preserved: %+v", cloned.ToolChanges)
	}
	if !reflect.DeepEqual(req, cloned) {
		t.Fatalf("cloned request diverged from original:\norig:   %#v\ncloned: %#v", req, cloned)
	}
}
