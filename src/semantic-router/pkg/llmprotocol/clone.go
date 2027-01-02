package llmprotocol

import (
	"encoding/json"
	"maps"
	"reflect"
)

// Clone returns a deep copy of request that shares no mutable state (pointers,
// slices, maps, or raw JSON byte buffers) with request. Strings remain shared
// because they are immutable.
//
// Every reference-bearing field reachable from Request is explicitly cloned
// into pre-sized typed slabs (3-index sliced so appending to a cloned slice
// never overwrites a sibling). TestACloneIsEqualAndSharesNothing and
// TestCloneTypedSlabIsolation verify that every field of Request and its nested
// structs is detached.
func (request *Request) Clone() *Request {
	if request == nil {
		return nil
	}
	var counts cloneCounts
	request.countRefs(&counts)

	var arena cloneArena
	arena.init(&counts)

	cloned := new(Request)
	request.detachInto(cloned, &arena)
	return cloned
}

// CloneConversation is Clone for the instructions and the messages of a request alone.
func CloneConversation(instructions []InstructionBlock, messages []Message) ([]InstructionBlock, []Message) {
	var counts cloneCounts
	countInstructions(instructions, &counts)
	countMessages(messages, &counts)

	var arena cloneArena
	arena.init(&counts)
	return arena.cloneInstructions(instructions), arena.cloneMessages(messages)
}

type cloneCounts struct {
	contents        int
	toolCalls       int
	toolResults     int
	tools           int
	citations       int
	caches          int
	generatedImages int
	reasoning       int
	customFormats   int
	toolChanges     int
	bools           int
	int64s          int
	float64s        int
	strings         int
	rawBytes        int
}

type cloneArena struct {
	contents        []Content
	contentsPos     int
	toolCalls       []ToolCall
	toolCallsPos    int
	toolResults     []ToolResult
	toolResultsPos  int
	tools           []Tool
	toolsPos        int
	citations       []Citation
	citationsPos    int
	caches          []CacheDirective
	cachesPos       int
	generatedImages []GeneratedImage
	genImagesPos    int
	reasoning       []ReasoningDetail
	reasoningPos    int
	customFormats   []CustomToolFormat
	customFmtPos    int
	toolChanges     []ToolChange
	toolChangesPos  int
	bools           []bool
	boolsPos        int
	int64s          []int64
	int64sPos       int
	float64s        []float64
	float64sPos     int
	strings         []string
	stringsPos      int
	raw             []byte
	rawPos          int
}

func (a *cloneArena) init(c *cloneCounts) {
	if c.contents > 0 {
		a.contents = make([]Content, c.contents)
	}
	if c.toolCalls > 0 {
		a.toolCalls = make([]ToolCall, c.toolCalls)
	}
	if c.toolResults > 0 {
		a.toolResults = make([]ToolResult, c.toolResults)
	}
	if c.tools > 0 {
		a.tools = make([]Tool, c.tools)
	}
	if c.citations > 0 {
		a.citations = make([]Citation, c.citations)
	}
	if c.caches > 0 {
		a.caches = make([]CacheDirective, c.caches)
	}
	if c.generatedImages > 0 {
		a.generatedImages = make([]GeneratedImage, c.generatedImages)
	}
	if c.reasoning > 0 {
		a.reasoning = make([]ReasoningDetail, c.reasoning)
	}
	if c.customFormats > 0 {
		a.customFormats = make([]CustomToolFormat, c.customFormats)
	}
	if c.toolChanges > 0 {
		a.toolChanges = make([]ToolChange, c.toolChanges)
	}
	if c.bools > 0 {
		a.bools = make([]bool, c.bools)
	}
	if c.int64s > 0 {
		a.int64s = make([]int64, c.int64s)
	}
	if c.float64s > 0 {
		a.float64s = make([]float64, c.float64s)
	}
	if c.strings > 0 {
		a.strings = make([]string, c.strings)
	}
	if c.rawBytes > 0 {
		a.raw = make([]byte, c.rawBytes)
	}
}

func (request *Request) countRefs(c *cloneCounts) {
	countInstructions(request.Instructions, c)
	countMessages(request.Messages, c)
	countTools(request.Tools, c)
	if request.ImageGeneration != nil {
		if request.ImageGeneration.OutputCompression != nil {
			c.int64s++
		}
		if request.ImageGeneration.PartialImages != nil {
			c.int64s++
		}
	}
	if request.SpeechGeneration != nil {
		for _, raw := range request.SpeechGeneration.Fields {
			c.rawBytes += len(raw)
		}
	}
	countNonNull(request.ParallelToolCalls, &c.bools)
	countNonNull(request.CandidateCount, &c.int64s)
	s := &request.Sampling
	countNonNull(s.Temperature, &c.float64s)
	countNonNull(s.TopP, &c.float64s)
	countNonNull(s.TopK, &c.int64s)
	countNonNull(s.MinP, &c.float64s)
	countNonNull(s.RepetitionPenalty, &c.float64s)
	countNonNull(s.MaxOutputTokens, &c.int64s)
	countNonNull(s.Seed, &c.int64s)
	countNonNull(s.FrequencyPenalty, &c.float64s)
	countNonNull(s.PresencePenalty, &c.float64s)
	countNonNull(s.AutomaticOutputCap, &c.int64s)
	countNonNull(s.AutomaticInputTokens, &c.int64s)
	c.strings += len(s.Stop)
	countNonNull(request.OutputFormat.Strict, &c.bools)
	countNonNull(request.ReasoningBudgetTokens, &c.int64s)
	countNonNull(request.StreamOptions.IncludeUsage, &c.bools)
	countNonNull(request.StreamOptions.IncludeObfuscation, &c.bools)
	countNonNull(request.Store, &c.bools)
	countNonNull(request.AutoStore, &c.bools)
	c.rawBytes += len(request.OutputFormat.Schema) + len(request.ChatTemplateKwargs) +
		len(request.ContextManagement) + len(request.Safeguards)
	for _, raw := range request.ExtensionFields {
		c.rawBytes += len(raw)
	}
	for _, item := range request.InputToolItems {
		c.rawBytes += len(item.Raw)
		c.strings += len(item.Names)
	}
	if request.ToolChanges != nil {
		countTools(request.ToolChanges.Declared, c)
		c.strings += len(request.ToolChanges.Offered) + len(request.ToolChanges.Names)
	}
}

func countNonNull[T any](p *T, counter *int) {
	if p != nil {
		*counter++
	}
}

func countInstructions(instructions []InstructionBlock, c *cloneCounts) {
	for i := range instructions {
		if len(instructions[i].Content) > 0 {
			countContents(instructions[i].Content, c)
		}
	}
}

func countMessages(messages []Message, c *cloneCounts) {
	for i := range messages {
		m := &messages[i]
		if len(m.Content) > 0 {
			countContents(m.Content, c)
		}
		if len(m.ExtraContent) > 0 {
			c.rawBytes += len(m.ExtraContent)
		}
		if len(m.JoiningTools) > 0 {
			c.strings += len(m.JoiningTools)
		}
		if len(m.ToolChanges) > 0 {
			c.toolChanges += len(m.ToolChanges)
			for j := range m.ToolChanges {
				c.rawBytes += len(m.ToolChanges[j].Raw)
			}
		}
	}
}

func countTools(tools []Tool, c *cloneCounts) {
	for i := range tools {
		countTool(&tools[i], c)
	}
}

func countTool(t *Tool, c *cloneCounts) {
	c.tools++
	countNonNull(t.Strict, &c.bools)
	c.rawBytes += len(t.InputSchema) + len(t.Raw)
	if t.CustomFormat != nil {
		c.customFormats++
	}
	if t.Cache != nil {
		c.caches++
	}
	if t.Replaced != nil {
		countTool(t.Replaced, c)
	}
}

func countContents(contents []Content, c *cloneCounts) {
	c.contents += len(contents)
	for i := range contents {
		item := &contents[i]
		if item.Citations == nil && item.Cache == nil && item.ToolCall == nil &&
			item.ToolResult == nil && item.GeneratedImage == nil && item.ReasoningDetail == nil && item.Raw == nil {
			continue
		}
		c.citations += len(item.Citations)
		if item.Cache != nil {
			c.caches++
		}
		if item.ToolCall != nil {
			c.toolCalls++
			c.rawBytes += len(item.ToolCall.ExtraContent)
		}
		if item.ToolResult != nil {
			c.toolResults++
			countNonNull(item.ToolResult.IsError, &c.bools)
			if len(item.ToolResult.Content) > 0 {
				countContents(item.ToolResult.Content, c)
			}
		}
		if item.GeneratedImage != nil {
			c.generatedImages++
			countNonNull(item.GeneratedImage.PartialIndex, &c.int64s)
		}
		if item.ReasoningDetail != nil {
			c.reasoning++
			countNonNull(item.ReasoningDetail.Index, &c.int64s)
		}
		c.rawBytes += len(item.Raw)
	}
}

func (request *Request) detachInto(cloned *Request, a *cloneArena) {
	*cloned = *request
	if request.Instructions != nil {
		cloned.Instructions = a.cloneInstructions(request.Instructions)
	}
	if request.Messages != nil {
		cloned.Messages = a.cloneMessages(request.Messages)
	}
	if request.Tools != nil {
		cloned.Tools = a.cloneTools(request.Tools)
	}
	if request.ImageGeneration != nil {
		cloned.ImageGeneration = a.cloneImageGeneration(request.ImageGeneration)
	}
	if request.SpeechGeneration != nil {
		cloned.SpeechGeneration = a.cloneSpeechGeneration(request.SpeechGeneration)
	}
	if request.ParallelToolCalls != nil {
		cloned.ParallelToolCalls = a.cloneBool(request.ParallelToolCalls)
	}
	if request.CandidateCount != nil {
		cloned.CandidateCount = a.cloneInt64(request.CandidateCount)
	}
	request.detachSampling(&cloned.Sampling, a)
	if request.OutputFormat.Strict != nil {
		cloned.OutputFormat.Strict = a.cloneBool(request.OutputFormat.Strict)
	}
	if request.OutputFormat.Schema != nil {
		cloned.OutputFormat.Schema = a.cloneRaw(request.OutputFormat.Schema)
	}
	if request.ReasoningBudgetTokens != nil {
		cloned.ReasoningBudgetTokens = a.cloneInt64(request.ReasoningBudgetTokens)
	}
	if request.StreamOptions.IncludeUsage != nil {
		cloned.StreamOptions.IncludeUsage = a.cloneBool(request.StreamOptions.IncludeUsage)
	}
	if request.StreamOptions.IncludeObfuscation != nil {
		cloned.StreamOptions.IncludeObfuscation = a.cloneBool(request.StreamOptions.IncludeObfuscation)
	}
	if request.Metadata != nil {
		cloned.Metadata = maps.Clone(request.Metadata)
	}
	if request.Store != nil {
		cloned.Store = a.cloneBool(request.Store)
	}
	if request.AutoStore != nil {
		cloned.AutoStore = a.cloneBool(request.AutoStore)
	}
	if request.ChatTemplateKwargs != nil {
		cloned.ChatTemplateKwargs = a.cloneRaw(request.ChatTemplateKwargs)
	}
	if request.ContextManagement != nil {
		cloned.ContextManagement = a.cloneRaw(request.ContextManagement)
	}
	if request.Safeguards != nil {
		cloned.Safeguards = a.cloneRaw(request.Safeguards)
	}
	if request.CacheSalt != nil {
		cloned.CacheSalt = a.cloneString(request.CacheSalt)
	}
	if request.ExtensionFields != nil {
		cloned.ExtensionFields = a.cloneRawMap(request.ExtensionFields)
	}
	if request.ToolNameOrigins != nil {
		cloned.ToolNameOrigins = maps.Clone(request.ToolNameOrigins)
	}
	if request.InputToolItems != nil {
		cloned.InputToolItems = a.cloneInputToolItems(request.InputToolItems)
	}
	if request.ToolChanges != nil {
		cloned.ToolChanges = a.cloneToolChanges(request.ToolChanges)
	}
}

func (request *Request) detachSampling(dst *Sampling, a *cloneArena) {
	s := &request.Sampling
	if s.Temperature != nil {
		dst.Temperature = a.cloneFloat64(s.Temperature)
	}
	if s.TopP != nil {
		dst.TopP = a.cloneFloat64(s.TopP)
	}
	if s.TopK != nil {
		dst.TopK = a.cloneInt64(s.TopK)
	}
	if s.MinP != nil {
		dst.MinP = a.cloneFloat64(s.MinP)
	}
	if s.LogitBias != nil {
		dst.LogitBias = maps.Clone(s.LogitBias)
	}
	if s.RepetitionPenalty != nil {
		dst.RepetitionPenalty = a.cloneFloat64(s.RepetitionPenalty)
	}
	if s.MaxOutputTokens != nil {
		dst.MaxOutputTokens = a.cloneInt64(s.MaxOutputTokens)
	}
	if s.Seed != nil {
		dst.Seed = a.cloneInt64(s.Seed)
	}
	if s.FrequencyPenalty != nil {
		dst.FrequencyPenalty = a.cloneFloat64(s.FrequencyPenalty)
	}
	if s.PresencePenalty != nil {
		dst.PresencePenalty = a.cloneFloat64(s.PresencePenalty)
	}
	if s.Stop != nil {
		dst.Stop = a.cloneStrings(s.Stop)
	}
	if s.AutomaticOutputCap != nil {
		dst.AutomaticOutputCap = a.cloneInt64(s.AutomaticOutputCap)
	}
	if s.AutomaticInputTokens != nil {
		dst.AutomaticInputTokens = a.cloneInt64(s.AutomaticInputTokens)
	}
}

func (a *cloneArena) cloneInstructions(src []InstructionBlock) []InstructionBlock {
	if len(src) == 0 {
		return []InstructionBlock{}
	}
	dst := make([]InstructionBlock, len(src))
	for i := range src {
		s := &src[i]
		d := &dst[i]
		if s.Role != "" {
			d.Role = s.Role
		}
		if s.Content != nil {
			d.Content = a.cloneContents(s.Content)
		}
		if s.Name != "" {
			d.Name = s.Name
		}
		if s.Position != 0 {
			d.Position = s.Position
		}
	}
	return dst
}

func (a *cloneArena) cloneMessages(src []Message) []Message {
	if len(src) == 0 {
		return []Message{}
	}
	dst := make([]Message, len(src))
	for i := range src {
		m := &src[i]
		d := &dst[i]
		if m.ID != "" {
			d.ID = m.ID
		}
		if m.Role != "" {
			d.Role = m.Role
		}
		if m.Content != nil {
			d.Content = a.cloneContents(m.Content)
		}
		if m.ReasoningEffort != "" {
			d.ReasoningEffort = m.ReasoningEffort
		}
		if m.Name != "" {
			d.Name = m.Name
		}
		if m.Phase != "" {
			d.Phase = m.Phase
		}
		if m.WithToolResults {
			d.WithToolResults = true
		}
		if m.ToolResultMedia {
			d.ToolResultMedia = true
		}
		if m.SourcePosition != 0 {
			d.SourcePosition = m.SourcePosition
		}
		if m.ToolChanges != nil {
			d.ToolChanges = a.cloneMessageToolChanges(m.ToolChanges)
		}
		if m.JoiningTools != nil {
			d.JoiningTools = a.cloneStrings(m.JoiningTools)
		}
		if m.ClearAt != "" {
			d.ClearAt = m.ClearAt
		}
		if m.ExtraContent != nil {
			d.ExtraContent = a.cloneRaw(m.ExtraContent)
		}
	}
	return dst
}

func (a *cloneArena) cloneContents(src []Content) []Content {
	if len(src) == 0 {
		return []Content{}
	}
	pos := a.contentsPos
	a.contentsPos += len(src)
	dst := a.contents[pos:a.contentsPos:a.contentsPos]
	for i := range src {
		a.fillContent(&dst[i], &src[i])
	}
	return dst
}

func (a *cloneArena) fillContent(d, s *Content) {
	if s.Kind != "" {
		d.Kind = s.Kind
	}
	if s.Text != "" {
		d.Text = s.Text
	}
	if s.Citations == nil && s.Cache == nil && s.ToolCall == nil &&
		s.ToolResult == nil && s.GeneratedImage == nil && s.ReasoningDetail == nil && s.Raw == nil {
		a.fillContentOptionalText(d, s)
		return
	}
	if s.Citations != nil {
		d.Citations = a.cloneCitations(s.Citations)
	}
	if s.Cache != nil {
		d.Cache = a.cloneCacheDirective(s.Cache)
	}
	if s.ToolCall != nil {
		d.ToolCall = a.cloneToolCall(s.ToolCall)
	}
	if s.ToolResult != nil {
		d.ToolResult = a.cloneToolResult(s.ToolResult)
	}
	if s.GeneratedImage != nil {
		d.GeneratedImage = a.cloneGeneratedImage(s.GeneratedImage)
	}
	if s.ReasoningDetail != nil {
		d.ReasoningDetail = a.cloneReasoningDetail(s.ReasoningDetail)
	}
	if s.Raw != nil {
		d.Raw = a.cloneRaw(s.Raw)
	}
	a.fillContentOptionalText(d, s)
}

func (a *cloneArena) fillContentOptionalText(d, s *Content) {
	if s.MediaType != "" {
		d.MediaType = s.MediaType
	}
	if s.URL != "" {
		d.URL = s.URL
	}
	if s.Data != "" {
		d.Data = s.Data
	}
	if s.FileID != "" {
		d.FileID = s.FileID
	}
	if s.Filename != "" {
		d.Filename = s.Filename
	}
	if s.Detail != "" {
		d.Detail = s.Detail
	}
	if s.Signature != "" {
		d.Signature = s.Signature
	}
	if s.Reasoning != "" {
		d.Reasoning = s.Reasoning
	}
	if s.RawFormat != "" {
		d.RawFormat = s.RawFormat
	}
	if s.ToolReference != "" {
		d.ToolReference = s.ToolReference
	}
}

func (a *cloneArena) cloneTools(src []Tool) []Tool {
	if len(src) == 0 {
		return []Tool{}
	}
	pos := a.toolsPos
	a.toolsPos += len(src)
	dst := a.tools[pos:a.toolsPos:a.toolsPos]
	for i := range src {
		a.fillTool(&dst[i], &src[i])
	}
	return dst
}

func (a *cloneArena) fillTool(d, s *Tool) {
	if s.Kind != "" {
		d.Kind = s.Kind
	}
	if s.Name != "" {
		d.Name = s.Name
	}
	if s.Description != "" {
		d.Description = s.Description
	}
	if s.Strict != nil {
		d.Strict = a.cloneBool(s.Strict)
	}
	if s.InputSchema != nil {
		d.InputSchema = a.cloneRaw(s.InputSchema)
	}
	if s.CustomFormat != nil {
		d.CustomFormat = a.cloneCustomToolFormat(s.CustomFormat)
	}
	if s.Cache != nil {
		d.Cache = a.cloneCacheDirective(s.Cache)
	}
	if s.Namespace != "" {
		d.Namespace = s.Namespace
	}
	if s.LocalName != "" {
		d.LocalName = s.LocalName
	}
	if s.NamespaceDescription != "" {
		d.NamespaceDescription = s.NamespaceDescription
	}
	if s.Raw != nil {
		d.Raw = a.cloneRaw(s.Raw)
	}
	if s.RawFormat != "" {
		d.RawFormat = s.RawFormat
	}
	if s.InputItem != 0 {
		d.InputItem = s.InputItem
	}
	if s.Replaced != nil {
		d.Replaced = a.cloneReplacedTool(s.Replaced)
	}
	if s.DeferLoading {
		d.DeferLoading = true
	}
}

func (a *cloneArena) cloneReplacedTool(src *Tool) *Tool {
	idx := a.toolsPos
	a.toolsPos++
	dst := &a.tools[idx]
	a.fillTool(dst, src)
	return dst
}

func (a *cloneArena) cloneInputToolItems(src []InputToolItem) []InputToolItem {
	if len(src) == 0 {
		return []InputToolItem{}
	}
	dst := make([]InputToolItem, len(src))
	for i := range src {
		s := &src[i]
		d := &dst[i]
		if s.Raw != nil {
			d.Raw = a.cloneRaw(s.Raw)
		}
		if s.Instructions != 0 {
			d.Instructions = s.Instructions
		}
		if s.Messages != 0 {
			d.Messages = s.Messages
		}
		if s.Names != nil {
			d.Names = a.cloneStrings(s.Names)
		}
	}
	return dst
}

func (a *cloneArena) cloneToolChanges(src *ToolChanges) *ToolChanges {
	dst := &ToolChanges{Blocks: src.Blocks}
	if src.Declared != nil {
		dst.Declared = a.cloneTools(src.Declared)
	}
	if src.Offered != nil {
		dst.Offered = a.cloneStrings(src.Offered)
	}
	if src.Names != nil {
		dst.Names = a.cloneStrings(src.Names)
	}
	return dst
}

func (a *cloneArena) cloneMessageToolChanges(src []ToolChange) []ToolChange {
	if len(src) == 0 {
		return []ToolChange{}
	}
	pos := a.toolChangesPos
	a.toolChangesPos += len(src)
	dst := a.toolChanges[pos:a.toolChangesPos:a.toolChangesPos]
	for i := range src {
		s := &src[i]
		d := &dst[i]
		if s.Raw != nil {
			d.Raw = a.cloneRaw(s.Raw)
		}
		if s.Name != "" {
			d.Name = s.Name
		}
		if s.Removes {
			d.Removes = true
		}
	}
	return dst
}

func (a *cloneArena) cloneImageGeneration(src *ImageGenerationOptions) *ImageGenerationOptions {
	cp := *src
	if cp.OutputCompression != nil {
		cp.OutputCompression = a.cloneInt64(cp.OutputCompression)
	}
	if cp.InputImageMask != nil {
		cp.InputImageMask = a.cloneImageGenerationMask(cp.InputImageMask)
	}
	if cp.PartialImages != nil {
		cp.PartialImages = a.cloneInt64(cp.PartialImages)
	}
	return &cp
}

func (a *cloneArena) cloneSpeechGeneration(src *SpeechGenerationOptions) *SpeechGenerationOptions {
	if src.Fields == nil {
		return &SpeechGenerationOptions{}
	}
	return &SpeechGenerationOptions{Fields: a.cloneRawMap(src.Fields)}
}

func (a *cloneArena) cloneCitations(src []Citation) []Citation {
	if len(src) == 0 {
		return []Citation{}
	}
	pos := a.citationsPos
	a.citationsPos += len(src)
	dst := a.citations[pos:a.citationsPos:a.citationsPos]
	copy(dst, src)
	return dst
}

func (a *cloneArena) cloneToolCall(src *ToolCall) *ToolCall {
	idx := a.toolCallsPos
	a.toolCallsPos++
	dst := &a.toolCalls[idx]
	if src.Kind != "" {
		dst.Kind = src.Kind
	}
	if src.KindKnown {
		dst.KindKnown = true
	}
	if src.ID != "" {
		dst.ID = src.ID
	}
	if src.Name != "" {
		dst.Name = src.Name
	}
	if src.Arguments != "" {
		dst.Arguments = src.Arguments
	}
	if src.Namespace != "" {
		dst.Namespace = src.Namespace
	}
	if src.ExtraContent != nil {
		dst.ExtraContent = a.cloneRaw(src.ExtraContent)
	}
	return dst
}

func (a *cloneArena) cloneToolResult(src *ToolResult) *ToolResult {
	idx := a.toolResultsPos
	a.toolResultsPos++
	dst := &a.toolResults[idx]
	if src.Kind != "" {
		dst.Kind = src.Kind
	}
	if src.CallID != "" {
		dst.CallID = src.CallID
	}
	if src.Content != nil {
		dst.Content = a.cloneContents(src.Content)
	}
	if src.IsError != nil {
		dst.IsError = a.cloneBool(src.IsError)
	}
	if src.DeferredLink {
		dst.DeferredLink = true
	}
	return dst
}

func (a *cloneArena) cloneGeneratedImage(src *GeneratedImage) *GeneratedImage {
	idx := a.genImagesPos
	a.genImagesPos++
	dst := &a.generatedImages[idx]
	if src.Status != "" {
		dst.Status = src.Status
	}
	if src.Result != nil {
		dst.Result = a.cloneString(src.Result)
	}
	if src.PartialIndex != nil {
		dst.PartialIndex = a.cloneInt64(src.PartialIndex)
	}
	if src.PartialImage != "" {
		dst.PartialImage = src.PartialImage
	}
	if src.Size != "" {
		dst.Size = src.Size
	}
	if src.Quality != "" {
		dst.Quality = src.Quality
	}
	if src.Background != "" {
		dst.Background = src.Background
	}
	if src.OutputFormat != "" {
		dst.OutputFormat = src.OutputFormat
	}
	return dst
}

func (a *cloneArena) cloneReasoningDetail(src *ReasoningDetail) *ReasoningDetail {
	idx := a.reasoningPos
	a.reasoningPos++
	dst := &a.reasoning[idx]
	if src.Type != "" {
		dst.Type = src.Type
	}
	if src.ID != (OptionalString{}) {
		dst.ID = src.ID
	}
	if src.Format != (OptionalString{}) {
		dst.Format = src.Format
	}
	if src.Index != nil {
		dst.Index = a.cloneInt64(src.Index)
	}
	if src.Text != (OptionalString{}) {
		dst.Text = src.Text
	}
	if src.Signature != (OptionalString{}) {
		dst.Signature = src.Signature
	}
	if src.Summary != (OptionalString{}) {
		dst.Summary = src.Summary
	}
	if src.Data != (OptionalString{}) {
		dst.Data = src.Data
	}
	if src.ToolName != (OptionalString{}) {
		dst.ToolName = src.ToolName
	}
	if src.ToolCallID != (OptionalString{}) {
		dst.ToolCallID = src.ToolCallID
	}
	if src.Arguments != (OptionalString{}) {
		dst.Arguments = src.Arguments
	}
	if src.Result != (OptionalString{}) {
		dst.Result = src.Result
	}
	return dst
}

func (a *cloneArena) cloneCacheDirective(src *CacheDirective) *CacheDirective {
	idx := a.cachesPos
	a.cachesPos++
	dst := &a.caches[idx]
	if src.Type != "" {
		dst.Type = src.Type
	}
	if src.TTL != "" {
		dst.TTL = src.TTL
	}
	return dst
}

func (a *cloneArena) cloneCustomToolFormat(src *CustomToolFormat) *CustomToolFormat {
	idx := a.customFmtPos
	a.customFmtPos++
	dst := &a.customFormats[idx]
	if src.Syntax != "" {
		dst.Syntax = src.Syntax
	}
	if src.Definition != "" {
		dst.Definition = src.Definition
	}
	return dst
}

func (a *cloneArena) cloneImageGenerationMask(src *ImageGenerationMask) *ImageGenerationMask {
	cp := *src
	return &cp
}

func (a *cloneArena) cloneRawMap(src map[string]json.RawMessage) map[string]json.RawMessage {
	if src == nil {
		return nil
	}
	dst := make(map[string]json.RawMessage, len(src))
	for key, value := range src {
		dst[key] = a.cloneRaw(value)
	}
	return dst
}

func (a *cloneArena) cloneStrings(src []string) []string {
	if len(src) == 0 {
		return []string{}
	}
	pos := a.stringsPos
	a.stringsPos += len(src)
	dst := a.strings[pos:a.stringsPos:a.stringsPos]
	copy(dst, src)
	return dst
}

func (a *cloneArena) cloneBool(src *bool) *bool {
	idx := a.boolsPos
	a.boolsPos++
	dst := &a.bools[idx]
	*dst = *src
	return dst
}

func (a *cloneArena) cloneInt64(src *int64) *int64 {
	idx := a.int64sPos
	a.int64sPos++
	dst := &a.int64s[idx]
	*dst = *src
	return dst
}

func (a *cloneArena) cloneFloat64(src *float64) *float64 {
	idx := a.float64sPos
	a.float64sPos++
	dst := &a.float64s[idx]
	*dst = *src
	return dst
}

func (a *cloneArena) cloneString(src *string) *string {
	cp := *src
	return &cp
}

func (a *cloneArena) cloneRaw(src json.RawMessage) json.RawMessage {
	if len(src) == 0 {
		return json.RawMessage{}
	}
	pos := a.rawPos
	a.rawPos += len(src)
	dst := a.raw[pos:a.rawPos:a.rawPos]
	copy(dst, src)
	return dst
}

// holdsReferences reports whether values of type t can contain shared mutable
// references. Tests use it to ensure unexported struct fields do not hide
// reference types that Clone cannot reach.
func holdsReferences(t reflect.Type) bool {
	switch t.Kind() {
	case reflect.Pointer, reflect.Slice, reflect.Map, reflect.Interface, reflect.Func, reflect.Chan:
		return true
	case reflect.Struct:
		for i := range t.NumField() {
			if holdsReferences(t.Field(i).Type) {
				return true
			}
		}
		return false
	case reflect.Array:
		return holdsReferences(t.Elem())
	default:
		return false
	}
}
