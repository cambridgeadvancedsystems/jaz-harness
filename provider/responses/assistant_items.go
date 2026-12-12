package responses

import (
	"encoding/json"
	"maps"
	"slices"
	"strconv"
	"strings"

	"github.com/cambridgeadvancedsystems/jaz-harness/provider"
)

type assistantItems struct {
	items map[string]*assistantItem
	emit  provider.StreamCallback
}

type assistantItem struct {
	phase string
	parts map[int]*assistantPart
}

type assistantPart struct {
	text  strings.Builder
	phase string
}

func partID(id string, index int) string {
	if id == "" {
		return ""
	}
	return id + ":" + strconv.Itoa(index)
}

func (s assistantItems) item(id string) *assistantItem {
	item := s.items[id]
	if item == nil {
		item = &assistantItem{parts: make(map[int]*assistantPart)}
		s.items[id] = item
	}
	return item
}

func (s assistantItems) start(id, phase string) {
	if s.items == nil || id == "" || phase == "" {
		return
	}
	item := s.item(id)
	item.phase = phase
	for _, index := range slices.Sorted(maps.Keys(item.parts)) {
		part := item.parts[index]
		s.replace(id, index, part, part.text.String(), phase)
	}
}

func (s assistantItems) delta(id string, index int, text string) {
	if s.emit == nil || text == "" {
		return
	}
	chunk := provider.StreamChunk{Kind: provider.DeltaText, Text: text}
	if s.items != nil && id != "" {
		chunk.TextRunID = partID(id, index)
		item := s.item(id)
		part := item.parts[index]
		if part == nil {
			part = &assistantPart{phase: item.phase}
			item.parts[index] = part
		}
		chunk.Phase = part.phase
		part.text.WriteString(text)
	}
	s.emit(chunk)
}

func (s assistantItems) complete(raw json.RawMessage) {
	if s.items == nil {
		return
	}
	var wire struct {
		Type    string `json:"type"`
		ID      string `json:"id"`
		Phase   string `json:"phase"`
		Content []struct {
			Type string `json:"type"`
			Text string `json:"text"`
		} `json:"content"`
	}
	if json.Unmarshal(raw, &wire) != nil || wire.Type != "message" || wire.ID == "" {
		return
	}
	item := s.items[wire.ID]
	if item == nil && wire.Phase == "" {
		return
	}
	item = s.item(wire.ID)
	if wire.Phase != "" {
		item.phase = wire.Phase
	}
	for index, value := range wire.Content {
		if value.Type != "output_text" && value.Type != "text" {
			continue
		}
		part := item.parts[index]
		if part == nil {
			if value.Text == "" || item.phase == "" {
				continue
			}
			part = &assistantPart{}
			item.parts[index] = part
		}
		s.replace(wire.ID, index, part, value.Text, item.phase)
	}
}

func (s assistantItems) replace(id string, index int, part *assistantPart, text, phase string) {
	if part.text.String() == text && part.phase == phase {
		return
	}
	part.text.Reset()
	part.text.WriteString(text)
	part.phase = phase
	s.emit(provider.StreamChunk{Kind: provider.DeltaTextReplace, Text: text, TextRunID: partID(id, index), Phase: phase})
}
