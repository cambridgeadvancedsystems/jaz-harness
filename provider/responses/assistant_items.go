package responses

import (
	"encoding/json"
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

func (s assistantItems) delta(id string, index int, text string) {
	if s.emit == nil || text == "" {
		return
	}
	chunk := provider.StreamChunk{Kind: provider.DeltaText, Text: text, TextRunID: partID(id, index)}
	if id != "" {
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
	if s.emit == nil {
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
		if part.text.String() == value.Text && part.phase == item.phase {
			continue
		}
		part.text.Reset()
		part.text.WriteString(value.Text)
		part.phase = item.phase
		s.emit(provider.StreamChunk{Kind: provider.DeltaTextReplace, Text: value.Text, TextRunID: partID(wire.ID, index), Phase: item.phase})
	}
}
