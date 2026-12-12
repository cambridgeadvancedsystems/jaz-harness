package harness

import (
	"strings"

	"github.com/cambridgeadvancedsystems/jaz-harness/provider"
)

type assistantStream struct {
	runs []*assistantRun
	byID map[string]int
}

type assistantRun struct {
	id    string
	phase string
	text  strings.Builder
}

func (s *assistantStream) apply(chunk provider.StreamChunk, typed bool) map[string]any {
	if !typed {
		if chunk.Kind == provider.DeltaTextReplace {
			return nil
		}
		chunk.TextRunID = ""
		chunk.Phase = ""
	}
	payload := map[string]any{"delta": chunk.Text}
	index := len(s.runs)
	if chunk.TextRunID == "" {
		if index > 0 && s.runs[index-1].id == "" {
			index--
		}
	} else {
		payload["text_run_id"] = chunk.TextRunID
		payload["assistant_phase"] = chunk.Phase
		if s.byID == nil {
			s.byID = make(map[string]int)
		}
		if previous, exists := s.byID[chunk.TextRunID]; exists {
			index = previous
		} else {
			s.byID[chunk.TextRunID] = index
		}
	}
	if index == len(s.runs) {
		s.runs = append(s.runs, &assistantRun{id: chunk.TextRunID})
	}
	run := s.runs[index]
	if chunk.Kind == provider.DeltaTextReplace {
		run.text.Reset()
		payload["projection_op"] = "replace"
	}
	run.phase = chunk.Phase
	run.text.WriteString(chunk.Text)
	return payload
}

func (s *assistantStream) String() string {
	var text strings.Builder
	for i := range s.runs {
		if s.runs[i].phase != "commentary" {
			text.WriteString(s.runs[i].text.String())
		}
	}
	return text.String()
}
