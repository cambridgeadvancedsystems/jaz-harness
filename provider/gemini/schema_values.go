package gemini

import (
	"cmp"
	"encoding/json"
	"math/big"
	"slices"
	"strconv"
	"strings"
)

func geminiSchemaKinds(raw map[string]any) ([]string, []string, bool) {
	nullable, _ := raw["nullable"].(bool)
	types, ok := raw["type"].([]any)
	if !ok {
		types = []any{raw["type"]}
	}
	var kinds []string
	for _, value := range types {
		name, _ := value.(string)
		switch kind := strings.ToLower(strings.TrimSpace(name)); kind {
		case "null", "array", "object", "boolean", "integer", "number", "string":
			if !slices.Contains(kinds, kind) {
				kinds = append(kinds, kind)
			}
		}
	}

	values, _ := raw["enum"].([]any)
	if literal, exists := raw["const"]; exists {
		values = []any{literal}
		if text, ok := literal.(string); ok && slices.Contains(kinds, "string") {
			return []string{"string"}, []string{text}, false
		}
		if len(kinds) == 0 {
			switch literal.(type) {
			case nil:
				kinds = []string{"null"}
			case json.Number:
				kinds = []string{"number"}
			case bool:
				kinds = []string{"boolean"}
			case []any:
				kinds = []string{"array"}
			case map[string]any:
				kinds = []string{"object"}
			default:
				kinds = []string{"string"}
			}
		}
	}
	var enum []string
	seen := make(map[string]bool)
	stringsOnly := true
	nullOnly := len(values) > 0
	for _, value := range values {
		if value == nil {
			nullable = true
			continue
		}
		nullOnly = false
		text, ok := value.(string)
		stringsOnly = stringsOnly && ok
		if ok && !seen[text] {
			enum = append(enum, text)
			seen[text] = true
		}
	}
	if nullOnly {
		return []string{"null"}, nil, false
	}
	if !stringsOnly {
		enum = nil
	}
	if len(kinds) == 0 && len(enum) > 0 {
		kinds = []string{"string"}
	}
	if nullable && len(kinds) > 0 {
		if !slices.Contains(kinds, "null") {
			kinds = append(kinds, "null")
		}
		nullable = false
	}
	return kinds, enum, nullable
}

// nil permits any type. A non-nil empty slice is an impossible intersection.
func intersectGeminiKinds(a, b []string) []string {
	if a == nil {
		return b
	}
	if b == nil {
		return a
	}
	kinds := make([]string, 0, len(a))
	for _, kind := range a {
		switch {
		case slices.Contains(b, kind):
		case kind == "number" && slices.Contains(b, "integer"):
			kind = "integer"
		case kind == "integer" && slices.Contains(b, "number"):
		default:
			continue
		}
		if !slices.Contains(kinds, kind) {
			kinds = append(kinds, kind)
		}
	}
	return kinds
}

func intersectGeminiEnums(a, b []string) []string {
	if a == nil {
		return b
	}
	if b == nil {
		return a
	}
	allowed := make(map[string]bool, len(b))
	for _, text := range b {
		allowed[text] = true
	}
	values := make([]string, 0, len(a))
	for _, text := range a {
		if allowed[text] {
			values = append(values, text)
		}
	}
	return values
}

func geminiSchemaNames(value any) []string {
	list, _ := value.([]any)
	var names []string
	for _, item := range list {
		if name, ok := item.(string); ok {
			names = append(names, name)
		}
	}
	return names
}

func filterGeminiNames(names []string, properties map[string]*geminiToolSchema) []string {
	var filtered []string
	seen := make(map[string]bool)
	for _, name := range names {
		if properties[name] != nil && !seen[name] {
			filtered = append(filtered, name)
			seen[name] = true
		}
	}
	return filtered
}

func geminiSchemaString(value any) *string {
	if text, ok := value.(string); ok {
		return &text
	}
	return nil
}

func geminiSchemaCount(value any) *int64 {
	switch n := value.(type) {
	case string:
		if count, err := strconv.ParseInt(n, 10, 64); err == nil && count >= 0 {
			return &count
		}
	case json.Number:
		if count, err := n.Int64(); err == nil {
			if count >= 0 {
				return &count
			}
			return nil
		}
		// Integral decimal and exponent forms must fit without rounding.
		parsed, _, err := big.ParseFloat(n.String(), 10, 64, big.ToZero)
		if err == nil && parsed.Acc() == big.Exact {
			if count, accuracy := parsed.Int64(); accuracy == big.Exact && count >= 0 {
				return &count
			}
		}
	}
	return nil
}

func geminiSchemaNumber(value any) *float64 {
	if n, ok := value.(json.Number); ok {
		if number, err := n.Float64(); err == nil {
			return &number
		}
	}
	return nil
}

func geminiSchemaValue(raw map[string]any, key string) json.RawMessage {
	if value, ok := raw[key]; ok {
		encoded, err := json.Marshal(value)
		var decoded any
		// google.protobuf.Value stores all JSON numbers as doubles.
		if err == nil && json.Unmarshal(encoded, &decoded) == nil {
			return encoded
		}
	}
	return nil
}

func geminiLowerBound[T cmp.Ordered](a, b *T) *T {
	if a != nil && (b == nil || *a >= *b) {
		return a
	}
	return b
}

func geminiUpperBound[T cmp.Ordered](a, b *T) *T {
	if a != nil && (b == nil || *a <= *b) {
		return a
	}
	return b
}
