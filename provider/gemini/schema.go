package gemini

import (
	"bytes"
	"encoding/json"
	"maps"
	"math/big"
	"net/url"
	"slices"
	"strconv"
	"strings"
)

// Inline references can turn a small schema into a large tree.
const (
	maxGeminiSchemaDepth = 64
	maxGeminiSchemaNodes = 4096
)

type geminiSchemaConverter struct {
	root      map[string]any
	active    map[string]bool
	surface   APISurface
	remaining int
	exhausted bool
}

// cleanGeminiSchema projects a tool's JSON Schema onto Vertex v1beta1 Schema.
// Interactions uses the same field subset with JSON Schema's lowercase types.
func cleanGeminiSchema(raw json.RawMessage, surface APISurface) map[string]any {
	if !json.Valid(raw) {
		return nil
	}
	decoder := json.NewDecoder(bytes.NewReader(raw))
	decoder.UseNumber()
	var root map[string]any
	if decoder.Decode(&root) != nil || root == nil {
		return nil
	}

	c := geminiSchemaConverter{root: root, active: map[string]bool{}, surface: surface, remaining: maxGeminiSchemaNodes}
	expanded := c.expand(root, 0)
	c.remaining = maxGeminiSchemaNodes
	out := c.render(expanded, "object")
	if c.exhausted {
		return map[string]any{"type": c.wireType("object")}
	}
	return out
}

func (c *geminiSchemaConverter) visit() bool {
	if c.remaining == 0 {
		c.exhausted = true
	}
	if c.exhausted {
		return false
	}
	c.remaining--
	return true
}

// Expand references and intersections before filtering required properties.
// A fragment can require a property declared in another fragment.
func (c *geminiSchemaConverter) expand(raw map[string]any, depth int) map[string]any {
	if depth > maxGeminiSchemaDepth {
		c.exhausted = true
	}
	if !c.visit() {
		return nil
	}

	node := maps.Clone(raw)
	for _, key := range []string{"$ref", "ref", "$defs", "definitions", "defs", "allOf", "anyOf", "oneOf", "prefixItems", "properties", "items"} {
		delete(node, key)
	}
	properties, _ := raw["properties"].(map[string]any)
	if len(properties) > 0 {
		children := make(map[string]any, len(properties))
		for name, value := range properties {
			if c.exhausted {
				return nil
			}
			if child, ok := value.(map[string]any); ok {
				children[name] = c.expand(child, depth+1)
			}
		}
		if len(children) > 0 {
			node["properties"] = children
		}
	}
	for _, key := range []string{"anyOf", "oneOf"} {
		alternatives, _ := raw[key].([]any)
		for _, alt := range alternatives {
			if c.exhausted {
				return nil
			}
			if branch, ok := alt.(map[string]any); ok {
				if expanded := c.expand(branch, depth+1); len(expanded) > 0 {
					branches, _ := node["anyOf"].([]map[string]any)
					node["anyOf"] = append(branches, expanded)
				}
			}
		}
	}
	if child, ok := raw["items"].(map[string]any); ok {
		node["items"] = c.expand(child, depth+1)
	} else {
		tuple, _ := raw["prefixItems"].([]any)
		if len(tuple) == 0 {
			tuple, _ = raw["items"].([]any)
		}
		if len(tuple) > 0 {
			node["items"] = c.expand(map[string]any{"anyOf": tuple}, depth+1)
		}
	}
	for _, key := range []string{"$ref", "ref"} {
		if ref, ok := raw[key].(string); ok {
			node = mergeGeminiSchemas(node, c.expandRef(ref, depth))
		}
	}
	intersections, _ := raw["allOf"].([]any)
	for _, alt := range intersections {
		if c.exhausted {
			return nil
		}
		if branch, ok := alt.(map[string]any); ok {
			node = mergeGeminiSchemas(node, c.expand(branch, depth+1))
		}
	}
	return node
}

var geminiPointerEscapes = strings.NewReplacer("~1", "/", "~0", "~")

func (c *geminiSchemaConverter) expandRef(ref string, depth int) map[string]any {
	fragment, local := strings.CutPrefix(ref, "#")
	if !local {
		return nil
	}
	pointer, err := url.PathUnescape(fragment)
	if err != nil || c.active[pointer] {
		return nil
	}
	var value any = c.root
	if pointer != "" {
		path, ok := strings.CutPrefix(pointer, "/")
		if !ok {
			return nil
		}
		for part := range strings.SplitSeq(path, "/") {
			token := geminiPointerEscapes.Replace(part)
			switch parent := value.(type) {
			case map[string]any:
				value = parent[token]
			case []any:
				i, err := strconv.Atoi(token)
				if err != nil || i < 0 || i >= len(parent) || strconv.Itoa(i) != token {
					return nil
				}
				value = parent[i]
			default:
				return nil
			}
		}
	}
	target, ok := value.(map[string]any)
	if !ok {
		return nil
	}
	c.active[pointer] = true
	out := c.expand(target, depth+1)
	delete(c.active, pointer)
	return out
}

// Keep the preferred fragment's values for overlapping constraints, and
// combine object fields and required names across fragments.
func mergeGeminiSchemas(preferred, other map[string]any) map[string]any {
	if len(other) == 0 {
		return preferred
	}
	out := maps.Clone(other)
	maps.Copy(out, preferred)
	if props, ok := preferred["properties"].(map[string]any); ok {
		if inherited, ok := other["properties"].(map[string]any); ok {
			merged := maps.Clone(inherited)
			maps.Copy(merged, props)
			out["properties"] = merged
		}
	}
	if extra, ok := other["required"].([]any); ok {
		required, _ := preferred["required"].([]any)
		out["required"] = slices.Concat(required, extra)
	}
	return out
}

var geminiAnnotations = []string{"title", "description", "default", "example"}

func (c *geminiSchemaConverter) render(node map[string]any, fallback string) map[string]any {
	common := maps.Clone(node)
	for _, key := range geminiAnnotations {
		delete(common, key)
	}
	var branches []map[string]any
	nullable, _ := node["nullable"].(bool)
	c.appendBranches(common, fallback, &branches, &nullable)
	out := map[string]any{}
	switch len(branches) {
	case 0:
		out["type"] = c.wireType(fallback)
	case 1:
		out = branches[0]
	default:
		out["anyOf"] = branches
	}
	if nullable {
		out["nullable"] = true
	}
	copyGeminiFields(out, node, "title", "description", "default", "example")
	return out
}

func (c *geminiSchemaConverter) appendBranches(node map[string]any, fallback string, branches *[]map[string]any, nullable *bool) {
	if !c.visit() {
		return
	}
	if alternatives, _ := node["anyOf"].([]map[string]any); len(alternatives) > 0 {
		common := maps.Clone(node)
		delete(common, "anyOf")
		for _, alt := range alternatives {
			if c.exhausted {
				return
			}
			c.appendBranches(mergeGeminiSchemas(alt, common), fallback, branches, nullable)
		}
		return
	}
	kinds, enum, allowsNull := geminiSchemaTypes(node, fallback)
	*nullable = *nullable || allowsNull
	for _, kind := range kinds {
		branch := c.renderType(node, kind)
		if kind == "string" && len(enum) > 0 {
			branch["enum"] = enum
		}
		*branches = append(*branches, branch)
	}
}

func geminiSchemaTypes(node map[string]any, fallback string) ([]string, []string, bool) {
	nullable, _ := node["nullable"].(bool)
	rawTypes, ok := node["type"].([]any)
	if !ok {
		rawTypes = []any{node["type"]}
	}
	var kinds []string
	explicitNull := false
	for _, value := range rawTypes {
		name, _ := value.(string)
		switch kind := strings.ToLower(strings.TrimSpace(name)); kind {
		case "null":
			explicitNull = true
		case "array", "object", "boolean", "integer", "number", "string":
			if !slices.Contains(kinds, kind) {
				kinds = append(kinds, kind)
			}
		}
	}

	values, _ := node["enum"].([]any)
	if literal, ok := node["const"]; ok {
		values = []any{literal}
		if literal != nil && len(kinds) == 0 {
			fallback = geminiLiteralType(literal)
		}
	}
	var enum []string
	seen := make(map[string]bool)
	stringsOnly := true
	nullOnly := len(values) > 0
	for _, value := range values {
		switch v := value.(type) {
		case nil:
			nullable = true
		case string:
			nullOnly = false
			if !seen[v] {
				enum = append(enum, v)
				seen[v] = true
			}
		default:
			nullOnly = false
			stringsOnly = false
		}
	}
	if !stringsOnly {
		enum = nil
	}
	if nullOnly || (len(kinds) == 0 && explicitNull) {
		return nil, nil, true
	}
	if len(kinds) == 0 {
		switch {
		case node["properties"] != nil || node["required"] != nil:
			kinds = []string{"object"}
		case node["items"] != nil:
			kinds = []string{"array"}
		case len(enum) > 0:
			kinds = []string{"string"}
		default:
			kinds = []string{fallback}
		}
	}
	return kinds, enum, nullable || explicitNull
}

func geminiLiteralType(value any) string {
	switch value.(type) {
	case json.Number:
		return "number"
	case bool:
		return "boolean"
	case []any:
		return "array"
	case map[string]any:
		return "object"
	default:
		return "string"
	}
}

func (c *geminiSchemaConverter) wireType(kind string) string {
	if c.surface == SurfaceInteractions {
		return kind
	}
	return strings.ToUpper(kind)
}

func (c *geminiSchemaConverter) renderType(node map[string]any, kind string) map[string]any {
	out := map[string]any{"type": c.wireType(kind)}
	copyGeminiFields(out, node, "format", "title", "description", "default", "example")
	switch kind {
	case "array":
		items, _ := node["items"].(map[string]any)
		out["items"] = c.render(items, "string")
		copyGeminiFields(out, node, "minItems", "maxItems")
	case "object":
		props, _ := node["properties"].(map[string]any)
		if len(props) > 0 {
			children := make(map[string]any, len(props))
			for name, child := range props {
				if c.exhausted {
					return out
				}
				value, _ := child.(map[string]any)
				children[name] = c.render(value, "string")
			}
			out["properties"] = children
			for _, key := range []string{"required", "propertyOrdering"} {
				if names := geminiPropertyNames(node[key], children); len(names) > 0 {
					out[key] = names
				}
			}
		}
		copyGeminiFields(out, node, "minProperties", "maxProperties")
	case "integer", "number":
		copyGeminiFields(out, node, "minimum", "maximum")
	case "string":
		copyGeminiFields(out, node, "pattern", "minLength", "maxLength")
	}
	return out
}

func geminiPropertyNames(value any, props map[string]any) []string {
	list, _ := value.([]any)
	var names []string
	seen := make(map[string]bool)
	for _, item := range list {
		if name, ok := item.(string); ok && props[name] != nil && !seen[name] {
			names = append(names, name)
			seen[name] = true
		}
	}
	return names
}

func geminiSchemaCount(value any) (int64, bool) {
	switch n := value.(type) {
	case string:
		count, err := strconv.ParseInt(n, 10, 64)
		return count, err == nil && count >= 0
	case json.Number:
		if count, err := n.Int64(); err == nil {
			return count, count >= 0
		}
		// Accept integral JSON numbers written with a decimal or exponent.
		// Check precision before converting so large counts cannot round up.
		parsed, _, err := big.ParseFloat(n.String(), 10, 64, big.ToZero)
		if err == nil && parsed.Acc() == big.Exact {
			count, accuracy := parsed.Int64()
			return count, accuracy == big.Exact && count >= 0
		}
	}
	return 0, false
}

// Only fields in the portable Vertex Schema subset are emitted. Structural
// fields (type, anyOf, items, properties, required, enum) are built separately.
func copyGeminiFields(out, node map[string]any, fields ...string) {
	for _, key := range fields {
		value, exists := node[key]
		if !exists {
			continue
		}
		switch key {
		case "format", "title", "description", "pattern":
			if text, ok := value.(string); ok {
				out[key] = text
			}
		case "minItems", "maxItems", "minProperties", "maxProperties", "minLength", "maxLength":
			if count, ok := geminiSchemaCount(value); ok {
				out[key] = count
			}
		case "minimum", "maximum":
			if n, ok := value.(json.Number); ok {
				if _, err := n.Float64(); err == nil {
					out[key] = n
				}
			}
		case "default", "example":
			// google.protobuf.Value stores all JSON numbers as doubles.
			raw, err := json.Marshal(value)
			var data any
			if err == nil && json.Unmarshal(raw, &data) == nil {
				out[key] = data
			}
		}
	}
}
