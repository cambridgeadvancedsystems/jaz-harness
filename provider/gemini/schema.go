package gemini

import (
	"bytes"
	"cmp"
	"encoding/json"
	"maps"
	"net/url"
	"slices"
	"strconv"
	"strings"
)

// Inlining references and distributing alternatives can both expand the input.
const (
	maxGeminiSchemaDepth = 64
	maxGeminiSchemaNodes = 4096
)

type geminiSchemaMetadata struct {
	Title       *string         `json:"title,omitempty"`
	Description *string         `json:"description,omitempty"`
	Default     json.RawMessage `json:"default,omitempty"`
	Example     json.RawMessage `json:"example,omitempty"`
}

type geminiSchemaFields struct {
	geminiSchemaMetadata
	Format        *string  `json:"format,omitempty"`
	Pattern       *string  `json:"pattern,omitempty"`
	Enum          []string `json:"enum,omitempty"`
	MinItems      *int64   `json:"minItems,omitempty"`
	MaxItems      *int64   `json:"maxItems,omitempty"`
	MinProperties *int64   `json:"minProperties,omitempty"`
	MaxProperties *int64   `json:"maxProperties,omitempty"`
	MinLength     *int64   `json:"minLength,omitempty"`
	MaxLength     *int64   `json:"maxLength,omitempty"`
	Minimum       *float64 `json:"minimum,omitempty"`
	Maximum       *float64 `json:"maximum,omitempty"`
}

// This wire type is the allowlist for the Vertex Schema subset used by tools.
type geminiToolSchema struct {
	geminiSchemaFields
	Type             string                       `json:"type,omitempty"`
	Nullable         bool                         `json:"nullable,omitempty"`
	Items            *geminiToolSchema            `json:"items,omitempty"`
	Properties       map[string]*geminiToolSchema `json:"properties,omitempty"`
	Required         []string                     `json:"required,omitempty"`
	PropertyOrdering []string                     `json:"propertyOrdering,omitempty"`
	AnyOf            []*geminiToolSchema          `json:"anyOf,omitempty"`
}

// Each choice group is a union. Groups inherited through allOf or a reference
// are conjunctive, so each output branch must select a member from every group.
type geminiSchemaFragment struct {
	fields           geminiSchemaFields
	kinds            []string
	nullable         bool
	items            *geminiSchemaFragment
	properties       map[string]*geminiSchemaFragment
	required         []string
	propertyOrdering []string
	choices          [][]*geminiSchemaFragment
}

type geminiSchemaConverter struct {
	root      map[string]any
	active    map[string]bool
	surface   APISurface
	remaining int
}

// Interactions uses JSON Schema type names while GenerateContent uses ProtoJSON
// enums. Both use the same normalized field and constraint representation.
func cleanGeminiSchema(raw json.RawMessage, surface APISurface) *geminiToolSchema {
	if !json.Valid(raw) {
		return nil
	}
	decoder := json.NewDecoder(bytes.NewReader(raw))
	decoder.UseNumber()
	var root map[string]any
	if decoder.Decode(&root) != nil || root == nil {
		return nil
	}

	c := geminiSchemaConverter{root: root, active: map[string]bool{"": true}, surface: surface, remaining: maxGeminiSchemaNodes}
	fallback := &geminiToolSchema{Type: c.wireType("object")}
	expanded := c.expand(root, 0)
	if c.remaining < 0 {
		return fallback
	}
	c.remaining = maxGeminiSchemaNodes
	out := c.project(expanded, "object")
	if c.remaining < 0 {
		return fallback
	}
	return out
}

func (c *geminiSchemaConverter) visit(depth int) bool {
	if depth > maxGeminiSchemaDepth || c.remaining <= 0 {
		c.remaining = -1
		return false
	}
	c.remaining--
	return true
}

func (c *geminiSchemaConverter) expand(raw map[string]any, depth int) *geminiSchemaFragment {
	if !c.visit(depth) {
		return nil
	}

	kinds, enum, nullable := geminiSchemaKinds(raw)
	node := &geminiSchemaFragment{
		fields: geminiSchemaFields{
			geminiSchemaMetadata: geminiSchemaMetadata{
				Title:       geminiSchemaString(raw["title"]),
				Description: geminiSchemaString(raw["description"]),
				Default:     geminiSchemaValue(raw, "default"),
				Example:     geminiSchemaValue(raw, "example"),
			},
			Format:        geminiSchemaString(raw["format"]),
			Pattern:       geminiSchemaString(raw["pattern"]),
			Enum:          enum,
			MinItems:      geminiSchemaCount(raw["minItems"]),
			MaxItems:      geminiSchemaCount(raw["maxItems"]),
			MinProperties: geminiSchemaCount(raw["minProperties"]),
			MaxProperties: geminiSchemaCount(raw["maxProperties"]),
			MinLength:     geminiSchemaCount(raw["minLength"]),
			MaxLength:     geminiSchemaCount(raw["maxLength"]),
			Minimum:       geminiSchemaNumber(raw["minimum"]),
			Maximum:       geminiSchemaNumber(raw["maximum"]),
		},
		kinds:            kinds,
		nullable:         nullable,
		required:         geminiSchemaNames(raw["required"]),
		propertyOrdering: geminiSchemaNames(raw["propertyOrdering"]),
	}
	if properties, ok := raw["properties"].(map[string]any); ok && len(properties) > 0 {
		node.properties = make(map[string]*geminiSchemaFragment, min(len(properties), c.remaining))
		for name, value := range properties {
			if c.remaining < 0 {
				return nil
			}
			if child, ok := value.(map[string]any); ok {
				node.properties[name] = c.expand(child, depth+1)
			}
		}
	}
	for _, key := range []string{"anyOf", "oneOf"} {
		if branches := c.expandChoices(raw[key], depth+1); len(branches) > 0 {
			node.choices = append(node.choices, branches)
		}
	}
	if items, ok := raw["items"].(map[string]any); ok {
		node.items = c.expand(items, depth+1)
	} else {
		tuple, _ := raw["prefixItems"].([]any)
		if len(tuple) == 0 {
			tuple, _ = raw["items"].([]any)
		}
		if choices := c.expandChoices(tuple, depth+1); len(choices) > 0 {
			node.items = &geminiSchemaFragment{choices: [][]*geminiSchemaFragment{choices}}
		}
	}
	for _, key := range []string{"$ref", "ref"} {
		if ref, ok := raw[key].(string); ok {
			target := c.expandRef(ref, depth+1)
			if target == nil && len(raw) == 1 {
				return nil
			}
			node = c.conjoin(node, target, depth+1)
		}
	}
	intersections, _ := raw["allOf"].([]any)
	for _, value := range intersections {
		if c.remaining < 0 {
			return nil
		}
		if child, ok := value.(map[string]any); ok {
			node = c.conjoin(node, c.expand(child, depth+1), depth+1)
		}
	}
	return node
}

func (c *geminiSchemaConverter) expandChoices(value any, depth int) []*geminiSchemaFragment {
	list, _ := value.([]any)
	var choices []*geminiSchemaFragment
	for _, value := range list {
		if c.remaining < 0 {
			break
		}
		if child, ok := value.(map[string]any); ok && len(child) > 0 {
			if choice := c.expand(child, depth); choice != nil {
				choices = append(choices, choice)
			}
		}
	}
	return choices
}

var geminiPointerEscapes = strings.NewReplacer("~1", "/", "~0", "~")

func (c *geminiSchemaConverter) expandRef(ref string, depth int) *geminiSchemaFragment {
	fragment, local := strings.CutPrefix(ref, "#")
	if !local {
		return nil
	}
	pointer, err := url.PathUnescape(fragment)
	if err != nil || c.active[pointer] {
		return nil
	}
	path, ok := strings.CutPrefix(pointer, "/")
	if !ok {
		return nil
	}
	var value any = c.root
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
	target, ok := value.(map[string]any)
	if !ok {
		return nil
	}
	c.active[pointer] = true
	out := c.expand(target, depth)
	delete(c.active, pointer)
	return out
}

// Conjunction applies structural constraints together while retaining the
// preferred annotations. Required names are checked only after composition.
func (c *geminiSchemaConverter) conjoin(preferred, other *geminiSchemaFragment, depth int) *geminiSchemaFragment {
	if preferred == nil || other == nil {
		return cmp.Or(preferred, other)
	}
	if !c.visit(depth) {
		return nil
	}
	node := *preferred
	node.kinds = intersectGeminiKinds(node.kinds, other.kinds)
	node.nullable = node.nullable || other.nullable
	node.fields = node.fields.conjoin(other.fields)
	node.required = slices.Concat(node.required, other.required)
	node.propertyOrdering = slices.Concat(node.propertyOrdering, other.propertyOrdering)
	node.choices = slices.Concat(node.choices, other.choices)
	node.items = c.conjoin(node.items, other.items, depth+1)
	if len(other.properties) > 0 {
		node.properties = maps.Clone(other.properties)
		for name, property := range preferred.properties {
			if c.remaining < 0 {
				return nil
			}
			node.properties[name] = c.conjoin(property, node.properties[name], depth+1)
		}
	}
	return &node
}

func (m geminiSchemaMetadata) prefer(other geminiSchemaMetadata) geminiSchemaMetadata {
	if len(m.Default) == 0 {
		m.Default = other.Default
	}
	if len(m.Example) == 0 {
		m.Example = other.Example
	}
	m.Title = cmp.Or(m.Title, other.Title)
	m.Description = cmp.Or(m.Description, other.Description)
	return m
}

func (f geminiSchemaFields) conjoin(other geminiSchemaFields) geminiSchemaFields {
	return geminiSchemaFields{
		geminiSchemaMetadata: f.geminiSchemaMetadata.prefer(other.geminiSchemaMetadata),
		Format:               cmp.Or(f.Format, other.Format),
		Pattern:              cmp.Or(f.Pattern, other.Pattern),
		Enum:                 intersectGeminiEnums(f.Enum, other.Enum),
		MinItems:             geminiLowerBound(f.MinItems, other.MinItems),
		MaxItems:             geminiUpperBound(f.MaxItems, other.MaxItems),
		MinProperties:        geminiLowerBound(f.MinProperties, other.MinProperties),
		MaxProperties:        geminiUpperBound(f.MaxProperties, other.MaxProperties),
		MinLength:            geminiLowerBound(f.MinLength, other.MinLength),
		MaxLength:            geminiUpperBound(f.MaxLength, other.MaxLength),
		Minimum:              geminiLowerBound(f.Minimum, other.Minimum),
		Maximum:              geminiUpperBound(f.Maximum, other.Maximum),
	}
}

type geminiAlternatives struct {
	branches []*geminiToolSchema
	nullable bool
}

func (c *geminiSchemaConverter) project(node *geminiSchemaFragment, fallback string) *geminiToolSchema {
	if node == nil {
		return &geminiToolSchema{Type: c.wireType(fallback)}
	}
	common := *node
	common.fields.geminiSchemaMetadata = geminiSchemaMetadata{}
	alternatives := geminiAlternatives{nullable: node.nullable}
	c.projectAlternatives(&common, fallback, &alternatives)
	var out *geminiToolSchema
	switch len(alternatives.branches) {
	case 0:
		out = &geminiToolSchema{Type: c.wireType(fallback)}
	case 1:
		out = alternatives.branches[0]
	default:
		out = &geminiToolSchema{AnyOf: alternatives.branches}
	}
	out.Nullable = alternatives.nullable
	out.geminiSchemaMetadata = node.fields.geminiSchemaMetadata.prefer(out.geminiSchemaMetadata)
	return out
}

func (c *geminiSchemaConverter) projectAlternatives(node *geminiSchemaFragment, fallback string, out *geminiAlternatives) {
	if node == nil || !c.visit(0) {
		return
	}
	if len(node.choices) > 0 {
		common := *node
		common.choices = node.choices[1:]
		for _, branch := range node.choices[0] {
			if c.remaining < 0 {
				return
			}
			combined := c.conjoin(branch, &common, 0)
			c.projectAlternatives(combined, fallback, out)
		}
		return
	}
	kinds := node.kinds
	if kinds == nil {
		switch {
		case len(node.properties) > 0 || len(node.required) > 0:
			kinds = []string{"object"}
		case node.items != nil:
			kinds = []string{"array"}
		default:
			kinds = []string{fallback}
		}
	}
	out.nullable = out.nullable || node.nullable
	for _, kind := range kinds {
		if kind == "null" {
			out.nullable = true
			continue
		}
		if kind == "string" && node.fields.Enum != nil && len(node.fields.Enum) == 0 {
			continue
		}
		out.branches = append(out.branches, c.projectType(node, kind))
	}
}

func (c *geminiSchemaConverter) projectType(node *geminiSchemaFragment, kind string) *geminiToolSchema {
	out := &geminiToolSchema{
		Type: c.wireType(kind),
		geminiSchemaFields: geminiSchemaFields{
			geminiSchemaMetadata: node.fields.geminiSchemaMetadata,
			Format:               node.fields.Format,
		},
	}
	switch kind {
	case "object":
		out.Properties = make(map[string]*geminiToolSchema, len(node.properties))
		for name, child := range node.properties {
			if c.remaining < 0 {
				return out
			}
			out.Properties[name] = c.project(child, "string")
		}
		out.Required = filterGeminiNames(node.required, out.Properties)
		out.PropertyOrdering = filterGeminiNames(node.propertyOrdering, out.Properties)
		out.MinProperties = node.fields.MinProperties
		out.MaxProperties = node.fields.MaxProperties
	case "array":
		out.Items = c.project(node.items, "string")
		out.MinItems = node.fields.MinItems
		out.MaxItems = node.fields.MaxItems
	case "string":
		out.Enum = node.fields.Enum
		out.Pattern = node.fields.Pattern
		out.MinLength = node.fields.MinLength
		out.MaxLength = node.fields.MaxLength
	case "integer", "number":
		out.Minimum = node.fields.Minimum
		out.Maximum = node.fields.Maximum
	}
	return out
}

func (c *geminiSchemaConverter) wireType(kind string) string {
	if c.surface == SurfaceInteractions {
		return kind
	}
	return strings.ToUpper(kind)
}
