package gemini

import (
	"bytes"
	"encoding/json"
	"reflect"
	"strconv"
	"testing"
)

func TestCleanGeminiSchema(t *testing.T) {
	tests := []struct {
		name  string
		input string
		want  string
	}{
		{
			name:  "nullable array and inferred item type",
			input: `{"type":["null","array"],"items":{"const":"value"},"minItems":1,"maxItems":12}`,
			want:  `{"type":"ARRAY","nullable":true,"items":{"type":"STRING","enum":["value"]},"minItems":1,"maxItems":12}`,
		},
		{
			name: "type union projects constraints onto their respective branches",
			input: `{
				"type":["object","null","array","string","array",true],
				"description":"choice","required":["present","missing"],
				"properties":{"present":{"type":"BOOLEAN"}},
				"items":{"type":"integer"},"maxItems":4,"minLength":1,"maxProperties":8
			}`,
			want: `{"description":"choice","nullable":true,"anyOf":[
				{"type":"OBJECT","properties":{"present":{"type":"BOOLEAN"}},"required":["present"],"maxProperties":8},
				{"type":"ARRAY","items":{"type":"INTEGER"},"maxItems":4},
				{"type":"STRING","minLength":1}
			]}`,
		},
		{
			name: "pointer escaping, reference siblings and reusable definitions",
			input: `{
				"$ref":"#/definitions/Wrapper","properties":{"tag":{"const":"x"}},"required":["tag"],
				"definitions":{"Wrapper":{"type":"object","properties":{
					"one":{"$ref":"#/%24defs/a~1b~0c/properties/city","description":"overridden"},
					"two":{"$ref":"#/$defs/a~1b~0c/properties/city"},
					"three":{"$ref":"#/$defs/Alternatives/anyOf/0"}
				}}},"$defs":{
					"a/b~c":{"type":"object","properties":{"city":{"type":"string","description":"original"}}},
					"Alternatives":{"anyOf":[{"type":"integer"},{"type":"boolean"}]}
				}
			}`,
			want: `{"type":"OBJECT","required":["tag"],"properties":{
				"tag":{"type":"STRING","enum":["x"]},
				"one":{"type":"STRING","description":"overridden"},
				"two":{"type":"STRING","description":"original"},
				"three":{"type":"INTEGER"}
			}}`,
		},
		{
			name: "reference cycles, missing and external references",
			input: `{
				"$ref":"#/$defs/A",
				"$defs":{
					"A":{"type":"object","properties":{"next":{"$ref":"#/$defs/B"},"self":{"$ref":"#/%24defs/A","description":"recursive"}}},
					"B":{"type":"object","properties":{"next":{"$ref":"#/$defs/A"},"missing":{"$ref":"#/$defs/Missing","type":"boolean"},"external":{"$ref":"https://example.com/schema","type":"integer"}}}
				}
			}`,
			want: `{"type":"OBJECT","properties":{
				"self":{"type":"STRING","description":"recursive"},
				"next":{"type":"OBJECT","properties":{
					"next":{"type":"STRING"},"missing":{"type":"BOOLEAN"},"external":{"type":"INTEGER"}
				}}
			}}`,
		},
		{
			name:  "root reference cycle preserves nonrecursive properties",
			input: `{"properties":{"recurse":{"$ref":"#"},"label":{"type":"string"}}}`,
			want:  `{"type":"OBJECT","properties":{"recurse":{"type":"STRING"},"label":{"type":"STRING"}}}`,
		},
		{
			name: "allOf merges properties and required before pruning",
			input: `{
				"type":"object","properties":{"a":{"type":"integer"},"discard":false},"required":["b","a","b",true],
				"propertyOrdering":["b","discard","a","a"],
				"allOf":[
					{"$ref":"#/$defs/Fragment"},
					{"required":["c","discard","absent"]},
					{"properties":{"c":{"type":"object","properties":{},"required":["gone"]}}}
				],
				"$defs":{"Fragment":{"type":"object","properties":{"b":{"type":"string"}},"required":["a"]}}
			}`,
			want: `{"type":"OBJECT","required":["b","a","c"],"propertyOrdering":["b","a"],"properties":{
				"a":{"type":"INTEGER"},"b":{"type":"STRING"},"c":{"type":"OBJECT"}
			}}`,
		},
		{
			name: "intersections combine unions and overlapping property constraints",
			input: `{"type":"object","properties":{
				"choice":{"allOf":[
					{"anyOf":[{"type":"boolean"},{"type":"string","minLength":2,"enum":["cat","dog"]},{"type":"number","minimum":10}]},
					{"oneOf":[{"type":"object"},{"type":"string","minLength":3,"enum":["cat","rat"]},{"type":"integer","maximum":50}]}
				]},
				"range":{"type":"object","allOf":[
					{"properties":{"size":{"type":"integer","minimum":1,"maximum":4}}},
					{"properties":{"size":{"type":"integer","minimum":2,"maximum":5}},"required":["size"]}
				]}
			}}`,
			want: `{"type":"OBJECT","properties":{
				"choice":{"anyOf":[{"type":"STRING","minLength":3,"enum":["cat"]},{"type":"INTEGER","minimum":10,"maximum":50}]},
				"range":{"type":"OBJECT","properties":{"size":{"type":"INTEGER","minimum":2,"maximum":4}},"required":["size"]}
			}}`,
		},
		{
			name: "nested unions flatten and null references become nullable",
			input: `{"properties":{
				"single":{"oneOf":[{"$ref":"#/$defs/Null"},{"type":"array"}]},
				"multiple":{"anyOf":[{"oneOf":[{"type":"string","const":"ok"},{"type":"boolean"}]},{"enum":[null]},{"type":"number"}]}
			},"$defs":{"Null":{"type":["null"]}}}`,
			want: `{"type":"OBJECT","properties":{
				"single":{"type":"ARRAY","items":{"type":"STRING"},"nullable":true},
				"multiple":{"nullable":true,"anyOf":[{"type":"STRING","enum":["ok"]},{"type":"BOOLEAN"},{"type":"NUMBER"}]}
			}}`,
		},
		{
			name: "intersection removes incompatible null alternatives and narrows string constants",
			input: `{"properties":{
				"nonNull":{"allOf":[{"type":"string"},{"anyOf":[{"const":null},{"type":"string","minLength":1}]}]},
				"fixed":{"type":["string","number","null"],"const":"yes"}
			}}`,
			want: `{"type":"OBJECT","properties":{
				"nonNull":{"type":"STRING","minLength":1},
				"fixed":{"type":"STRING","enum":["yes"]}
			}}`,
		},
		{
			name: "string enums, literal inference and tuple items",
			input: `{"properties":{
				"a":{"enum":["","dog","dog",null]},
				"b":{"type":"string","enum":["dog",42]},
				"c":{"type":"integer","enum":["1","2"]},
				"d":{"const":true},
				"e":{"const":3.2},
				"f":{"const":null},
				"g":{"type":"array","items":[{"type":"integer"},{"type":"string"}]},
				"h":{"type":"array","prefixItems":[{"type":"number"}],"items":false}
			}}`,
			want: `{"type":"OBJECT","properties":{
				"a":{"type":"STRING","enum":["","dog"],"nullable":true},
				"b":{"type":"STRING"},"c":{"type":"INTEGER"},"d":{"type":"BOOLEAN"},"e":{"type":"NUMBER"},
				"f":{"type":"STRING","nullable":true},
				"g":{"type":"ARRAY","items":{"anyOf":[{"type":"INTEGER"},{"type":"STRING"}]}},
				"h":{"type":"ARRAY","items":{"type":"NUMBER"}}
			}}`,
		},
		{
			name: "proto field kinds, bounds and opaque example data",
			input: `{
				"type":"object","title":"Example","description":false,"nullable":"true","minProperties":-1,"maxProperties":9223372036854775808,
				"$schema":"ignored","additionalProperties":false,"unknown":true,
				"example":{"$schema":"data","type":["data"],"properties":{}},
				"default":{"overflow":1e9999},
				"properties":{
					"array":{"type":"array","items":null,"minItems":0e1,"maxItems":"10"},
					"count":{"type":"number","format":"double","minimum":0.5,"maximum":1e9999},
					"word":{"type":"string","pattern":"^[a-z]+$","minLength":1.5,"maxLength":9223372036854775807.0,"default":null},
					"invalid":{"type":true,"anyOf":["bad",false],"properties":[]}
				}
			}`,
			want: `{"type":"OBJECT","title":"Example","example":{"$schema":"data","type":["data"],"properties":{}},"properties":{
				"array":{"type":"ARRAY","items":{"type":"STRING"},"minItems":0,"maxItems":10},
				"count":{"type":"NUMBER","format":"double","minimum":0.5},
				"word":{"type":"STRING","pattern":"^[a-z]+$","maxLength":9223372036854775807,"default":null},
				"invalid":{"type":"STRING"}
			}}`,
		},
		{
			name:  "empty object properties and dangling required are omitted",
			input: `{"type":"object","properties":{"a":null,"b":17},"required":["a","b"],"propertyOrdering":["a"]}`,
			want:  `{"type":"OBJECT"}`,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			raw := json.RawMessage(tt.input)
			got, err := json.Marshal(cleanGeminiSchema(raw, SurfaceGenerateContent))
			if err != nil {
				t.Fatal(err)
			}
			assertGeminiSchemaJSON(t, got, tt.want)
			again, err := json.Marshal(cleanGeminiSchema(got, SurfaceGenerateContent))
			if err != nil {
				t.Fatal(err)
			}
			assertGeminiSchemaJSON(t, again, tt.want)
		})
	}
}

func TestCleanGeminiSchemaInvalidInput(t *testing.T) {
	for _, input := range []string{"", "null", "true", "[]", "{", "{}{}"} {
		if got := cleanGeminiSchema(json.RawMessage(input), SurfaceGenerateContent); got != nil {
			t.Errorf("invalid input %q yielded parameters %v", input, got)
		}
	}
}

func TestCleanGeminiSchemaBoundsReferenceExpansion(t *testing.T) {
	definitions := make(map[string]any)
	for i := range 20 {
		next := map[string]string{"$ref": "#/$defs/node" + strconv.Itoa(i+1)}
		definitions["node"+strconv.Itoa(i)] = map[string]any{"properties": map[string]any{"left": next, "right": next}}
	}
	raw, err := json.Marshal(map[string]any{"$ref": "#/$defs/node0", "$defs": definitions})
	if err != nil {
		t.Fatal(err)
	}
	got, err := json.Marshal(cleanGeminiSchema(raw, SurfaceGenerateContent))
	if err != nil {
		t.Fatal(err)
	}
	assertGeminiSchemaJSON(t, got, `{"type":"OBJECT"}`)
}

func TestCleanGeminiSchemaBoundsAlternativeExpansion(t *testing.T) {
	groups := make([]json.RawMessage, 20)
	for i := range groups {
		groups[i] = json.RawMessage(`{"anyOf":[{"type":"string"},{"type":"string","minLength":1}]}`)
	}
	raw, err := json.Marshal(map[string]any{"allOf": groups})
	if err != nil {
		t.Fatal(err)
	}
	got, err := json.Marshal(cleanGeminiSchema(raw, SurfaceGenerateContent))
	if err != nil {
		t.Fatal(err)
	}
	assertGeminiSchemaJSON(t, got, `{"type":"OBJECT"}`)
}

// Compare the complete JSON tree, including exact scalar types and integers.
func assertGeminiSchemaJSON(t *testing.T, got []byte, want string) {
	t.Helper()
	decode := func(raw []byte) any {
		t.Helper()
		dec := json.NewDecoder(bytes.NewReader(raw))
		dec.UseNumber()
		var value any
		if err := dec.Decode(&value); err != nil {
			t.Fatalf("invalid schema JSON %s: %v", raw, err)
		}
		return value
	}
	if !reflect.DeepEqual(decode(got), decode([]byte(want))) {
		t.Fatalf("schema mismatch\ngot  %s\nwant %s", got, want)
	}
}
