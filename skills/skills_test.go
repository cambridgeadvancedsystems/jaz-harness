package skills

import (
	"slices"
	"strings"
	"testing"
)

func TestSkillIndexTotalOrderAndLookupPrecedence(t *testing.T) {
	fixture := []Skill{
		{Name: "deploy", URI: "skill://z/deploy", MainResource: "skill://z/deploy/main", PromptVisible: true,
			Resources: map[string]string{"skill://z/deploy/main": "z"}},
		{Name: "deploy", URI: "skill://a/deploy/", MainResource: "skill://a/deploy/main", PromptVisible: true,
			Resources: map[string]string{"skill://a/deploy/main": "a", "skill://a/deploy/sub/reference": "outer"}},
		{Name: "child", URI: "skill://a/deploy/sub", MainResource: "skill://a/deploy/sub/main", PromptVisible: true,
			Resources: map[string]string{"skill://a/deploy/sub/main": "child", "skill://a/deploy/sub/reference": "inner"}},
		{Name: "alias", URI: "skill://a/alias", MainResource: "skill://a/deploy/sub", PromptVisible: true,
			Resources: map[string]string{"skill://a/deploy/sub": "alias"}},
		{Name: "reference", URI: "skill://e/ref", MainResource: "skill://a/deploy/sub/reference", PromptVisible: true,
			Resources: map[string]string{"skill://a/deploy/sub/reference": "exact-resource"}},
		{Name: "reference", URI: "skill://f/ref", MainResource: "skill://a/deploy/sub/reference", PromptVisible: true,
			Resources: map[string]string{"skill://a/deploy/sub/reference": "other-exact"}},
	}
	var first string
	for i := range 2 {
		ordered := slices.Clone(fixture)
		if i == 1 {
			slices.Reverse(ordered)
		}
		c := NewCatalog()
		for j := range ordered {
			c.Register(&ordered[j])
		}
		index := c.RenderPromptIndex()
		if i == 0 {
			first = index
		}
		if index != first || strings.Index(index, "skill://a/deploy/main") > strings.Index(index, "skill://z/deploy/main") {
			t.Fatalf("unstable ordering: %s", index)
		}
		for query, want := range map[string]string{
			"deploy":                         "a",
			"skill://z/deploy":               "z",
			"skill://a/deploy/sub":           "child",
			"skill://a/deploy/sub/reference": "exact-resource",
		} {
			got, err := c.Read(t.Context(), query)
			if err != nil || got != want {
				t.Fatalf("read %q = %q / %v, want %q", query, got, err, want)
			}
		}
		c = NewCatalog()
		c.Register(&fixture[1])
		c.Register(&fixture[2])
		if got, err := c.Read(t.Context(), "skill://a/deploy/sub/reference"); err != nil || got != "inner" {
			t.Fatalf("longest URI prefix = %q / %v", got, err)
		}
	}
}
