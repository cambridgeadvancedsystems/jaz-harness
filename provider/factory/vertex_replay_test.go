package factory_test

import (
	"context"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/cambridgeadvancedsystems/jaz-harness/provider"
	"github.com/cambridgeadvancedsystems/jaz-harness/provider/factory"
	"github.com/cambridgeadvancedsystems/jaz-harness/provider/gemini"
	"github.com/cambridgeadvancedsystems/jaz-harness/schema"
)

func TestDirectVertexNativeReplaySurvivesTokenRefresh(t *testing.T) {
	type wireRequest struct {
		authorization string
		body          string
	}
	requests := make(chan wireRequest, 5)
	var attempts atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, err := io.ReadAll(r.Body)
		if err != nil {
			t.Error(err)
			w.WriteHeader(http.StatusBadRequest)
			return
		}
		requests <- wireRequest{authorization: r.Header.Get("Authorization"), body: string(body)}
		if attempts.Add(1) == 1 {
			w.WriteHeader(http.StatusServiceUnavailable)
			return
		}
		fmt.Fprint(w, "data: {\"responseId\":\"prior\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"answer\",\"thoughtSignature\":\"signed-prior-answer\"}]},\"finishReason\":\"STOP\"}]}\n\n")
	}))
	defer srv.Close()

	credentials := gemini.VertexCredentials{AccessToken: "first-token", Principal: "principal-a"}
	sourceCalls := 0
	p, err := factory.New(factory.ProfileConfig{
		Provider: "vertex", VertexProject: "project", BaseURL: srv.URL, HTTPClient: srv.Client(),
		VertexCredentials: func(context.Context) (gemini.VertexCredentials, error) {
			sourceCalls++
			return credentials, nil
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	firstUser := schema.Message{Role: schema.RoleUser, Blocks: []schema.ContentBlock{{Type: schema.BlockText, Text: "first question"}}}
	req := provider.Request{ThreadID: "thread", Model: gemini.DefaultModel, Messages: []schema.Message{firstUser}}
	first, err := p.Stream(t.Context(), req, nil)
	if err != nil || first.Native == nil {
		t.Fatalf("first request: native=%+v err=%v", first.Native, err)
	}
	initial, retry := <-requests, <-requests
	if sourceCalls != 1 || retry != initial || retry.authorization != "Bearer first-token" {
		t.Fatal("initial request and retry must use the same credential and body")
	}
	req.Messages = append(req.Messages,
		schema.Message{Role: schema.RoleAssistant, Blocks: first.Blocks, Native: first.Native},
		schema.Message{Role: schema.RoleUser, Blocks: []schema.ContentBlock{{Type: schema.BlockText, Text: "next question"}}},
	)
	for _, tt := range []struct {
		name      string
		principal string
		grant     string
		wantRaw   bool
	}{
		{"token refresh", "principal-a", "", true},
		{"account change", "principal-b", "", false},
		{"authorization change", "principal-a", "next-grant", false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			credentials = gemini.VertexCredentials{AccessToken: "next-token", Principal: tt.principal}
			req.AuthorizationScope = tt.grant
			if _, err := p.Stream(t.Context(), req, nil); err != nil {
				t.Fatal(err)
			}
			sent := <-requests
			if sent.authorization != "Bearer next-token" || !strings.Contains(sent.body, `"text":"answer"`) ||
				strings.Contains(sent.body, `"thoughtSignature":"signed-prior-answer"`) != tt.wantRaw {
				t.Fatalf("unexpected Vertex request: %+v", sent)
			}
		})
	}
}
