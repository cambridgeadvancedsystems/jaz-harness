package execserver

import (
	"math"
	"strings"
	"testing"
	"time"
)

func TestBuildCommandScrubsServerEnvironment(t *testing.T) {
	internalKeys := []string{
		"JAZ_EXEC_TOKEN",
		"JAZ_EXEC_TOKEN_FILE",
		"JAZ_EXEC_TOKEN_SHA256",
		"JAZ_EXEC_LISTEN",
		"JAZ_STAGE_AUTH_TOKEN",
		"JAZ_STAGE_AUTH_TOKEN_FILE",
		"JAZ_STAGE_EXTRA",
		"JAZ_HARNESS_TOKEN",
		"JAZ_GIT_RUNTIME_DIR",
		"JAZ_MAX_FILE_SIZE_BYTES",
		"JAZ_SANDBOX_PROXY_PORT",
	}
	for _, key := range internalKeys {
		t.Setenv(key, "server-only")
	}
	t.Setenv("JAZ_TEST_VAR", "inherited")
	t.Setenv("JAZ_GIT_TOKEN_FILE", "credential-helper-input")
	srv, err := New(Config{WorkspaceDir: t.TempDir(), AllowUnauthenticated: true})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = srv.Close() })

	for _, tt := range []struct {
		name      string
		overrides map[string]string
		want      string
	}{
		{name: "omitted", want: "inherited"},
		{name: "empty", overrides: map[string]string{}, want: "inherited"},
		{
			name: "merged",
			overrides: map[string]string{
				"JAZ_TEST_VAR":      "overridden",
				"JAZ_EXEC_TOKEN":    "caller-value",
				"JAZ_STAGE_EXTRA":   "caller-value",
				"JAZ_HARNESS_TOKEN": "caller-value",
			},
			want: "overridden",
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			cmd, rpcErr := srv.procs.buildCommand("unused", nil, true, "", tt.overrides)
			if rpcErr != nil {
				t.Fatalf("buildCommand: %v", rpcErr)
			}
			env := make(map[string]string)
			for _, entry := range cmd.Environ() {
				key, value, _ := strings.Cut(entry, "=")
				env[key] = value
			}
			for _, key := range internalKeys {
				if _, exists := env[key]; exists {
					t.Errorf("child environment contains %s", key)
				}
			}
			if got := env["JAZ_TEST_VAR"]; got != tt.want {
				t.Errorf("JAZ_TEST_VAR = %q, want %q", got, tt.want)
			}
			if got := env["JAZ_GIT_TOKEN_FILE"]; got != "credential-helper-input" {
				t.Errorf("JAZ_GIT_TOKEN_FILE = %q, want credential helper input", got)
			}
		})
	}
}

func TestExecTimeoutBounds(t *testing.T) {
	dir := t.TempDir()
	for _, tt := range []struct {
		name      string
		limit     time.Duration
		requestMS int64
		want      time.Duration
	}{
		{name: "omitted", want: 60 * time.Second},
		{name: "negative request", requestMS: -1, want: 60 * time.Second},
		{name: "under limit", requestMS: 250, want: 250 * time.Millisecond},
		{name: "at limit", requestMS: 1_800_000, want: 30 * time.Minute},
		{name: "over default limit", requestMS: 1_800_001, want: 30 * time.Minute},
		{name: "overflow", requestMS: math.MaxInt64, want: 30 * time.Minute},
		{name: "nonpositive limit", limit: -time.Second, requestMS: math.MaxInt64, want: 30 * time.Minute},
		{name: "custom limit", limit: 100 * time.Millisecond, requestMS: 101, want: 100 * time.Millisecond},
		{name: "custom limit with omitted request", limit: 100 * time.Millisecond, want: 100 * time.Millisecond},
	} {
		t.Run(tt.name, func(t *testing.T) {
			srv, err := New(Config{
				WorkspaceDir:         dir,
				AllowUnauthenticated: true,
				MaxExecTimeout:       tt.limit,
			})
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { _ = srv.Close() })
			if got := srv.procs.execTimeout(tt.requestMS); got != tt.want {
				t.Errorf("exec timeout = %s, want %s", got, tt.want)
			}
		})
	}
}
