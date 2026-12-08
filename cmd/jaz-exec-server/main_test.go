package main

import (
	"errors"
	"flag"
	"os"
	"strings"
	"testing"
)

func TestTokenFlagConsumesEnvironmentAndKeepsItOutOfHelp(t *testing.T) {
	const envKey = "JAZ_EXEC_TOKEN"
	const envValue = "synthetic-environment-token"

	for _, tt := range []struct {
		name string
		args []string
		want string
	}{
		{name: "environment fallback", want: envValue},
		{name: "explicit override", args: []string{"--token", "flag-value"}, want: "flag-value"},
		{name: "explicit empty", args: []string{"--token="}, want: ""},
	} {
		t.Run(tt.name, func(t *testing.T) {
			t.Setenv(envKey, envValue)
			flags := flag.NewFlagSet("jaz-exec-server", flag.ContinueOnError)
			var output strings.Builder
			flags.SetOutput(&output)

			token := tokenFlag(flags, "token", envKey, "Bearer capability token")
			if _, exists := os.LookupEnv(envKey); exists {
				t.Fatal("token environment variable survived flag setup")
			}
			if err := flags.Parse([]string{"--help"}); !errors.Is(err, flag.ErrHelp) {
				t.Fatalf("parse help: %v", err)
			}
			if strings.Contains(output.String(), envValue) || !strings.Contains(output.String(), "Bearer capability token") {
				t.Fatal("help must describe the token flag without exposing the environment value")
			}
			if err := flags.Parse(tt.args); err != nil {
				t.Fatalf("parse token flags: %v", err)
			}
			if *token != tt.want {
				t.Fatal("token value did not follow flag precedence")
			}
		})
	}
}
