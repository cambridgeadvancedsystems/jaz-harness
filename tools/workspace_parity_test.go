package tools_test

import (
	"context"
	"encoding/json"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/cambridgeadvancedsystems/jaz-harness/executor"
	"github.com/cambridgeadvancedsystems/jaz-harness/executor/execserver"
	"github.com/cambridgeadvancedsystems/jaz-harness/tools"
)

type wrappedWorkspaceExecutor struct {
	executor.Executor
}

func (w wrappedWorkspaceExecutor) EnsureAttached(context.Context) (executor.Executor, error) {
	return w.Executor, nil
}

func TestStructuredWorkspaceTools(t *testing.T) {
	for _, impl := range []string{"local", "remote"} {
		t.Run(impl, func(t *testing.T) {
			ctx := context.Background()
			root := t.TempDir()
			outside := filepath.Join(t.TempDir(), "outside.txt")
			write := func(name, value string) {
				t.Helper()
				if err := os.WriteFile(name, []byte(value), 0o640); err != nil {
					t.Fatal(err)
				}
			}
			write(outside, "outside")
			write(filepath.Join(root, "source.txt"), "start\nold\nother\nold\nlast\n")
			write(filepath.Join(root, "delete.txt"), "delete")
			write(filepath.Join(root, "move.txt"), "before\r\n")
			if err := os.Symlink(filepath.Dir(outside), filepath.Join(root, "link")); err != nil {
				t.Fatal(err)
			}
			var ex executor.Executor
			switch impl {
			case "local":
				local, err := executor.NewLocal(root)
				if err != nil {
					t.Fatal(err)
				}
				ex = local
			case "remote":
				srv, err := execserver.New(execserver.Config{
					WorkspaceDir:         root,
					AllowUnauthenticated: true,
				})
				if err != nil {
					t.Fatal(err)
				}
				defer srv.Close()
				http := httptest.NewServer(srv.Handler())
				defer http.Close()
				conn, err := execserver.Dial(ctx, "ws"+strings.TrimPrefix(http.URL, "http"), "", root)
				if err != nil {
					t.Fatal(err)
				}
				ex = wrappedWorkspaceExecutor{conn}
			}
			reg := tools.NewRegistry(nil, nil)
			ws := tools.NewWorkspaceToolset(func(context.Context) (executor.Executor, error) {
				return ex, nil
			})
			defer ws.Close()
			ws.RegisterInto(reg)
			call := func(name string, args any) (tools.Result, error) {
				t.Helper()
				raw, err := json.Marshal(args)
				if err != nil {
					t.Fatal(err)
				}
				return reg.ExecuteResult(ctx, name, raw)
			}
			assertFile := func(name, want string) {
				t.Helper()
				content, err := os.ReadFile(filepath.Join(root, name))
				if err != nil || string(content) != want {
					t.Fatalf("%s = %q, %v; want %q", name, content, err, want)
				}
			}
			patch := func(p string) (tools.Result, error) {
				return call("apply_patch", map[string]string{"patch": p})
			}

			_, err := call("edit_file", map[string]any{"path": "source.txt", "old_text": "old", "new_text": "new"})
			if err == nil || !strings.Contains(err.Error(), "ambiguous") {
				t.Fatalf("ambiguous edit = %v", err)
			}
			_, err = patch("*** Begin Patch\n*** Add File: unused.txt\n+abc\n*** Update File: source.txt\n@@\n-OLD\n+new\n*** End Patch")
			if err == nil || !strings.Contains(err.Error(), "source.txt hunk 1") {
				t.Fatalf("invalid hunk = %v", err)
			}
			if _, err := os.Stat(filepath.Join(root, "unused.txt")); !os.IsNotExist(err) {
				t.Fatalf("failed patch wrote an earlier file: %v", err)
			}
			_, err = patch("*** Begin Patch\n*** Update File: link/outside.txt\n@@\n-outside\n+changed\n*** End Patch")
			if err == nil {
				t.Fatal("patch accepted symlink traversal")
			}
			_, err = call("edit_file", map[string]string{"path": outside, "old_text": "outside", "new_text": "bad"})
			if err == nil {
				t.Fatal("edit accepted a path outside workspace")
			}

			res, err := patch("*** Begin Patch\n*** Update File: source.txt\n@@ start\n-old\n+first\n other\n@@\n-old\n+second\n last\n*** End of File\n*** Add File: pkg/new.txt\n+needle thing\n*** Delete File: delete.txt\n*** Update File: move.txt\n*** Move to: pkg/moved.txt\n@@\n-before\n+after\n*** End Patch")
			if err != nil || len(res.Diffs) != 4 || res.Diffs[3].OldPath != "move.txt" || res.Kind != "edit" {
				t.Fatalf("patch = %+v, %v", res, err)
			}
			assertFile("source.txt", "start\nfirst\nother\nsecond\nlast\n")
			assertFile("pkg/moved.txt", "after\r\n")
			assertFile("pkg/new.txt", "needle thing\n")
			for _, name := range []string{"move.txt", "delete.txt"} {
				if _, err := os.Stat(filepath.Join(root, name)); !os.IsNotExist(err) {
					t.Fatalf("%s still present: %v", name, err)
				}
			}
			if info, err := os.Stat(filepath.Join(root, "pkg/moved.txt")); err != nil || info.Mode().Perm() != 0o640 {
				t.Fatalf("patch move did not preserve mode: %v, %v", info, err)
			}
			res, err = call("grep", map[string]any{"pattern": "NEEDLE", "ignore_case": true, "glob": "**/*.txt"})
			if err != nil || res.Text != "pkg/new.txt:1:needle thing\n" {
				t.Fatalf("grep = %q, %v", res.Text, err)
			}
			res, err = call("glob", map[string]any{"pattern": "**/*.txt", "limit": 1})
			if err != nil || !strings.Contains(res.Text, "limit reached") {
				t.Fatalf("glob = %q, %v", res.Text, err)
			}
			data, err := os.ReadFile(outside)
			if err != nil || string(data) != "outside" {
				t.Fatalf("outside changed: %q, %v", data, err)
			}
		})
	}
}
