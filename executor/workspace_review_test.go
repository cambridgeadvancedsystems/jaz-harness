package executor

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestRelativeWorkspacePathForWindowsExecutor(t *testing.T) {
	const root = `C:\work\project`
	got, err := RelativeWorkspacePath(root, `C:\work\project\src\main.go`)
	if err != nil || got != "src/main.go" {
		t.Fatalf("workspace-relative path = %q, %v", got, err)
	}
	if got, err := RelativeWorkspacePath(root, `C:\work\project-other\main.go`); err == nil {
		t.Fatalf("accepted a sibling workspace path: %q", got)
	}
}

func TestQueuedWorkspaceMutationHonorsCancellation(t *testing.T) {
	dir := t.TempDir()
	file := filepath.Join(dir, "source.txt")
	if err := os.WriteFile(file, []byte("before"), 0o600); err != nil {
		t.Fatal(err)
	}
	workspace := NewWorkspaceFS(dir, 0, 0)
	release, err := workspace.LockMutation(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	defer release()

	ctx, cancel := context.WithTimeout(t.Context(), 30*time.Millisecond)
	defer cancel()
	done := make(chan error, 1)
	go func() {
		replacement := "after"
		_, err := workspace.RunWorkspace(ctx, WorkspaceRequest{
			Operation: WorkspaceEdit,
			Path:      "source.txt",
			OldText:   "before",
			NewText:   &replacement,
		})
		done <- err
	}()
	select {
	case err := <-done:
		if !errors.Is(err, context.DeadlineExceeded) {
			t.Fatalf("queued edit returned %v", err)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("cancelled edit waited for the workspace mutation lock")
	}
	raw, err := os.ReadFile(file)
	if err != nil || string(raw) != "before" {
		t.Fatalf("file after cancellation = %q, %v", raw, err)
	}
}

func TestGuardedWorkspaceMutationUsesAuthorizedName(t *testing.T) {
	root, err := os.OpenRoot(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	defer root.Close()
	for _, name := range []string{"request.txt", "approved.txt"} {
		if err := root.WriteFile(name, []byte("before"), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	workspace := NewRootedWorkspaceFS(&WorkspaceAccess{
		Root: root,
		Resolve: func(string, FileAccess) (string, error) {
			return "approved.txt", nil
		},
	}, 0, 0)
	replacement := "after"
	request := WorkspaceRequest{Operation: WorkspaceEdit, Path: "request.txt", OldText: "before", NewText: &replacement}
	if _, err := workspace.RunWorkspace(t.Context(), request); !errors.Is(err, os.ErrPermission) {
		t.Fatalf("edit with a different authorized path = %v", err)
	}
	request.Path = "approved.txt"
	if _, err := workspace.RunWorkspace(t.Context(), request); err != nil {
		t.Fatal(err)
	}
	for name, want := range map[string]string{"request.txt": "before", "approved.txt": "after"} {
		data, err := root.ReadFile(name)
		if err != nil || string(data) != want {
			t.Fatalf("%s = %q, %v", name, data, err)
		}
	}
}
