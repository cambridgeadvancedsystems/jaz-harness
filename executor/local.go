package executor

import (
	"context"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"
)

// LocalExecutor runs commands and rooted file operations on a local directory
// (used for standalone CLI mode, local development, and deterministic tests).
type LocalExecutor struct {
	workspace *WorkspaceFS
}

func NewLocal(workspaceDir string) (*LocalExecutor, error) {
	abs, err := filepath.Abs(workspaceDir)
	if err != nil {
		return nil, err
	}
	if err := os.MkdirAll(abs, 0o755); err != nil {
		return nil, err
	}
	return &LocalExecutor{workspace: NewWorkspaceFS(abs, 0, 0)}, nil
}

func (e *LocalExecutor) WorkspaceDir() string { return e.workspace.dir }
func (e *LocalExecutor) Close() error         { return nil }

func (e *LocalExecutor) relativePath(raw string) (string, error) {
	p := strings.TrimSpace(raw)
	if p == "" || p == "." {
		return ".", nil
	}
	var candidate string
	if filepath.IsAbs(p) {
		candidate = filepath.Clean(p)
	} else {
		candidate = filepath.Clean(filepath.Join(e.workspace.dir, p))
	}
	rel, err := filepath.Rel(e.workspace.dir, candidate)
	if err != nil || rel == ".." || strings.HasPrefix(rel, ".."+string(os.PathSeparator)) {
		return "", fmt.Errorf("path %q escapes workspace root", raw)
	}
	return rel, nil
}

func (e *LocalExecutor) ExecStart(ctx context.Context, req ExecRequest) (ExecResult, error) {
	timeout := 60 * time.Second
	if req.TimeoutMS > 0 {
		timeout = time.Duration(req.TimeoutMS) * time.Millisecond
	}
	runCtx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()

	var cmd *exec.Cmd
	if req.Shell || len(req.Args) == 0 {
		cmd = exec.CommandContext(runCtx, "/bin/sh", "-lc", req.Command)
	} else {
		cmd = exec.CommandContext(runCtx, req.Command, req.Args...)
	}
	cwd := e.workspace.dir
	if strings.TrimSpace(req.Cwd) != "" {
		rel, err := e.relativePath(req.Cwd)
		if err != nil {
			return ExecResult{}, err
		}
		cwd = filepath.Join(cwd, rel)
	}
	cmd.Dir = cwd
	if len(req.Env) > 0 {
		env := os.Environ()
		for k, v := range req.Env {
			env = append(env, k+"="+v)
		}
		cmd.Env = env
	}

	stdout := newCappedBuffer(DefaultMaxExecOutputBytes)
	stderr := newCappedBuffer(DefaultMaxExecOutputBytes)
	cmd.Stdout = stdout
	cmd.Stderr = stderr
	err := cmd.Run()
	exitCode := 0
	if err != nil {
		var exitErr *exec.ExitError
		if errors.As(err, &exitErr) {
			exitCode = exitErr.ExitCode()
		} else {
			return ExecResult{}, err
		}
	}
	return ExecResult{
		Stdout:   stdout.String(),
		Stderr:   stderr.String(),
		ExitCode: exitCode,
	}, nil
}

func (e *LocalExecutor) ExecWriteStdin(_ context.Context, _, _ string) (ExecResult, error) {
	return ExecResult{}, errors.New("local executor does not keep interactive PTY sessions open")
}

func (e *LocalExecutor) ExecTerminate(_ context.Context, _ string) error {
	return nil
}

func (e *LocalExecutor) openTarget(path string) (*os.Root, string, error) {
	rel, err := e.relativePath(path)
	if err != nil {
		return nil, "", err
	}
	root, err := os.OpenRoot(e.WorkspaceDir())
	return root, rel, err
}

func (e *LocalExecutor) ReadFile(_ context.Context, path string) ([]byte, error) {
	root, rel, err := e.openTarget(path)
	if err != nil {
		return nil, err
	}
	defer root.Close()
	return root.ReadFile(rel)
}

func (e *LocalExecutor) WriteFile(ctx context.Context, path string, data []byte) error {
	release, err := e.workspace.LockMutation(ctx)
	if err != nil {
		return err
	}
	defer release()
	root, rel, err := e.openTarget(path)
	if err != nil {
		return err
	}
	defer root.Close()
	if err := root.MkdirAll(filepath.Dir(rel), 0o755); err != nil {
		return err
	}
	return root.WriteFile(rel, data, 0o644)
}

func (e *LocalExecutor) ListDir(_ context.Context, path string) ([]FileEntry, error) {
	root, rel, err := e.openTarget(path)
	if err != nil {
		return nil, err
	}
	defer root.Close()
	entries, err := fs.ReadDir(root.FS(), filepath.ToSlash(rel))
	if err != nil {
		return nil, err
	}
	out := make([]FileEntry, 0, len(entries))
	for _, entry := range entries {
		info, _ := entry.Info()
		var size int64
		if info != nil {
			size = info.Size()
		}
		out = append(out, FileEntry{
			Name:  entry.Name(),
			Path:  filepath.ToSlash(filepath.Join(rel, entry.Name())),
			IsDir: entry.IsDir(),
			Size:  size,
		})
	}
	return out, nil
}
