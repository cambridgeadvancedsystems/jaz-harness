package executor

import (
	"context"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path"
	"path/filepath"
	"strings"
)

type WorkspaceOperation string

const (
	WorkspacePatch WorkspaceOperation = "apply_patch"
	WorkspaceEdit  WorkspaceOperation = "edit_file"
	WorkspaceGrep  WorkspaceOperation = "grep"
	WorkspaceGlob  WorkspaceOperation = "glob"
	WorkspaceRead  WorkspaceOperation = "read_file"
	WorkspaceList  WorkspaceOperation = "list_dir"
)

// WorkspaceRequest describes operations that must run at the filesystem boundary.
type WorkspaceRequest struct {
	Operation  WorkspaceOperation `json:"operation"`
	Scope      string             `json:"scope,omitempty"`
	Path       string             `json:"path,omitempty"`
	Patch      string             `json:"patch,omitempty"`
	OldText    string             `json:"old_text,omitempty"`
	NewText    *string            `json:"new_text,omitempty"`
	ReplaceAll bool               `json:"replace_all,omitempty"`
	Pattern    string             `json:"pattern,omitempty"`
	Glob       string             `json:"glob,omitempty"`
	Literal    bool               `json:"literal,omitempty"`
	IgnoreCase bool               `json:"ignore_case,omitempty"`
	Limit      int                `json:"limit,omitempty"`
}

type FileDiff struct {
	Path    string `json:"path"`
	OldPath string `json:"old_path,omitempty"`
	Action  string `json:"action"`
	OldText string `json:"old_text"`
	NewText string `json:"new_text"`
}

type WorkspaceResult struct {
	Text  string     `json:"text"`
	Diffs []FileDiff `json:"diffs,omitempty"`
}

type WorkspaceExecutor interface {
	RunWorkspace(context.Context, WorkspaceRequest) (WorkspaceResult, error)
}

// AttachedExecutor supports wrappers with dynamic executor selection.
type AttachedExecutor interface {
	EnsureAttached(context.Context) (Executor, error)
}

// WorkspaceFS keeps surgical writes serialized across requests to the same
// executor. The OS root enforces containment even during concurrent renames.
type WorkspaceFS struct {
	dir           string
	maxReadBytes  int
	maxWriteBytes int
	access        *WorkspaceAccess
	mutations     chan struct{}
}

func NewWorkspaceFS(dir string, maxReadBytes, maxWriteBytes int) *WorkspaceFS {
	return &WorkspaceFS{dir: dir, maxReadBytes: maxReadBytes, maxWriteBytes: maxWriteBytes, mutations: make(chan struct{}, 1)}
}

func NewRootedWorkspaceFS(access *WorkspaceAccess, maxReadBytes, maxWriteBytes int) *WorkspaceFS {
	w := NewWorkspaceFS(access.Root.Name(), maxReadBytes, maxWriteBytes)
	w.access = access
	return w
}

// LockMutation serializes file changes against edits on the same executor.
func (w *WorkspaceFS) LockMutation(ctx context.Context) (func(), error) {
	select {
	case w.mutations <- struct{}{}:
		if err := ctx.Err(); err != nil {
			<-w.mutations
			return nil, err
		}
		return func() { <-w.mutations }, nil
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}

// WorkspacePath normalizes portable workspace-relative paths. The filesystem
// implementation separately checks symlinks and enforces the opened root.
func WorkspacePath(raw string) (string, error) {
	if raw == "" {
		return ".", nil
	}
	if len(raw) > 4096 {
		return "", errors.New("workspace path exceeds 4096 bytes")
	}
	if strings.ContainsAny(raw, "\\:\x00\r\n") || strings.HasPrefix(raw, "/") {
		return "", fmt.Errorf("expected a workspace-relative path, got %q", raw)
	}
	for _, component := range strings.Split(raw, "/") {
		if component == ".." {
			return "", fmt.Errorf("path %q escapes workspace scope", raw)
		}
	}
	return path.Clean(raw), nil
}

// RelativeWorkspacePath accepts an absolute path only inside the given workspace.
// Both names are in the executor's platform syntax, which may differ from the host.
func RelativeWorkspacePath(root, name string) (string, error) {
	if isWindowsDrivePath(root) {
		root = strings.ReplaceAll(root, `\`, "/")
		name = strings.ReplaceAll(name, `\`, "/")
	}
	if strings.HasPrefix(name, "/") || isWindowsDrivePath(name) {
		base := strings.TrimRight(root, "/")
		if name == base {
			return ".", nil
		}
		if strings.HasPrefix(name, base+"/") {
			return WorkspacePath(strings.TrimPrefix(name, base+"/"))
		}
		return "", fmt.Errorf("path %q escapes workspace root", name)
	}
	return WorkspacePath(name)
}

func isWindowsDrivePath(s string) bool {
	if len(s) < 2 || s[1] != ':' {
		return false
	}
	drive := s[0]
	isLetter := (drive >= 'a' && drive <= 'z') || (drive >= 'A' && drive <= 'Z')
	return isLetter && (len(s) == 2 || s[2] == '/' || s[2] == '\\')
}

func (w *WorkspaceFS) RunWorkspace(ctx context.Context, p WorkspaceRequest) (WorkspaceResult, error) {
	if err := ctx.Err(); err != nil {
		return WorkspaceResult{}, err
	}
	scope, err := WorkspacePath(p.Scope)
	if err != nil {
		return WorkspaceResult{}, err
	}
	var root *os.Root
	if w.access == nil {
		root, err = os.OpenRoot(w.dir)
	} else {
		root, err = w.access.Root.OpenRoot(".")
	}
	if err != nil {
		return WorkspaceResult{}, err
	}
	defer root.Close()
	if scope != "." {
		root, err = openWorkspaceScope(root, scope)
		if err != nil {
			return WorkspaceResult{}, err
		}
		defer root.Close()
	}
	switch p.Operation {
	case WorkspaceEdit, WorkspacePatch:
		release, err := w.LockMutation(ctx)
		if err != nil {
			return WorkspaceResult{}, err
		}
		defer release()
		return w.changeFiles(ctx, root, p)
	case WorkspaceGrep, WorkspaceGlob:
		return w.search(ctx, root, p)
	case WorkspaceRead, WorkspaceList:
		return w.inspect(root, p)
	default:
		return WorkspaceResult{}, fmt.Errorf("unknown workspace operation %q", p.Operation)
	}
}

// Opening one segment at a time prevents a symlink swap from redirecting
// delegated access to another directory in the enclosing workspace.
func openWorkspaceScope(workspace *os.Root, scope string) (*os.Root, error) {
	current := workspace
	for component := range strings.SplitSeq(scope, "/") {
		next, err := openSubdir(current, component)
		if current != workspace {
			_ = current.Close()
		}
		if err != nil {
			return nil, fmt.Errorf("open workspace scope %q: %w", scope, err)
		}
		current = next
	}
	return current, nil
}

func openSubdir(root *os.Root, name string) (*os.Root, error) {
	expected, err := root.Lstat(name)
	if err != nil {
		return nil, err
	}
	if !expected.IsDir() {
		return nil, fmt.Errorf("%q must be a directory without symlinks", name)
	}
	next, err := root.OpenRoot(name)
	if err != nil {
		return nil, err
	}
	actual, err := next.Stat(".")
	if err != nil {
		_ = next.Close()
		return nil, err
	}
	if !os.SameFile(expected, actual) {
		_ = next.Close()
		return nil, fmt.Errorf("%q changed while opening", name)
	}
	return next, nil
}

// checkPath also rejects in-scope symlinks so an edit names one unambiguous file.
func checkPath(root *os.Root, name string, allowMissing bool) error {
	for cur := name; cur != "."; cur = path.Dir(cur) {
		info, err := root.Lstat(filepath.FromSlash(cur))
		if allowMissing && errors.Is(err, fs.ErrNotExist) {
			continue
		}
		if err != nil {
			return err
		}
		if info.Mode()&fs.ModeSymlink != 0 {
			return fmt.Errorf("path %q uses symlink %q", name, cur)
		}
	}
	return nil
}

const defaultWorkspaceFileBytes = 8 << 20

func fileBudget(limit int) int {
	if limit <= 0 || limit > defaultWorkspaceFileBytes {
		return defaultWorkspaceFileBytes
	}
	return limit
}

func readWorkspaceText(root *os.Root, name string, limit int) ([]byte, fs.FileMode, error) {
	info, err := root.Lstat(filepath.FromSlash(name))
	if err != nil {
		return nil, 0, err
	}
	if !info.Mode().IsRegular() || info.Size() > int64(limit) {
		return nil, 0, fmt.Errorf("%q must be a regular file of at most %d bytes", name, limit)
	}
	file, err := OpenWorkspaceFile(root, filepath.FromSlash(name))
	if err != nil {
		return nil, 0, err
	}
	defer file.Close()
	opened, err := file.Stat()
	if err != nil {
		return nil, 0, err
	}
	if !opened.Mode().IsRegular() || !os.SameFile(info, opened) {
		return nil, 0, fmt.Errorf("%q changed while opening", name)
	}
	data, err := io.ReadAll(io.LimitReader(file, int64(limit)+1))
	if len(data) > limit {
		return nil, 0, fmt.Errorf("%q exceeds the %d-byte read limit", name, limit)
	}
	return data, info.Mode().Perm(), err
}

func (e *LocalExecutor) RunWorkspace(ctx context.Context, p WorkspaceRequest) (WorkspaceResult, error) {
	return e.workspace.RunWorkspace(ctx, p)
}
