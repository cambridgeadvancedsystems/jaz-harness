package executor

import (
	"context"
	"io"
)

type ExecRequest struct {
	Command   string
	Args      []string
	Shell     bool
	Cwd       string
	Env       map[string]string
	TimeoutMS int64
	PipeStdin bool
}

type ExecResult struct {
	ProcessID string
	Stdout    string
	Stderr    string
	ExitCode  int
	Running   bool
}

// ExecOutputChunk is one retained output chunk returned by process/read.
type ExecOutputChunk struct {
	Seq    uint64 `json:"seq"`
	Stream string `json:"stream"`
	Data   []byte `json:"data"`
}

// ExecReadResult holds retained output and the current process state.
type ExecReadResult struct {
	Chunks        []ExecOutputChunk
	NextSeq       uint64
	Exited        bool
	ExitCode      *int
	Closed        bool
	Failure       string
	SandboxDenied bool
}

type FileEntry struct {
	Name  string `json:"name"`
	Path  string `json:"path"`
	IsDir bool   `json:"is_dir"`
	Size  int64  `json:"size"`
}

// FileMetadata describes the result of fs/stat.
type FileMetadata struct {
	IsDirectory  bool   `json:"isDirectory"`
	IsFile       bool   `json:"isFile"`
	IsSymlink    bool   `json:"isSymlink"`
	Size         uint64 `json:"size"`
	CreatedAtMS  int64  `json:"createdAtMs"`
	ModifiedAtMS int64  `json:"modifiedAtMs"`
}

// Executor provides process and file operations for local workspaces,
// remote sandboxes, and paired devices.
type Executor interface {
	WorkspaceDir() string
	ExecStart(ctx context.Context, req ExecRequest) (ExecResult, error)
	ExecWriteStdin(ctx context.Context, processID, data string) (ExecResult, error)
	ExecTerminate(ctx context.Context, processID string) error
	ReadFile(ctx context.Context, path string) ([]byte, error)
	WriteFile(ctx context.Context, path string, data []byte) error
	ListDir(ctx context.Context, path string) ([]FileEntry, error)
	io.Closer
}
