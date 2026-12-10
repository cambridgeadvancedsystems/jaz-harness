package executor

import (
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
)

type FileAccess uint8

const (
	FileRead FileAccess = iota
	FileWrite
	FileDelete
)

// WorkspaceAccess supplies an already opened root and authorizes paths relative
// to it. The caller owns the root and keeps it open until the server closes.
type WorkspaceAccess struct {
	Root    *os.Root
	Resolve func(name string, access FileAccess) (string, error)
	Rename  func(oldDir *os.Root, oldName string, newDir *os.Root, newName string) error
}

// OpenMutationDir opens each parent without following symlinks. Operations on
// the returned handle remain anchored if a parent is renamed concurrently.
func OpenMutationDir(root *os.Root, dir string, create bool, perm fs.FileMode) (*os.Root, error) {
	return openMutationDir(root, dir, create, perm, nil)
}

func openMutationDir(root *os.Root, dir string, create bool, perm fs.FileMode, created *[]string) (*os.Root, error) {
	if dir == "." {
		return root.OpenRoot(".")
	}
	current := root
	prefix := "."
	for part := range strings.SplitSeq(filepath.ToSlash(dir), "/") {
		prefix = filepath.Join(prefix, part)
		next, err := openSubdir(current, part)
		if create && errors.Is(err, fs.ErrNotExist) {
			err = current.Mkdir(part, perm)
			if err == nil && created != nil {
				*created = append(*created, prefix)
			}
			if err == nil || errors.Is(err, fs.ErrExist) {
				next, err = openSubdir(current, part)
			}
		}
		if current != root {
			_ = current.Close()
		}
		if err != nil {
			return nil, err
		}
		current = next
	}
	return current, nil
}
