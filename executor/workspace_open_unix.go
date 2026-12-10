//go:build unix

package executor

import (
	"os"
	"syscall"
)

func OpenWorkspaceFile(root *os.Root, name string) (*os.File, error) {
	return root.OpenFile(name, os.O_RDONLY|syscall.O_NONBLOCK, 0)
}
