//go:build !unix

package executor

import "os"

func OpenWorkspaceFile(root *os.Root, name string) (*os.File, error) {
	return root.Open(name)
}
