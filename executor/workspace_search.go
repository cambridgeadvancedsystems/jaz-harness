package executor

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"time"
	"unicode/utf8"
)

const (
	maxSearchFiles     = 20000
	maxSearchBytes     = 64 << 20
	maxSearchFileBytes = 2 << 20
	maxSearchOutput    = 96 << 10
)

var errSearchLimit = errors.New("search limit reached")

// fs.WalkDir uses ReadDirFS for directory listings. Charge entries before
// allocating a list so a wide directory cannot bypass the search limit.
type boundedWalkFS struct {
	fs.FS
	root      *os.Root
	remaining int
}

func (w *boundedWalkFS) ReadDir(name string) ([]fs.DirEntry, error) {
	entries, err := readBoundedDir(w.root, name, w.remaining)
	w.remaining -= len(entries)
	return entries, err
}

func readBoundedDir(root *os.Root, name string, limit int) ([]fs.DirEntry, error) {
	dir, err := OpenWorkspaceFile(root, filepath.FromSlash(name))
	if err != nil {
		return nil, err
	}
	defer dir.Close()
	entries, err := dir.ReadDir(limit + 1)
	if err != nil && !errors.Is(err, io.EOF) {
		return nil, err
	}
	if len(entries) > limit {
		return nil, errSearchLimit
	}
	sort.Slice(entries, func(i, j int) bool {
		return entries[i].Name() < entries[j].Name()
	})
	return entries, nil
}

func (w *WorkspaceFS) inspect(root *os.Root, p WorkspaceRequest) (WorkspaceResult, error) {
	name, err := WorkspacePath(p.Path)
	if err != nil {
		return WorkspaceResult{}, err
	}
	if err := checkPath(root, name, false); err != nil {
		return WorkspaceResult{}, err
	}
	if p.Operation == WorkspaceRead {
		data, _, err := readWorkspaceText(root, name, min(fileBudget(w.maxReadBytes), maxSearchOutput))
		return WorkspaceResult{Text: string(data)}, err
	}
	entries, err := readBoundedDir(root, name, 1000)
	if errors.Is(err, errSearchLimit) {
		return WorkspaceResult{}, fmt.Errorf("directory contains more than 1000 entries; use glob to narrow results")
	}
	if err != nil {
		return WorkspaceResult{}, err
	}
	out := make([]FileEntry, 0, len(entries))
	for _, entry := range entries {
		out = append(out, FileEntry{Name: entry.Name(), Path: path.Join(name, entry.Name()), IsDir: entry.IsDir()})
	}
	raw, err := json.Marshal(out)
	return WorkspaceResult{Text: string(raw)}, err
}

func (w *WorkspaceFS) search(ctx context.Context, root *os.Root, p WorkspaceRequest) (WorkspaceResult, error) {
	ctx, cancel := context.WithTimeout(ctx, 15*time.Second)
	defer cancel()
	name, err := WorkspacePath(p.Path)
	if err != nil {
		return WorkspaceResult{}, err
	}
	if err := checkPath(root, name, false); err != nil {
		return WorkspaceResult{}, err
	}
	var pattern *regexp.Regexp
	filter := p.Glob
	if p.Operation == WorkspaceGlob {
		filter = p.Pattern
		if filter == "" {
			return WorkspaceResult{}, errors.New("glob pattern is required")
		}
	} else {
		pattern, err = grepPattern(p)
		if err != nil {
			return WorkspaceResult{}, err
		}
	}
	if err := validateGlob(filter); err != nil {
		return WorkspaceResult{}, err
	}

	var out strings.Builder
	limit := p.Limit
	if limit <= 0 {
		limit = 100
	}
	limit = min(limit, 1000)
	count, readBytes, skipped := 0, 0, 0
	addLine := func(line string) error {
		if count >= limit || out.Len()+len(line)+1 > maxSearchOutput {
			return errSearchLimit
		}
		fmt.Fprintln(&out, line)
		count++
		return nil
	}
	walk := &boundedWalkFS{FS: root.FS(), root: root, remaining: maxSearchFiles}
	err = fs.WalkDir(walk, name, func(filePath string, entry fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if err := ctx.Err(); err != nil {
			return err
		}
		if filePath != name && strings.HasPrefix(entry.Name(), ".") {
			if entry.IsDir() {
				return fs.SkipDir
			}
			return nil
		}
		if !entry.Type().IsRegular() || !matchGlob(filter, searchRelative(name, filePath)) {
			return nil
		}
		if pattern == nil {
			return addLine(filePath)
		}
		maxFile := min(maxSearchFileBytes, fileBudget(w.maxReadBytes))
		info, err := entry.Info()
		if err != nil {
			return err
		}
		if info.Size() > int64(maxFile) {
			skipped++
			return nil
		}
		if int64(readBytes)+info.Size() > maxSearchBytes {
			return errSearchLimit
		}
		data, _, err := readWorkspaceText(root, filePath, maxFile)
		if err != nil {
			return err
		}
		readBytes += len(data)
		if bytes.IndexByte(data, 0) >= 0 || !utf8.Valid(data) {
			return nil
		}
		if len(data) == 0 {
			return nil
		}
		number := 0
		for line := range bytes.SplitSeq(bytes.TrimSuffix(data, []byte{'\n'}), []byte{'\n'}) {
			number++
			line = bytes.TrimSuffix(line, []byte{'\r'})
			if pattern.Match(line) {
				if err := addLine(fmt.Sprintf("%s:%d:%s", filePath, number, previewDiff(string(line)))); err != nil {
					return err
				}
			}
		}
		return nil
	})
	switch {
	case errors.Is(err, errSearchLimit):
		out.WriteString("… [search limit reached; narrow the path or pattern]\n")
	case err != nil:
		return WorkspaceResult{}, err
	case count == 0:
		out.WriteString("No matches.\n")
	}
	if skipped > 0 {
		fmt.Fprintf(&out, "[skipped %d oversized files]\n", skipped)
	}
	return WorkspaceResult{Text: out.String()}, nil
}

func grepPattern(p WorkspaceRequest) (*regexp.Regexp, error) {
	if p.Pattern == "" || len(p.Pattern) > 4096 {
		return nil, errors.New("grep requires a pattern of 1–4096 bytes")
	}
	pattern := p.Pattern
	if p.Literal {
		pattern = regexp.QuoteMeta(pattern)
	}
	if p.IgnoreCase {
		pattern = "(?i)" + pattern
	}
	return regexp.Compile(pattern)
}

func searchRelative(start, name string) string {
	rel, err := filepath.Rel(filepath.FromSlash(start), filepath.FromSlash(name))
	if err != nil || rel == "." {
		return path.Base(name)
	}
	return filepath.ToSlash(rel)
}

func validateGlob(pattern string) error {
	if len(pattern) > 1024 || strings.Count(pattern, "/") > 32 {
		return errors.New("glob pattern is too long")
	}
	if _, err := WorkspacePath(pattern); err != nil {
		return err
	}
	for _, part := range strings.Split(pattern, "/") {
		if _, err := path.Match(part, ""); err != nil {
			return err
		}
	}
	return nil
}

func matchGlob(pattern, name string) bool {
	if pattern == "" {
		return true
	}
	if !strings.Contains(pattern, "/") {
		match, _ := path.Match(pattern, path.Base(name))
		return match
	}
	return matchGlobParts(strings.Split(strings.TrimPrefix(pattern, "./"), "/"), strings.Split(name, "/"))
}

func matchGlobParts(pattern, name []string) bool {
	// Each row records which prefixes match, including zero directories for **.
	matches := make([]bool, len(name)+1)
	matches[0] = true
	for _, part := range pattern {
		if part == "**" {
			for i := 1; i <= len(name); i++ {
				matches[i] = matches[i] || matches[i-1]
			}
			continue
		}
		for i := len(name); i > 0; i-- {
			match, _ := path.Match(part, name[i-1])
			matches[i] = matches[i-1] && match
		}
		matches[0] = false
	}
	return matches[len(name)]
}
