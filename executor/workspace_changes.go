package executor

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path"
	"path/filepath"
	"strings"
	"unicode/utf8"

	"github.com/google/uuid"
)

type fileChange struct {
	name        string
	before      []byte // nil means absent; a present empty file has a non-nil slice.
	after       []byte
	mode        fs.FileMode
	backup      string
	replacement string
	dir         *os.Root
	base        string
}

func (w *WorkspaceFS) changeFiles(ctx context.Context, root *os.Root, p WorkspaceRequest) (WorkspaceResult, error) {
	var changes []fileChange
	var diffs []FileDiff
	seen := make(map[string]bool)
	totalBytes := 0
	addChange := func(c fileChange) error {
		if seen[c.name] {
			return fmt.Errorf("duplicate patch path %q", c.name)
		}
		seen[c.name] = true
		totalBytes += len(c.before) + len(c.after)
		if totalBytes > 32<<20 {
			return fmt.Errorf("patch exceeds the 32 MiB transaction budget")
		}
		if c.after != nil && len(c.after) > fileBudget(w.maxWriteBytes) {
			return fmt.Errorf("%q exceeds the %d-byte write limit", c.name, fileBudget(w.maxWriteBytes))
		}
		changes = append(changes, c)
		return nil
	}

	if p.Operation == WorkspaceEdit {
		name, err := mutationPath(p.Path)
		if err != nil {
			return WorkspaceResult{}, err
		}
		before, mode, err := w.readChange(root, name)
		if err != nil {
			return WorkspaceResult{}, err
		}
		after, err := exactEdit(name, string(before), p, fileBudget(w.maxWriteBytes))
		if err != nil {
			return WorkspaceResult{}, err
		}
		changes = append(changes, fileChange{name: name, before: before, after: []byte(after), mode: mode})
		diffs = append(diffs, FileDiff{Path: name, Action: "update", OldText: p.OldText, NewText: *p.NewText})
	} else {
		files, err := parsePatch(p.Patch)
		if err != nil {
			return WorkspaceResult{}, err
		}
		for _, f := range files {
			cs, diff, err := w.prepareFilePatch(root, f)
			if err != nil {
				return WorkspaceResult{}, err
			}
			for _, c := range cs {
				if err := addChange(c); err != nil {
					return WorkspaceResult{}, err
				}
			}
			diffs = append(diffs, diff)
		}
	}
	if w.access != nil {
		for _, c := range changes {
			mode := FileWrite
			if c.after == nil {
				mode = FileDelete
			}
			name := filepath.FromSlash(path.Join(p.Scope, c.name))
			allowed, err := w.access.Resolve(name, mode)
			if err != nil {
				return WorkspaceResult{}, err
			}
			if allowed != name {
				return WorkspaceResult{}, fmt.Errorf("%w: workspace path %q did not resolve to itself", fs.ErrPermission, name)
			}
		}
	}
	if err := commitWorkspaceChanges(ctx, root, changes); err != nil {
		return WorkspaceResult{}, err
	}

	var out strings.Builder
	for i := range diffs {
		d := &diffs[i]
		if p.Scope != "" {
			d.Path = path.Join(p.Scope, d.Path)
			if d.OldPath != "" {
				d.OldPath = path.Join(p.Scope, d.OldPath)
			}
		}
		if d.OldPath != "" {
			fmt.Fprintf(&out, "move %s -> %s\n", d.OldPath, d.Path)
		} else {
			action := d.Action
			if p.Operation == WorkspaceEdit {
				action = "edited"
			}
			fmt.Fprintf(&out, "%s %s\n", action, d.Path)
		}
		d.OldText = previewDiff(d.OldText)
		d.NewText = previewDiff(d.NewText)
	}
	return WorkspaceResult{Text: out.String(), Diffs: diffs}, nil
}

func previewDiff(text string) string {
	const maxPreview = 480
	if len(text) <= maxPreview {
		return text
	}
	end := maxPreview
	for !utf8.RuneStart(text[end]) {
		end--
	}
	return text[:end] + "\n… [diff preview clipped]"
}

func exactEdit(name, before string, p WorkspaceRequest, maxBytes int) (string, error) {
	if p.OldText == "" || p.NewText == nil {
		return "", errors.New("edit_file requires nonempty old_text and an explicit new_text")
	}
	if !utf8.ValidString(*p.NewText) || strings.ContainsRune(*p.NewText, 0) {
		return "", errors.New("new_text must contain UTF-8 text without NUL bytes")
	}
	if p.OldText == *p.NewText {
		return "", errors.New("old_text and new_text are identical")
	}
	match := strings.Index(before, p.OldText)
	if match < 0 {
		return "", fmt.Errorf("%s: exact old_text %q not found", name, shortLine(p.OldText))
	}
	if next := strings.Index(before[match+1:], p.OldText); !p.ReplaceAll && next >= 0 {
		line := strings.Count(before[:match], "\n") + 1
		second := strings.Count(before[:match+1+next], "\n") + 1
		return "", fmt.Errorf("%s: old_text is ambiguous (lines %d and %d); include more context or set replace_all", name, line, second)
	}
	count := 1
	if p.ReplaceAll {
		count = strings.Count(before, p.OldText)
	}
	size := int64(len(before)) + int64(count)*(int64(len(*p.NewText))-int64(len(p.OldText)))
	if size > int64(maxBytes) {
		return "", fmt.Errorf("%q exceeds the %d-byte write limit", name, maxBytes)
	}
	return strings.Replace(before, p.OldText, *p.NewText, count), nil
}

func mutationPath(raw string) (string, error) {
	name, err := WorkspacePath(raw)
	if err != nil {
		return "", err
	}
	if name == "." {
		return "", fmt.Errorf("a file path is required")
	}
	return name, nil
}

func (w *WorkspaceFS) readChange(root *os.Root, name string) ([]byte, fs.FileMode, error) {
	if err := checkPath(root, name, false); err != nil {
		return nil, 0, err
	}
	data, mode, err := readWorkspaceText(root, name, fileBudget(w.maxReadBytes))
	if err == nil && (!utf8.Valid(data) || bytes.IndexByte(data, 0) >= 0) {
		return nil, 0, fmt.Errorf("%q is not a UTF-8 text file", name)
	}
	return data, mode, err
}

func (w *WorkspaceFS) prepareFilePatch(root *os.Root, f patchFile) ([]fileChange, FileDiff, error) {
	name, err := mutationPath(f.name)
	if err != nil {
		return nil, FileDiff{}, err
	}
	diff := FileDiff{Path: name, Action: f.action}
	c := fileChange{name: name, mode: 0o644}
	if f.action == "add" {
		c.after = []byte(strings.Join(f.add, "\n"))
		if len(f.add) > 0 {
			c.after = append(c.after, '\n')
		}
		diff.NewText = string(c.after)
		return []fileChange{c}, diff, expectFile(root, name, nil, 0)
	}
	c.before, c.mode, err = w.readChange(root, name)
	if err != nil {
		return nil, diff, err
	}
	if f.action == "delete" {
		diff.OldText = string(c.before)
		return []fileChange{c}, diff, nil
	}
	after, err := applyHunks(name, string(c.before), f.hunks)
	if err != nil {
		return nil, diff, err
	}
	var oldPreview, newPreview strings.Builder
	for _, h := range f.hunks {
		fmt.Fprintln(&oldPreview, strings.Join(h.before, "\n"))
		fmt.Fprintln(&newPreview, strings.Join(h.after, "\n"))
	}
	diff.OldText = strings.TrimSuffix(oldPreview.String(), "\n")
	diff.NewText = strings.TrimSuffix(newPreview.String(), "\n")
	if f.move == "" {
		c.after = []byte(after)
		return []fileChange{c}, diff, nil
	}
	dest, err := mutationPath(f.move)
	if err != nil {
		return nil, diff, err
	}
	diff.Path, diff.OldPath, diff.Action = dest, name, "move"
	return []fileChange{{name: dest, after: []byte(after), mode: c.mode}, c}, diff, expectFile(root, dest, nil, 0)
}

func expectFile(root *os.Root, name string, before []byte, mode fs.FileMode) error {
	if err := checkPath(root, name, before == nil); err != nil {
		return err
	}
	if before == nil {
		_, err := root.Lstat(filepath.FromSlash(name))
		if errors.Is(err, fs.ErrNotExist) {
			return nil
		}
		if err != nil {
			return err
		}
		return fmt.Errorf("%q already exists", name)
	}
	actual, actualMode, err := readWorkspaceText(root, name, len(before))
	if err != nil {
		return fmt.Errorf("%q changed during edit: %w", name, err)
	}
	if actualMode != mode || !bytes.Equal(actual, before) {
		return fmt.Errorf("%q changed during edit; reread it before retrying", name)
	}
	return nil
}

func commitWorkspaceChanges(ctx context.Context, root *os.Root, changes []fileChange) (err error) {
	var created []string
	defer func() {
		for _, c := range changes {
			if c.dir == nil {
				continue
			}
			for _, temp := range []string{c.backup, c.replacement} {
				if temp != "" {
					_ = c.dir.Remove(temp)
				}
			}
			_ = c.dir.Close()
		}
		if err != nil {
			for i := len(created) - 1; i >= 0; i-- {
				name := created[i]
				dir, openErr := OpenMutationDir(root, filepath.Dir(name), false, 0)
				if openErr == nil {
					_ = dir.Remove(filepath.Base(name))
					_ = dir.Close()
				}
			}
		}
	}()
	for i := range changes {
		if err := ctx.Err(); err != nil {
			return err
		}
		c := &changes[i]
		name := filepath.FromSlash(c.name)
		c.base = filepath.Base(name)
		c.dir, err = openMutationDir(root, filepath.Dir(name), true, 0o755, &created)
		if err != nil {
			return err
		}
		if c.before != nil {
			c.backup, err = stageFile(c.dir, c.base, c.before, c.mode)
			if err != nil {
				return err
			}
		}
		if c.after != nil {
			c.replacement, err = stageFile(c.dir, c.base, c.after, c.mode)
			if err != nil {
				return err
			}
		}
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	// Once writes begin, finish or roll back even if the caller disconnects.
	for i, c := range changes {
		err := expectFile(c.dir, c.base, c.before, c.mode)
		if err == nil {
			err = c.commit()
		}
		if err != nil {
			failure := fmt.Errorf("apply change to %q: %w", c.name, err)
			for j := i - 1; j >= 0; j-- {
				prior := changes[j]
				if err := prior.restore(); err != nil {
					// Keep recoverable original data if restoring its path failed.
					changes[j].backup = ""
					failure = errors.Join(failure, fmt.Errorf("restore %q (backup %q): %w", prior.name, path.Join(path.Dir(prior.name), prior.backup), err))
				}
			}
			return failure
		}
	}
	return nil
}

func WriteWorkspaceFile(root *os.Root, name string, data []byte, mode fs.FileMode) error {
	temp, err := stageFile(root, name, data, mode)
	if err != nil {
		return err
	}
	defer root.Remove(temp)
	return root.Rename(temp, name)
}

func stageFile(root *os.Root, name string, data []byte, mode fs.FileMode) (string, error) {
	temp := filepath.FromSlash(path.Join(path.Dir(name), ".jaz-edit-"+uuid.NewString()))
	file, err := root.OpenFile(temp, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0o600)
	if err != nil {
		return "", err
	}
	_, writeErr := file.Write(data)
	err = errors.Join(writeErr, file.Chmod(mode), file.Close())
	if err != nil {
		_ = root.Remove(temp)
		return "", err
	}
	return temp, nil
}

func (c fileChange) commit() error {
	switch {
	case c.after == nil:
		return c.dir.Remove(c.base)
	case c.before == nil:
		return c.dir.Link(c.replacement, c.base)
	default:
		return c.dir.Rename(c.replacement, c.base)
	}
}

func (c fileChange) restore() error {
	if c.before == nil {
		return c.dir.Remove(c.base)
	}
	return c.dir.Rename(c.backup, c.base)
}
