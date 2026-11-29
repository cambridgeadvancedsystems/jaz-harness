package executor

import (
	"bytes"
	"context"
	"encoding/base64"
	"errors"
	"fmt"
	"net/url"
	"path"
	"strings"
	"unicode/utf8"
)

// RunWorkspace preserves exact edit_file support on the legacy Codex transport.
// Advanced operations require the rooted workspace RPC, which Codex does not
// implement. Legacy writes use Codex's filesystem permissions and metadata.
func (c *CodexExecClient) RunWorkspace(ctx context.Context, p WorkspaceRequest) (WorkspaceResult, error) {
	if p.Operation != WorkspaceEdit || p.Scope != "" {
		return WorkspaceResult{}, errors.New("this operation requires a rooted workspace executor")
	}
	name, err := mutationPath(p.Path)
	if err != nil {
		return WorkspaceResult{}, err
	}
	if strings.TrimSpace(name) != name {
		return WorkspaceResult{}, errors.New("the legacy executor cannot address paths with leading or trailing whitespace")
	}
	c.editMu.Lock()
	defer c.editMu.Unlock()

	var canonical struct {
		Path string `json:"path"`
	}
	if err := c.call(ctx, "fs/canonicalize", fsPathParams{Path: c.fileURI(".")}, &canonical); err != nil {
		return WorkspaceResult{}, err
	}
	rootURI, err := url.Parse(canonical.Path)
	if err != nil || rootURI.Scheme != "file" || rootURI.Path == "" {
		return WorkspaceResult{}, errors.New("legacy executor returned an invalid canonical workspace path")
	}
	rootURI.Path = path.Join(rootURI.Path, name)
	rootURI.RawPath = ""
	target := rootURI.String()
	noFollow := false
	read := func() ([]byte, error) {
		for part := name; part != "."; part = path.Dir(part) {
			meta, err := c.Stat(ctx, part)
			if err != nil {
				return nil, err
			}
			if meta.IsSymlink || (part == name && !meta.IsFile) || (part != name && !meta.IsDirectory) {
				return nil, fmt.Errorf("%q must be a regular workspace path without symlinks", part)
			}
			if part == name && meta.Size > defaultWorkspaceFileBytes {
				return nil, fmt.Errorf("%q exceeds the edit size limit", name)
			}
		}
		var res struct {
			DataBase64 string `json:"dataBase64"`
		}
		err := c.call(ctx, "fs/readFile", struct {
			Path           string `json:"path"`
			FollowSymlinks bool   `json:"followSymlinks"`
		}{target, noFollow}, &res)
		if err != nil {
			return nil, err
		}
		return base64.StdEncoding.DecodeString(res.DataBase64)
	}
	before, err := read()
	if err != nil {
		return WorkspaceResult{}, err
	}
	if len(before) > defaultWorkspaceFileBytes || !utf8.Valid(before) || bytes.IndexByte(before, 0) >= 0 {
		return WorkspaceResult{}, fmt.Errorf("%q must be a bounded UTF-8 text file", name)
	}
	after, err := exactEdit(name, string(before), p, defaultWorkspaceFileBytes)
	if err != nil {
		return WorkspaceResult{}, err
	}
	current, err := read()
	if err != nil {
		return WorkspaceResult{}, err
	}
	if !bytes.Equal(before, current) {
		return WorkspaceResult{}, fmt.Errorf("%q changed during edit; reread it before retrying", name)
	}
	if err := c.call(ctx, "fs/writeFile", struct {
		Path           string `json:"path"`
		DataBase64     string `json:"dataBase64"`
		FollowSymlinks bool   `json:"followSymlinks"`
	}{target, base64.StdEncoding.EncodeToString([]byte(after)), noFollow}, nil); err != nil {
		return WorkspaceResult{}, err
	}
	return WorkspaceResult{
		Text:  "edited " + name,
		Diffs: []FileDiff{{Path: name, Action: "update", OldText: previewDiff(p.OldText), NewText: previewDiff(*p.NewText)}},
	}, nil
}
