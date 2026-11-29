package executor

import (
	"fmt"
	"slices"
	"strings"
	"unicode/utf8"
)

const (
	patchBegin    = "*** Begin Patch"
	patchEnd      = "*** End Patch"
	patchEOF      = "*** End of File"
	maxPatchBytes = 1 << 20
	maxPatchFiles = 64
)

type patchFile struct {
	action string
	name   string
	move   string
	add    []string
	hunks  []patchHunk
}

type patchHunk struct {
	anchor string
	before []string
	after  []string
	eof    bool
}

func parsePatch(text string) ([]patchFile, error) {
	if !utf8.ValidString(text) || strings.ContainsRune(text, 0) {
		return nil, fmt.Errorf("patch must contain UTF-8 text without NUL bytes")
	}
	if len(text) > maxPatchBytes {
		return nil, fmt.Errorf("patch exceeds %d bytes", maxPatchBytes)
	}
	lines := strings.Split(strings.TrimSuffix(strings.ReplaceAll(text, "\r\n", "\n"), "\n"), "\n")
	if len(lines) < 3 || lines[0] != patchBegin || lines[len(lines)-1] != patchEnd {
		return nil, fmt.Errorf("patch must start with %q and end with %q", patchBegin, patchEnd)
	}
	lines = lines[1 : len(lines)-1]
	var files []patchFile
	for len(lines) > 0 {
		if lines[0] == "" {
			lines = lines[1:]
			continue
		}
		kind, name, ok := strings.Cut(lines[0], " File: ")
		f := patchFile{name: name}
		if !ok || name == "" {
			return nil, fmt.Errorf("expected a file header, got %q", shortLine(lines[0]))
		}
		lines = lines[1:]
		switch kind {
		case "*** Add":
			f.action = "add"
			for len(lines) > 0 && strings.HasPrefix(lines[0], "+") {
				f.add = append(f.add, lines[0][1:])
				lines = lines[1:]
			}
		case "*** Delete":
			f.action = "delete"
		case "*** Update":
			f.action = "update"
			if len(lines) > 0 && strings.HasPrefix(lines[0], "*** Move to: ") {
				f.move = strings.TrimPrefix(lines[0], "*** Move to: ")
				if f.move == "" {
					return nil, fmt.Errorf("%s: move destination is required", name)
				}
				lines = lines[1:]
			}
			for len(lines) > 0 {
				header := lines[0] == "@@" || strings.HasPrefix(lines[0], "@@ ")
				if !header && (len(f.hunks) != 0 || !isPatchLine(lines[0])) {
					break
				}
				if len(f.hunks) > 0 && f.hunks[len(f.hunks)-1].eof {
					return nil, fmt.Errorf("%s: a hunk cannot follow %q", name, patchEOF)
				}
				hunk, rest, err := parseHunk(lines, header)
				if err != nil {
					return nil, fmt.Errorf("%s hunk %d: %w", name, len(f.hunks)+1, err)
				}
				f.hunks = append(f.hunks, hunk)
				lines = rest
			}
			if len(f.hunks) == 0 && f.move == "" {
				return nil, fmt.Errorf("%s: update requires a hunk or move destination", name)
			}
		default:
			return nil, fmt.Errorf("unknown patch operation %q", shortLine(kind))
		}
		files = append(files, f)
		if len(files) > maxPatchFiles {
			return nil, fmt.Errorf("patch exceeds %d file operations", maxPatchFiles)
		}
	}
	if len(files) == 0 {
		return nil, fmt.Errorf("patch has no file operations")
	}
	return files, nil
}

func isPatchLine(line string) bool {
	return line != "" && strings.ContainsRune(" +-", rune(line[0]))
}

func parseHunk(lines []string, header bool) (patchHunk, []string, error) {
	var h patchHunk
	if header {
		h.anchor = strings.TrimPrefix(strings.TrimPrefix(lines[0], "@@"), " ")
		lines = lines[1:]
	}
	dirty := false
	for len(lines) > 0 {
		line := lines[0]
		if line == patchEOF {
			h.eof = true
			lines = lines[1:]
			break
		}
		if !isPatchLine(line) {
			break
		}
		if line[0] != '+' {
			h.before = append(h.before, line[1:])
		}
		if line[0] != '-' {
			h.after = append(h.after, line[1:])
		}
		dirty = dirty || line[0] != ' '
		lines = lines[1:]
	}
	if !dirty {
		return h, nil, fmt.Errorf("hunk contains no additions or deletions")
	}
	return h, lines, nil
}

func applyHunks(name, content string, hunks []patchHunk) (string, error) {
	if len(hunks) == 0 {
		return content, nil
	}
	// Preserve the file's line endings and final newline for ordinary updates.
	lineEnd := "\n"
	if strings.Contains(content, "\r\n") && !strings.Contains(strings.ReplaceAll(content, "\r\n", ""), "\n") {
		lineEnd = "\r\n"
	}
	finalNewline := strings.HasSuffix(content, lineEnd)
	var source []string
	if content != "" {
		source = strings.Split(strings.TrimSuffix(content, lineEnd), lineEnd)
	}

	var result []string
	cursor := 0
	for i, h := range hunks {
		at, err := h.locate(source, cursor)
		if err != nil {
			return "", fmt.Errorf("%s hunk %d: %w", name, i+1, err)
		}
		result = append(result, source[cursor:at]...)
		result = append(result, h.after...)
		cursor = at + len(h.before)
	}
	result = append(result, source[cursor:]...)
	out := strings.Join(result, lineEnd)
	if len(result) > 0 && (finalNewline || content == "") {
		out += lineEnd
	}
	return out, nil
}

func (h patchHunk) locate(lines []string, cursor int) (int, error) {
	start := cursor
	if h.anchor != "" {
		offset := slices.Index(lines[cursor:], h.anchor)
		if offset == -1 {
			return 0, fmt.Errorf("exact anchor %q not found after line %d", shortLine(h.anchor), cursor)
		}
		if slices.Contains(lines[cursor+offset+1:], h.anchor) {
			return 0, fmt.Errorf("anchor %q is ambiguous after line %d", shortLine(h.anchor), cursor)
		}
		start = cursor + offset + 1
	}
	end := len(lines) - len(h.before)
	if h.eof {
		if end >= start {
			start = end
		}
	} else if len(h.before) == 0 {
		if h.anchor == "" && len(lines) != 0 {
			return 0, fmt.Errorf("insertion needs exact context, an anchor, or %q", patchEOF)
		}
		end = start
	}

	match := -1
	for at := start; at <= end; at++ {
		if !slices.Equal(lines[at:at+len(h.before)], h.before) {
			continue
		}
		if match >= 0 {
			return 0, fmt.Errorf("exact context matches both lines %d and %d; include more context", match+1, at+1)
		}
		match = at
	}
	if match < 0 {
		return 0, fmt.Errorf("exact context %q not found after line %d", shortLine(strings.Join(h.before, "\n")), start)
	}
	return match, nil
}

func shortLine(s string) string {
	runes := []rune(s)
	if len(runes) > 160 {
		return string(runes[:160]) + "…"
	}
	return s
}
