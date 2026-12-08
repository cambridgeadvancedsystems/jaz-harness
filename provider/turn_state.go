package provider

import (
	"encoding/json"
	"strconv"
	"strings"
	"sync"
)

// TurnState holds sensitive provider routing state for exactly one logical turn.
// A host can checkpoint it in protected storage with MarshalCheckpoint.
type TurnState struct {
	mu         sync.Mutex
	threadID   string
	turn       string
	checkpoint turnStateCheckpoint
}

type turnStateCheckpoint struct {
	Scope string `json:"scope"`
	Token string `json:"token"`
}

func NewTurnState(threadID string, epoch int64) *TurnState {
	return &TurnState{threadID: threadID, turn: ReplayScope("turn/v1", threadID, strconv.FormatInt(epoch, 10))}
}

func (s *TurnState) MarshalCheckpoint() []byte {
	if s == nil {
		return nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.checkpoint.Token == "" {
		return nil
	}
	wire, _ := json.Marshal(s.checkpoint)
	return wire
}

// RestoreTurnState defers trust in the checkpoint until the adapter binds it
// to the current route and owner. Store checkpoint bytes as secrets.
func RestoreTurnState(threadID string, epoch int64, wire []byte) (*TurnState, error) {
	s := NewTurnState(threadID, epoch)
	if len(wire) == 0 {
		return s, nil
	}
	if err := json.Unmarshal(wire, &s.checkpoint); err != nil {
		return nil, err
	}
	if !validRouteToken(s.checkpoint.Token) {
		s.checkpoint = turnStateCheckpoint{}
	}
	return s, nil
}

func (s *TurnState) RouteToken(threadID, scope string) string {
	if s == nil || threadID != s.threadID {
		return ""
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	key := ReplayScope("route/v1", s.turn, threadID, scope)
	if s.checkpoint.Scope != key {
		s.checkpoint = turnStateCheckpoint{Scope: key}
	}
	return s.checkpoint.Token
}

func (s *TurnState) CaptureRouteToken(threadID, scope, token string) {
	if s == nil || threadID != s.threadID || !validRouteToken(token) {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	key := ReplayScope("route/v1", s.turn, threadID, scope)
	if s.checkpoint.Scope == key && s.checkpoint.Token == "" {
		s.checkpoint.Token = token
	}
}

func validRouteToken(token string) bool {
	return len(token) > 0 && len(token) <= 512 && strings.IndexFunc(token, func(r rune) bool {
		return r < 0x21 || r > 0x7e
	}) < 0
}

func (s *TurnState) Clear() {
	if s == nil {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.checkpoint = turnStateCheckpoint{}
}
