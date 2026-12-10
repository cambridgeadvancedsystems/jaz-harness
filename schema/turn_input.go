package schema

import "strings"

func TurnInput(text string, images []ImageSource, context string) Message {
	input := Message{Role: RoleUser, TurnContext: context}
	if strings.TrimSpace(text) != "" {
		input.Blocks = append(input.Blocks, ContentBlock{Type: BlockText, Text: text})
	}
	for _, image := range images {
		input.Blocks = append(input.Blocks, ContentBlock{Type: BlockImage, Image: &image})
	}
	if len(input.Blocks) == 0 && context != "" {
		input.Role = RoleDeveloper
	}
	return input
}
