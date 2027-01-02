package cache

import (
	"bytes"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

func TestDispatchControlsExcludedFromCacheIdentityAndStoredBody(t *testing.T) {
	plain := llmprotocol.Request{
		Model: "gpt-4o",
		Messages: []llmprotocol.Message{{
			Role:    llmprotocol.RoleUser,
			Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "Summarize the changelog"}},
		}},
	}
	tier := "flex"
	prio := int32(10)
	withControls := plain.Clone()
	withControls.ServiceTier = &tier
	withControls.Priority = &prio

	plainID, err := BuildSemanticRequestIdentity(plain)
	if err != nil {
		t.Fatal(err)
	}
	controlsID, err := BuildSemanticRequestIdentity(*withControls)
	if err != nil {
		t.Fatal(err)
	}
	if plainID.ExactFingerprint != controlsID.ExactFingerprint {
		t.Fatalf("exact fingerprint diverged: plain=%s controls=%s", plainID.ExactFingerprint, controlsID.ExactFingerprint)
	}
	if plainID.CompatibilityFingerprint != controlsID.CompatibilityFingerprint {
		t.Fatalf("compatibility fingerprint diverged: plain=%s controls=%s", plainID.CompatibilityFingerprint, controlsID.CompatibilityFingerprint)
	}

	plainStored, err := MarshalSemanticRequest(plain)
	if err != nil {
		t.Fatal(err)
	}
	controlsStored, err := MarshalSemanticRequest(*withControls)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(plainStored, controlsStored) {
		t.Fatalf("stored semantic request diverged:\nplain:    %s\ncontrols: %s", plainStored, controlsStored)
	}
	if bytes.Contains(controlsStored, []byte("service_tier")) || bytes.Contains(controlsStored, []byte("priority")) {
		t.Fatalf("stored semantic request must not contain dispatch controls: %s", controlsStored)
	}

	// Pin exact and compatibility fingerprints for the plain request so adding
	// omitempty fields to llmprotocol.Request never shifts existing cache keys.
	const wantExact = "0e4f4eaef6e6fa35a628c00910fdcc4dd1d58aa11bb20f83e8347d14441129c4"
	const wantCompat = "2bb77d97de1370b88afd3dc4d5a6ba29a68349811e15e7d6cf03b751ecf9e392"
	if plainID.ExactFingerprint != wantExact || plainID.CompatibilityFingerprint != wantCompat {
		t.Fatalf("pinned cache keys changed: got exact=%s compat=%s", plainID.ExactFingerprint, plainID.CompatibilityFingerprint)
	}
}
