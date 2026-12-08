package handler

import (
	"crypto/tls"
	"net/http"
	"net/http/httptest"
	"testing"
)

// TestOutboundTLSOffersHybridKeyExchange keeps the outbound calls of this
// service (key sets, billing, revocation list, model downloads) able to
// negotiate the post-quantum hybrid group X25519MLKEM768.
//
// No client here sets curve preferences, so they rely on the Go defaults, and
// those defaults follow the `go` line of go.mod: below 1.24 the hybrid group
// is switched off even when a newer toolchain builds the binary. The test
// server accepts the hybrid group only, so the test fails as soon as a default
// client stops offering it.
func TestOutboundTLSOffersHybridKeyExchange(t *testing.T) {
	srv := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusNoContent)
	}))
	srv.TLS = &tls.Config{
		MinVersion:       tls.VersionTLS13,
		CurvePreferences: []tls.CurveID{tls.X25519MLKEM768},
	}
	srv.StartTLS()
	defer srv.Close()

	// A default transport with no curve preferences, as the service's own
	// clients use. Only the test certificate is trusted on top.
	client := &http.Client{Transport: &http.Transport{
		TLSClientConfig: &tls.Config{RootCAs: srv.Client().Transport.(*http.Transport).TLSClientConfig.RootCAs},
	}}
	resp, err := client.Get(srv.URL)
	if err != nil {
		t.Fatalf("the default client could not reach a server that accepts X25519MLKEM768 only: %v", err)
	}
	defer resp.Body.Close()
	if resp.TLS == nil || resp.TLS.CurveID != tls.X25519MLKEM768 {
		t.Fatalf("negotiated group = %v, want X25519MLKEM768", resp.TLS.CurveID)
	}
}
