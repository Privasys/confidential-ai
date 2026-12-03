package handler

import (
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/privasys/confidential-ai/internal/config"
)

// The runtime's statement opens the owner gates without a bearer, and only
// the runtime's: without its marker the header is ignored.
func TestRequireRoleAuth_ConfigureGrant(t *testing.T) {
	issuer, _ := jwksTestIDP(t)
	h := &Handler{
		cfg:          &config.Config{OIDCIssuer: issuer, OIDCAudience: "privasys-platform", AppID: "3a545cb7-740e-4d31-839b-7341359631a2"},
		oidcVerifier: NewOIDCVerifier(issuer, ""),
	}
	for _, tc := range []struct {
		name   string
		marker string
		values []string
		code   int
	}{
		{"owner", "1", []string{"role=owner; sub=p1"}, http.StatusOK},
		{"admin", "1", []string{"role=admin; sub=p1"}, http.StatusOK},
		{"no marker: forgeable, ignored", "", []string{"role=owner; sub=p1"}, http.StatusUnauthorized},
		{"marker off", "0", []string{"role=owner; sub=p1"}, http.StatusUnauthorized},
		{"marker without a header", "1", nil, http.StatusUnauthorized},
		{"unknown role", "1", []string{"role=manager; sub=p1"}, http.StatusUnauthorized},
		{"no subject", "1", []string{"role=owner; sub="}, http.StatusUnauthorized},
		{"no role", "1", []string{"sub=p1"}, http.StatusUnauthorized},
		{"extra field", "1", []string{"role=owner; sub=p1; role=admin"}, http.StatusUnauthorized},
		{"two headers", "1", []string{"role=owner; sub=p1", "role=owner; sub=p2"}, http.StatusUnauthorized},
		{"empty", "1", []string{""}, http.StatusUnauthorized},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv(configureGrantEnv, tc.marker)
			for route, gate := range map[string]func(http.HandlerFunc) http.HandlerFunc{
				"/v1/models/load": h.requireLoadAuth,
				"/configure":      h.requireConfigureAuth,
			} {
				called := false
				req := httptest.NewRequest("POST", route, nil)
				for _, v := range tc.values {
					req.Header.Add(configureGrantHeader, v)
				}
				rec := httptest.NewRecorder()
				gate(func(http.ResponseWriter, *http.Request) { called = true })(rec, req)
				if rec.Code != tc.code || called != (tc.code == http.StatusOK) {
					t.Errorf("%s: code=%d called=%v, want %d", route, rec.Code, called, tc.code)
				}
			}
		})
	}
}
