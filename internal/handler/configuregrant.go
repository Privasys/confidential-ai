package handler

import (
	"net/http"
	"os"
	"strings"
)

// The enclave runtime checks the caller's platform bearer on this app's
// configure route and its "owner" routes, withholds the bearer from the
// container, and states the result instead:
//
//	X-Privasys-Configure-Authorized: role=<owner|admin>; sub=<subject>
//
// Only the runtime writes the header, and it removes a client-sent copy, but
// only on a runtime that implements it. That runtime says so by setting
// PRIVASYS_CONFIGURE_GRANT=1 in every container it starts; anywhere else the
// header is forgeable and is ignored.
const (
	configureGrantHeader = "X-Privasys-Configure-Authorized"
	configureGrantEnv    = "PRIVASYS_CONFIGURE_GRANT"
)

// configureGranted reports whether the runtime vouches that the caller is
// this app's owner or admin. stated is false when the runtime says nothing
// about this request (no marker, or no header), which leaves the bearer check.
func configureGranted(r *http.Request) (granted, stated bool) {
	if strings.TrimSpace(os.Getenv(configureGrantEnv)) != "1" {
		return false, false
	}
	vals := r.Header.Values(configureGrantHeader)
	if len(vals) == 0 {
		return false, false
	}
	return len(vals) == 1 && validConfigureGrant(vals[0]), true
}

// validConfigureGrant reads the header strictly: exactly role and sub, in
// that order, role owner or admin, sub non-empty and free of separators.
func validConfigureGrant(v string) bool {
	parts := strings.Split(v, ";")
	if len(parts) != 2 {
		return false
	}
	role, okRole := strings.CutPrefix(strings.TrimSpace(parts[0]), "role=")
	sub, okSub := strings.CutPrefix(strings.TrimSpace(parts[1]), "sub=")
	if !okRole || !okSub || (role != "owner" && role != "admin") {
		return false
	}
	return sub != "" && !strings.ContainsAny(sub, " \t\r\n;,=\"")
}
