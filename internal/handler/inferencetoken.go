package handler

import (
	"errors"
	"log"
	"strings"
	"sync"
)

// Which privasys.id tokens may pay for inference.
//
// The issuer signs tokens for every site and app a person signs in to, so a
// valid signature says who the person is, not that they meant this service.
// A token is accepted only when it is addressed to it:
//
//	app:<this app's id>   a sign-in for this app
//	privasys-inference    an API key made in the developer portal
//
// OIDCAudience is not used for this: it names the platform audience the owner
// roles are built from.
const inferenceKeyAudience = "privasys-inference"

// accessTokenTyp is the `typ` claim the issuer puts on access tokens and API
// keys. An ID token has none.
const accessTokenTyp = "at+jwt"

var errTokenNotForInference = errors.New("this token is not for this service: create an API key or sign in again")

// checkInferenceToken reports whether a verified token may be used for
// inference on the app appID (a UUID, hyphenated or not). Without an app id
// nothing is accepted.
func checkInferenceToken(c *OIDCClaims, appID string) error {
	own := strings.ToLower(strings.ReplaceAll(strings.TrimSpace(appID), "-", ""))
	if own == "" || c.Typ != accessTokenTyp || c.Approval {
		return errTokenNotForInference
	}
	for _, aud := range c.Audiences {
		if aud == inferenceKeyAudience || aud == "app:"+own {
			return nil
		}
	}
	return errTokenNotForInference
}

// refusedAudiences logs each refused audience once, so a client that was
// missed shows up. The audience is chosen by the caller: it is cut to a fixed
// length, quoted, and the set is bounded. Nothing else of the token is logged.
type refusedAudiences struct {
	mu   sync.Mutex
	seen map[string]struct{}
}

const (
	maxLoggedAudience   = 64
	maxRefusedAudiences = 64
)

func (s *refusedAudiences) note(c *OIDCClaims) {
	aud := strings.Join(c.Audiences, " ")
	if len(aud) > maxLoggedAudience {
		aud = aud[:maxLoggedAudience]
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, ok := s.seen[aud]; ok || len(s.seen) >= maxRefusedAudiences {
		return
	}
	if s.seen == nil {
		s.seen = map[string]struct{}{}
	}
	s.seen[aud] = struct{}{}
	log.Printf("[auth] inference token refused, audience %q", aud)
}
