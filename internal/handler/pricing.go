// Copyright (c) Privasys. All rights reserved.
// Licensed under the GNU Affero General Public License v3.0.

package handler

import (
	"context"
	"fmt"
)

// checkPrices is the fleet's price check (models.PriceCheck) when
// --price-check is on: one probe through the live billing reporter for all
// the ids, and a refusal for every id the control plane does not price.
// Fail closed: no reporter, a failed probe, an answer without verdicts or
// without this id's verdict all refuse.
func (h *Handler) checkPrices(ctx context.Context, ids []string) map[string]error {
	out := make(map[string]error, len(ids))
	refuseAll := func(err error) map[string]error {
		for _, id := range ids {
			out[id] = fmt.Errorf("price check failed: %v", err)
		}
		return out
	}
	rep := h.billingReporter()
	if rep == nil {
		return refuseAll(fmt.Errorf("metering is not configured, so no price can be confirmed"))
	}
	verdicts, err := rep.ProbePrices(ctx, ids)
	if err != nil {
		return refuseAll(err)
	}
	for _, id := range ids {
		v, ok := verdicts[id]
		switch {
		case !ok:
			out[id] = fmt.Errorf("price check failed: the control plane gave no verdict for %s", id)
		case !v.Priced:
			out[id] = fmt.Errorf("no price configured for %s", id)
		default:
			out[id] = nil
		}
	}
	return out
}
