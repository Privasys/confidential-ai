// Copyright (c) Privasys. All rights reserved.
// Licensed under the GNU Affero General Public License v3.0.

package billing

import (
	"fmt"
	"io"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
)

// pushMetrics counts what happened to usage pushes. Process-wide rather than
// per Reporter, so the counters survive a billing reconfigure (which swaps
// the Reporter).
var pushMetrics = &billingMetrics{unpricedLines: map[string]int64{}}

type billingMetrics struct {
	mu            sync.Mutex
	unpricedLines map[string]int64 // per model, refused with a 422
	dropped       atomic.Int64     // lines given up after a final failure
	lastStatus    atomic.Int64     // HTTP status of the last push, 0 = transport error
	lastStatusSet atomic.Bool
}

func (m *billingMetrics) addUnpriced(model string, n int64) {
	m.mu.Lock()
	m.unpricedLines[model] += n
	m.mu.Unlock()
}

// unpriced returns the per-model 422 count (tests).
func (m *billingMetrics) unpriced(model string) int64 {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.unpricedLines[model]
}

// WritePrometheus appends the usage-push metrics in the Prometheus text
// format:
//
//	cai_billing_unpriced_lines_total{model}  lines refused with a 422
//	cai_billing_dropped_lines_total          lines dropped after a final
//	                                         failure or the last retry
//	cai_billing_last_push_status             HTTP status of the last usage
//	                                         push (0: transport error);
//	                                         absent before the first push
func WritePrometheus(w io.Writer) {
	m := pushMetrics
	fmt.Fprintf(w, "# HELP cai_billing_unpriced_lines_total Usage lines the control plane refused because their model has no price (HTTP 422).\n")
	fmt.Fprintf(w, "# TYPE cai_billing_unpriced_lines_total counter\n")
	m.mu.Lock()
	models := make([]string, 0, len(m.unpricedLines))
	for model := range m.unpricedLines {
		models = append(models, model)
	}
	sort.Strings(models)
	for _, model := range models {
		fmt.Fprintf(w, "cai_billing_unpriced_lines_total{model=\"%s\"} %d\n", labelEscape(model), m.unpricedLines[model])
	}
	m.mu.Unlock()
	fmt.Fprintf(w, "# HELP cai_billing_dropped_lines_total Usage lines dropped after a final failure or the last retry.\n")
	fmt.Fprintf(w, "# TYPE cai_billing_dropped_lines_total counter\n")
	fmt.Fprintf(w, "cai_billing_dropped_lines_total %d\n", m.dropped.Load())
	if m.lastStatusSet.Load() {
		fmt.Fprintf(w, "# HELP cai_billing_last_push_status HTTP status of the last usage push (0: transport error).\n")
		fmt.Fprintf(w, "# TYPE cai_billing_last_push_status gauge\n")
		fmt.Fprintf(w, "cai_billing_last_push_status %d\n", m.lastStatus.Load())
	}
}

// labelEscape escapes a Prometheus label value.
func labelEscape(s string) string {
	return strings.NewReplacer(`\`, `\\`, `"`, `\"`, "\n", `\n`).Replace(s)
}
