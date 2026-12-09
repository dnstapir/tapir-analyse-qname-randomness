package markov

import (
	"fmt"
	"math"
	"strings"
)

const (
	alphabet = "abcdefghijklmnopqrstuvwxyz0123456789-"
	L        = len(alphabet)
)

var charIndex = func() [256]int {
	var arr [256]int
	for i := range arr {
		arr[i] = 0xFF
	}

	lower := strings.ToLower(alphabet)
	upper := strings.ToUpper(alphabet)

	for i := range L {
		arr[lower[i]] = i
		arr[upper[i]] = i
	}

	return arr
}()

type Model struct {
	trans [L + 1][L]float64

	e [L + 1]float64
	v [L + 1]float64

	TrainedNames int
}

func (m *Model) Init(c byte) *float64 {
	return &m.trans[L][charIndex[c]]
}

func (m *Model) Trans(a byte, b byte) *float64 {
	return &m.trans[charIndex[a]][charIndex[b]]
}

func new() *Model {
	m := &Model{}

	negInf := math.Inf(-1)
	for i := range len(alphabet) {
		a := alphabet[i]
		*m.Init(a) = negInf

		for j := range len(alphabet) {
			b := alphabet[j]
			*m.Trans(a, b) = negInf
		}
	}

	return m
}

func (m *Model) calcExpVar() {
	m.e[L] = 0
	for i := range L + 1 {
		m.e[i] = 0
		for j := range alphabet {
			logProb := m.trans[i][j]
			m.e[i] += math.Pow(math.E, logProb) * logProb
		}

		for j := range alphabet {
			logProb := m.trans[i][j]
			m.v[i] += math.Pow(math.E, logProb)*(logProb*logProb) - m.e[i]
		}
	}
}

// Train estimates log-likelihoods from domains. When k is 0, only observed
// symbols and transitions are updated (unobserved stay at -Inf). When k > 0,
// Laplace smoothing is applied over the full alphabet.
func Train(domains <-chan string, k float64) (*Model, error) {
	if k < 0 {
		return nil, fmt.Errorf("smoothing k must be >= 0, got %v", k)
	}
	m := new()

	initCounts := make(map[byte]int)
	transitionCounts := make(map[byte]map[byte]int)
	transitionTotals := make(map[byte]int)

	for domain := range domains {
		initCounts[domain[0]]++
		m.TrainedNames++

		for i := 0; i < len(domain); i++ {
			if i == 0 {
				continue
			}
			if transitionCounts[domain[i-1]] == nil {
				transitionCounts[domain[i-1]] = make(map[byte]int)
			}
			transitionCounts[domain[i-1]][domain[i]]++
			transitionTotals[domain[i-1]]++
		}
	}

	vocabSize := len(alphabet)

	if k == 0 {
		for char, count := range initCounts {
			*m.Init(char) = math.Log(float64(count)) - math.Log(float64(m.TrainedNames))
		}

		for char, counts := range transitionCounts {
			for nextChar, count := range counts {
				*m.Trans(char, nextChar) = math.Log(float64(count)) - math.Log(float64(transitionTotals[char]))
			}
		}

	} else {
		for i := range vocabSize {
			char := alphabet[i]
			*m.Init(char) = math.Log(float64(initCounts[char])+k) - math.Log(float64(m.TrainedNames)+k*float64(vocabSize))
		}

		for i := range vocabSize {
			char := alphabet[i]
			counts := transitionCounts[char]
			total := transitionTotals[char]
			for j := range vocabSize {
				nextChar := alphabet[j]
				count := 0
				if counts != nil {
					count = counts[nextChar]
				}
				*m.Trans(char, nextChar) = math.Log(float64(count)+k) - math.Log(float64(total)+k*float64(vocabSize))
			}
		}
	}

	m.calcExpVar()

	return m, nil
}

// Score returns the total log-likelihood of domain.
func (m *Model) Score(domain string) (float64, error) {
	score := 0.0
	for i := 0; i < len(domain); i++ {
		if i == 0 {
			score += *m.Init(domain[i])
		} else {
			score += *m.Trans(domain[i-1], domain[i])
		}
	}
	return score, nil
}

func (m *Model) ScoreNormalized(domain string) (float64, error) {
	score, err := m.Score(domain)
	if err != nil {
		return 0, err
	}
	return score / float64(len(domain)), nil
}
