package markov

import (
	"errors"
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
		arr[i] = L
	}

	lower := strings.ToLower(alphabet)
	upper := strings.ToUpper(alphabet)

	for i := range L {
		arr[lower[i]] = i
		arr[upper[i]] = i
	}

	return arr
}()

// inAlphabet reports whether every byte in domain is in the alphabet (either
// case). It is true for the empty string; check for that separately.
func inAlphabet(domain string) bool {
	for i := 0; i < len(domain); i++ {
		if charIndex[domain[i]] == L {
			return false
		}
	}
	return true
}

var (
	// ErrEmptyDomain is returned by Train and Score for an empty domain.
	ErrEmptyDomain = errors.New("domain is empty")

	// ErrInvalidCharacter is returned by Train for a domain containing a byte
	// outside the alphabet.
	ErrInvalidCharacter = errors.New("domain contains characters outside the alphabet")

	// ErrZeroProbability is returned by Score when the model gives a domain
	// zero probability (a log-likelihood of -Inf). This happens when the
	// domain contains a byte outside the alphabet, or, for a model trained
	// with k = 0, a start character or transition never seen in training.
	ErrZeroProbability = errors.New("domain has zero probability under the model")
)

type Model struct {
	trans [L + 1][L + 1]float64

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
	for i := range L + 1 {
		for j := range L + 1 {
			m.trans[i][j] = negInf
		}
	}

	return m
}

// Train estimates log-likelihoods from a list of domains. When k is 0, only
// observed symbols and transitions are updated (unobserved stay at -Inf).
// When k > 0, Laplace smoothing is applied over the full alphabet.
func Train(domains <-chan string, k float64) (*Model, error) {
	if k < 0 {
		return nil, fmt.Errorf("smoothing k must be >= 0, got %v", k)
	}
	m := new()

	initCounts := make(map[byte]int)
	transitionCounts := make(map[byte]map[byte]int)
	transitionTotals := make(map[byte]int)

	for domain := range domains {
		if domain == "" {
			return nil, ErrEmptyDomain
		}
		domain = strings.ToLower(domain)
		if !inAlphabet(domain) {
			return nil, fmt.Errorf("%w: %q (allowed: %q)", ErrInvalidCharacter, domain, alphabet)
		}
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

	return m, nil
}

// Score returns the total log-likelihood of domain.
func (m *Model) Score(domain string) (float64, error) {
	if domain == "" {
		return math.Inf(-1), ErrEmptyDomain
	}
	score := 0.0
	for i := 0; i < len(domain); i++ {
		if i == 0 {
			score += *m.Init(domain[i])
		} else {
			score += *m.Trans(domain[i-1], domain[i])
		}
	}
	if math.IsInf(score, -1) {
		return score, fmt.Errorf("%w: %q", ErrZeroProbability, domain)
	}
	return score, nil
}

// ScoreNormalized returns the normalized log-likelihood of domain.
func (m *Model) ScoreNormalized(domain string) (float64, error) {
	score, err := m.Score(domain)
	if err != nil {
		return 0, err
	}
	return score / float64(len(domain)), nil
}
