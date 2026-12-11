// Package markov implements first-order markov models based on letter
// transitions in domain names. Intended for identification of algorithmically
// generated domain names (AGD).
package markov

import (
	"errors"
	"fmt"
	"math"
	"strings"
)

const (
	alphabet = "abcdefghijklmnopqrstuvwxyz0123456789-"
	l        = len(alphabet)

	// invalidIndex is the charIndex value for bytes outside the alphabet.
	invalidIndex = 0xff
)

var negInf = math.Inf(-1)

var charIndex = func() [256]int {
	var arr [256]int
	for i := range arr {
		arr[i] = invalidIndex
	}

	lower := strings.ToLower(alphabet)
	upper := strings.ToUpper(alphabet)

	for i := range l {
		arr[lower[i]] = i
		arr[upper[i]] = i
	}

	return arr
}()

// inAlphabet reports whether every byte in domain is in the alphabet
func inAlphabet(domain string) bool {
	for i := 0; i < len(domain); i++ {
		if charIndex[domain[i]] == invalidIndex {
			return false
		}
	}
	return true
}

var (
	// ErrEmptyDomain is returned by Train and Score for an empty domain.
	ErrEmptyDomain = errors.New("domain is empty")

	// ErrInvalidCharacter is returned by Train and Score for a domain
	// containing a byte outside the alphabet.
	ErrInvalidCharacter = errors.New("domain contains characters outside the alphabet")
)

type Model struct {
	transitions [l + 1][l + 1]float64

	trainedNames int
}

func (m *Model) init(c byte) *float64 {
	return &m.transitions[l][charIndex[c]]
}

func (m *Model) trans(a byte, b byte) *float64 {
	return &m.transitions[charIndex[a]][charIndex[b]]
}

func new() *Model {
	m := &Model{}

	for i := range l + 1 {
		for j := range l + 1 {
			m.transitions[i][j] = negInf
		}
	}

	return m
}

// Train estimates log-likelihoods from a list of domains. When k is 0, only
// observed symbols and transitions are updated (unobserved stay at -Inf).
// When k > 0, Laplace smoothing is applied over the full alphabet.
func Train(domains <-chan string, k float64) (*Model, error) {
	if k < 0 || math.IsNaN(k) || math.IsInf(k, 0) {
		return nil, fmt.Errorf("smoothing k must be finite and >= 0, got %v", k)
	}
	m := new()

	initCounts := make(map[byte]int)
	transitionCounts := make(map[byte]map[byte]int)
	transitionTotals := make(map[byte]int)

	for domain := range domains {
		if domain == "" {
			return nil, ErrEmptyDomain
		}
		if !inAlphabet(domain) {
			return nil, fmt.Errorf("%w: %q (allowed: %q)", ErrInvalidCharacter, domain, alphabet)
		}
		domain = strings.ToLower(domain)

		initCounts[domain[0]]++
		m.trainedNames++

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
			*m.init(char) = math.Log(float64(count)) - math.Log(float64(m.trainedNames))
		}

		for char, counts := range transitionCounts {
			for nextChar, count := range counts {
				*m.trans(char, nextChar) = math.Log(float64(count)) - math.Log(float64(transitionTotals[char]))
			}
		}

	} else {
		for i := range vocabSize {
			char := alphabet[i]
			*m.init(char) = math.Log(float64(initCounts[char])+k) - math.Log(float64(m.trainedNames)+k*float64(vocabSize))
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
				*m.trans(char, nextChar) = math.Log(float64(count)+k) - math.Log(float64(total)+k*float64(vocabSize))
			}
		}
	}

	return m, nil
}

// Score returns the total log-likelihood of domain.
func (m *Model) Score(domain string) (float64, error) {
	if domain == "" {
		return negInf, ErrEmptyDomain
	}
	score := 0.0
	prev := l
	for i := 0; i < len(domain); i++ {
		cur := charIndex[domain[i]]
		if cur == invalidIndex {
			return negInf, fmt.Errorf("%w: %q (allowed: %q)", ErrInvalidCharacter, domain, alphabet)
		}
		score += m.transitions[prev][cur]
		prev = cur
	}
	return score, nil
}

// ScoreNormalized returns the normalized log-likelihood of domain.
func (m *Model) ScoreNormalized(domain string) (float64, error) {
	score, err := m.Score(domain)
	if err != nil {
		return score, err
	}
	return score / float64(len(domain)), nil
}
