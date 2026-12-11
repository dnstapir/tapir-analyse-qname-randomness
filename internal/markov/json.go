package markov

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
)

// on-disk representation of a Model
type modelJSON struct {
	Init        map[string]logProb            `json:"init"`
	Transitions map[string]map[string]logProb `json:"transitions"`

	TrainedNames int `json:"trained_names"`
}

// logProb marshals as a JSON number, or "-Inf" since JSON has no native
// representation for infinity.
type logProb float64

func (p logProb) MarshalJSON() ([]byte, error) {
	if math.IsInf(float64(p), -1) {
		return json.Marshal("-Inf")
	}
	return json.Marshal(float64(p))
}

func (p *logProb) UnmarshalJSON(data []byte) error {
	if string(data) == `"-Inf"` {
		*p = logProb(math.Inf(-1))
		return nil
	}

	var f float64
	if err := json.Unmarshal(data, &f); err != nil {
		return fmt.Errorf("invalid log-likelihood value %s: %w", data, err)
	}
	*p = logProb(f)
	return nil
}

// Save writes the model to path as JSON. It writes to a temporary file in the
// same directory and renames it into place, so an existing file at path is
// only replaced once the new model has been written in full.
func (m *Model) Save(path string) (err error) {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetIndent("", "  ")
	if err := enc.Encode(m.toJSON()); err != nil {
		return err
	}

	f, err := os.CreateTemp(filepath.Dir(path), filepath.Base(path)+".tmp-*")
	if err != nil {
		return err
	}
	defer func() {
		if err != nil {
			f.Close()
			os.Remove(f.Name())
		}
	}()

	// CreateTemp uses 0600; give the model the permissions os.Create would.
	if err := f.Chmod(0o644); err != nil {
		return err
	}
	if _, err := f.Write(buf.Bytes()); err != nil {
		return err
	}
	if err := f.Close(); err != nil {
		return err
	}
	return os.Rename(f.Name(), path)
}

func Load(path string) (*Model, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	var aux modelJSON
	dec := json.NewDecoder(f)
	if err := dec.Decode(&aux); err != nil {
		return nil, err
	}

	return aux.toModel()
}

func (m *Model) toJSON() modelJSON {
	aux := modelJSON{
		Init:         make(map[string]logProb, l),
		Transitions:  make(map[string]map[string]logProb, l),
		TrainedNames: m.trainedNames,
	}

	for i := range l {
		aux.Init[alphabet[i:i+1]] = logProb(m.transitions[l][i])

		inner := make(map[string]logProb, l)
		for j := range l {
			inner[alphabet[j:j+1]] = logProb(m.transitions[i][j])
		}
		aux.Transitions[alphabet[i:i+1]] = inner
	}

	return aux
}

func alphabetIndex(key string) (int, error) {
	if len(key) != 1 {
		return 0, fmt.Errorf("expected a single character")
	}
	i := strings.IndexByte(alphabet, key[0])
	if i < 0 {
		return 0, fmt.Errorf("character not in alphabet %q", alphabet)
	}
	return i, nil
}

// checkLogProb returns an error unless p is a valid log-probability: a value
// <= 0, where -Inf means probability 0 and 0 means probability 1. NaN is
// rejected too.
func checkLogProb(p logProb) error {
	if !(p <= 0) {
		return fmt.Errorf("%v is not a log-probability (must be <= 0)", float64(p))
	}
	return nil
}

func (aux *modelJSON) toModel() (*Model, error) {
	m := new()
	m.trainedNames = aux.TrainedNames

	if len(aux.Init) != l {
		return nil, fmt.Errorf("init has %d entries, expected %d", len(aux.Init), l)
	}
	for key, prob := range aux.Init {
		i, err := alphabetIndex(key)
		if err != nil {
			return nil, fmt.Errorf("invalid init key %q: %w", key, err)
		}
		if err := checkLogProb(prob); err != nil {
			return nil, fmt.Errorf("init[%q]: %w", key, err)
		}
		m.transitions[l][i] = float64(prob)
	}

	if len(aux.Transitions) != l {
		return nil, fmt.Errorf("transitions has %d rows, expected %d", len(aux.Transitions), l)
	}
	for key, row := range aux.Transitions {
		i, err := alphabetIndex(key)
		if err != nil {
			return nil, fmt.Errorf("invalid transitions key %q: %w", key, err)
		}
		if len(row) != l {
			return nil, fmt.Errorf("transitions[%q] has %d entries, expected %d", key, len(row), l)
		}
		for nextKey, prob := range row {
			j, err := alphabetIndex(nextKey)
			if err != nil {
				return nil, fmt.Errorf("invalid transitions[%q] key %q: %w", key, nextKey, err)
			}
			if err := checkLogProb(prob); err != nil {
				return nil, fmt.Errorf("transitions[%q][%q]: %w", key, nextKey, err)
			}
			m.transitions[i][j] = float64(prob)
		}
	}

	return m, nil
}
