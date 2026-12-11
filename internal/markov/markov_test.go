package markov

import (
	"encoding/json"
	"errors"
	"math"
	"os"
	"path/filepath"
	"testing"
)

const eps = 1e-9

// train is a helper that trains a model on the given domains.
func train(t *testing.T, k float64, domains ...string) *Model {
	t.Helper()
	m, err := Train(feed(domains...), k)
	if err != nil {
		t.Fatalf("Train(%q, k=%v): %v", domains, k, err)
	}
	return m
}

func feed(domains ...string) <-chan string {
	ch := make(chan string, len(domains))
	for _, d := range domains {
		ch <- d
	}
	close(ch)
	return ch
}

func saveAndLoad(t *testing.T, m *Model) *Model {
	t.Helper()
	path := filepath.Join(t.TempDir(), "model.json")
	if err := m.Save(path); err != nil {
		t.Fatalf("Save: %v", err)
	}
	loaded, err := Load(path)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	return loaded
}

// --- charIndex / inAlphabet ---

func TestCharIndex(t *testing.T) {
	for b := range 256 {
		got := charIndex[b]
		lower := byte(b)
		if lower >= 'A' && lower <= 'Z' {
			lower += 'a' - 'A'
		}
		want := L
		for i := range l {
			if alphabet[i] == lower {
				want = i
				break
			}
		}
		if got != want {
			t.Errorf("charIndex[%q] = %d, want %d", byte(b), got, want)
		}
	}
}

func TestInAlphabet(t *testing.T) {
	tests := []struct {
		domain string
		want   bool
	}{
		{"", true}, // empty is checked separately
		{"google", true},
		{"GoOgLe", true},
		{"a-0-z9", true},
		{"goo_gle", false},
		{"a.b", false},
		{"a b", false},
		{"_", false},
		{"räksmörgås", false}, // multi-byte UTF-8
		{"abc\x00", false},
		{"abc\xff", false},
	}
	for _, tt := range tests {
		if got := inAlphabet(tt.domain); got != tt.want {
			t.Errorf("inAlphabet(%q) = %v, want %v", tt.domain, got, tt.want)
		}
	}
}

// --- Train ---

func TestTrainRejectsNegativeK(t *testing.T) {
	if _, err := Train(feed("google"), -1); err == nil {
		t.Fatal("expected error for negative k")
	}
}

func TestTrainEmptyDomain(t *testing.T) {
	_, err := Train(feed("google", ""), 1)
	if !errors.Is(err, ErrEmptyDomain) {
		t.Fatalf("got %v, want ErrEmptyDomain", err)
	}
}

func TestTrainInvalidCharacter(t *testing.T) {
	for _, d := range []string{"goo_gle", "_google", "google_", "a.b", "a b", "räka", "abc\xff"} {
		for _, k := range []float64{0, 1} {
			_, err := Train(feed("google", d), k)
			if !errors.Is(err, ErrInvalidCharacter) {
				t.Errorf("Train(%q, k=%v): got %v, want ErrInvalidCharacter", d, k, err)
			}
		}
	}
}

func TestTrainEmptyInput(t *testing.T) {
	for _, k := range []float64{0, 1} {
		m := train(t, k)
		if m.trainedNames != 0 {
			t.Errorf("k=%v: trainedNames = %d, want 0", k, m.trainedNames)
		}
	}
}

func TestTrainCountsNames(t *testing.T) {
	m := train(t, 1, "a", "bb", "ccc")
	if m.trainedNames != 3 {
		t.Fatalf("trainedNames = %d, want 3", m.trainedNames)
	}
}

// Uppercase input must train exactly the same model as lowercase input.
func TestTrainCaseInsensitive(t *testing.T) {
	for _, k := range []float64{0, 1} {
		lower := train(t, k, "google", "facebook", "a-1")
		upper := train(t, k, "GOOGLE", "FaceBook", "A-1")
		if lower.transitions != upper.transitions {
			t.Errorf("k=%v: uppercase training produced a different model", k)
		}
	}
}

// With k = 0 the probabilities are plain frequencies and anything unseen is -Inf.
func TestTrainUnsmoothedProbabilities(t *testing.T) {
	m := train(t, 0, "ab", "ac", "ba")

	check := func(name string, got, want float64) {
		t.Helper()
		if math.IsInf(want, -1) {
			if !math.IsInf(got, -1) {
				t.Errorf("%s = %v, want -Inf", name, got)
			}
			return
		}
		if math.Abs(got-want) > eps {
			t.Errorf("%s = %v, want %v", name, got, want)
		}
	}

	check("Init(a)", *m.init('a'), math.Log(2.0/3))
	check("Init(b)", *m.init('b'), math.Log(1.0/3))
	check("Init(c)", *m.init('c'), negInf)
	check("Trans(a,b)", *m.trans('a', 'b'), math.Log(0.5))
	check("Trans(a,c)", *m.trans('a', 'c'), math.Log(0.5))
	check("Trans(b,a)", *m.trans('b', 'a'), 0)
	check("Trans(a,a)", *m.trans('a', 'a'), negInf)
	check("Trans(c,a)", *m.trans('c', 'a'), negInf)
}

// With k > 0 every start and transition probability is finite and each
// distribution over the alphabet sums to 1.
func TestTrainSmoothedDistributions(t *testing.T) {
	for _, k := range []float64{0.5, 1, 2} {
		m := train(t, k, "google", "facebook", "github", "x-1")
		for i := range l + 1 { // row l holds the start probabilities
			sum := 0.0
			for j := range l {
				p := m.transitions[i][j]
				if math.IsInf(p, 0) || math.IsNaN(p) {
					t.Fatalf("k=%v: trans[%d][%d] = %v, want finite", k, i, j, p)
				}
				sum += math.Exp(p)
			}
			if math.Abs(sum-1) > 1e-9 {
				t.Errorf("k=%v: row %d sums to %v, want 1", k, i, sum)
			}
		}
	}
}

// Observed rows of an unsmoothed model also sum to 1.
func TestTrainUnsmoothedRowsSumToOne(t *testing.T) {
	m := train(t, 0, "google", "facebook", "github")
	for i := range l + 1 {
		sum := 0.0
		for j := range l {
			sum += math.Exp(m.transitions[i][j])
		}
		if sum != 0 && math.Abs(sum-1) > 1e-9 {
			t.Errorf("row %d sums to %v, want 0 or 1", i, sum)
		}
	}
}

// The extra column for unknown bytes must never get a probability.
func TestTrainUnknownColumnStaysNegInf(t *testing.T) {
	for _, k := range []float64{0, 1} {
		m := train(t, k, "google", "facebook")
		for i := range L + 1 {
			if !math.IsInf(m.trans[i][L], -1) {
				t.Errorf("k=%v: trans[%d][L] = %v, want -Inf", k, i, m.trans[i][L])
			}
		}
	}
}

// --- Score ---

func TestScoreEmptyDomain(t *testing.T) {
	m := train(t, 1, "google")
	score, err := m.Score("")
	if !errors.Is(err, ErrEmptyDomain) {
		t.Fatalf("got %v, want ErrEmptyDomain", err)
	}
	if !math.IsInf(score, -1) {
		t.Errorf("score = %v, want -Inf", score)
	}
}

func TestScoreInvalidCharacter(t *testing.T) {
	for _, k := range []float64{0, 1} {
		m := train(t, k, "google")
		for _, d := range []string{"_google", "goo_gle", "google_", "a.b", "räka", "\xff"} {
			score, err := m.Score(d)
			if !errors.Is(err, ErrInvalidCharacter) {
				t.Errorf("k=%v Score(%q): got %v, want ErrInvalidCharacter", k, d, err)
			}
			if !math.IsInf(score, -1) {
				t.Errorf("k=%v Score(%q) = %v, want -Inf", k, d, score)
			}
		}
	}
}

// Score is the start probability plus every transition probability.
func TestScoreIsSumOfLogProbs(t *testing.T) {
	m := train(t, 1, "google", "facebook", "github")
	for _, d := range []string{"g", "go", "google", "xyz-01", "zzzz"} {
		want := *m.init(d[0])
		for i := 1; i < len(d); i++ {
			want += *m.trans(d[i-1], d[i])
		}
		got, err := m.Score(d)
		if err != nil {
			t.Fatalf("Score(%q): %v", d, err)
		}
		if math.Abs(got-want) > eps {
			t.Errorf("Score(%q) = %v, want %v", d, got, want)
		}
	}
}

func TestScoreCaseInsensitive(t *testing.T) {
	m := train(t, 1, "google", "facebook")
	lower, err := m.Score("google")
	if err != nil {
		t.Fatal(err)
	}
	upper, err := m.Score("GoOgLe")
	if err != nil {
		t.Fatal(err)
	}
	if lower != upper {
		t.Errorf("Score(GoOgLe) = %v, Score(google) = %v, want equal", upper, lower)
	}
}

// With k = 0, a valid name with an unseen transition scores -Inf without error.
func TestScoreUnseenTransitionUnsmoothed(t *testing.T) {
	m := train(t, 0, "google")
	score, err := m.Score("gx")
	if err != nil {
		t.Fatalf("Score: %v", err)
	}
	if !math.IsInf(score, -1) {
		t.Errorf("score = %v, want -Inf", score)
	}
}

// With k > 0, a valid name with an unseen transition scores a finite number
// without error.
func TestScoreUnseenTransitionSmoothed(t *testing.T) {
	m := train(t, 1, "google")
	score, err := m.Score("gx")
	if err != nil {
		t.Fatalf("Score: %v", err)
	}
	if math.IsInf(score, 0) || math.IsNaN(score) {
		t.Errorf("score = %v, want a finite number", score)
	}
}

// A model should score names like its training data higher than random ones.
func TestScoreRanksTrainingDataHigher(t *testing.T) {
	m := train(t, 1, "google", "googleapis", "goodreads", "gogle", "googol")
	known, err := m.ScoreNormalized("google")
	if err != nil {
		t.Fatal(err)
	}
	random, err := m.ScoreNormalized("xq7vzk")
	if err != nil {
		t.Fatal(err)
	}
	if known <= random {
		t.Errorf("ScoreNormalized(google) = %v, want > ScoreNormalized(xq7vzk) = %v", known, random)
	}
}

func TestScoreNormalized(t *testing.T) {
	m := train(t, 1, "google", "facebook")
	for _, d := range []string{"g", "google", "facebook-1"} {
		score, err := m.Score(d)
		if err != nil {
			t.Fatal(err)
		}
		norm, err := m.ScoreNormalized(d)
		if err != nil {
			t.Fatal(err)
		}
		if math.Abs(norm-score/float64(len(d))) > eps {
			t.Errorf("ScoreNormalized(%q) = %v, want %v", d, norm, score/float64(len(d)))
		}
	}

	if _, err := m.ScoreNormalized(""); !errors.Is(err, ErrEmptyDomain) {
		t.Errorf("ScoreNormalized(\"\"): got %v, want ErrEmptyDomain", err)
	}
	if _, err := m.ScoreNormalized("a_b"); !errors.Is(err, ErrInvalidCharacter) {
		t.Errorf("ScoreNormalized(\"a_b\"): got %v, want ErrInvalidCharacter", err)
	}
}

// --- Save / Load ---

// A saved and loaded model must be identical, including the -Inf entries for
// unknown bytes (a loaded model used to have 0 there).
func TestSaveLoadRoundTrip(t *testing.T) {
	for _, k := range []float64{0, 1} {
		m := train(t, k, "google", "facebook", "github", "a-1")
		loaded := saveAndLoad(t, m)
		if loaded.trainedNames != m.trainedNames {
			t.Errorf("k=%v: trainedNames = %d, want %d", k, loaded.trainedNames, m.trainedNames)
		}
		if loaded.transitions != m.transitions {
			t.Errorf("k=%v: loaded model differs from saved model", k)
		}
	}
}

func TestLoadedModelScores(t *testing.T) {
	m := saveAndLoad(t, train(t, 1, "google", "facebook"))

	if _, err := m.Score("goo_gle"); !errors.Is(err, ErrInvalidCharacter) {
		t.Errorf("Score(goo_gle): got %v, want ErrInvalidCharacter", err)
	}
	if _, err := m.Score(""); !errors.Is(err, ErrEmptyDomain) {
		t.Errorf("Score(\"\"): got %v, want ErrEmptyDomain", err)
	}
	if s, err := m.Score("google"); err != nil || math.IsInf(s, 0) {
		t.Errorf("Score(google) = %v, %v, want finite and no error", s, err)
	}
}

func TestLogProbJSON(t *testing.T) {
	for _, v := range []float64{0, -1.5, negInf} {
		data, err := json.Marshal(logProb(v))
		if err != nil {
			t.Fatalf("Marshal(%v): %v", v, err)
		}
		var got logProb
		if err := json.Unmarshal(data, &got); err != nil {
			t.Fatalf("Unmarshal(%s): %v", data, err)
		}
		if float64(got) != v {
			t.Errorf("round trip of %v gave %v (JSON %s)", v, got, data)
		}
	}
	if string(mustMarshal(t, logProb(negInf))) != `"-Inf"` {
		t.Errorf(`-Inf should marshal as "-Inf"`)
	}
	var p logProb
	if err := json.Unmarshal([]byte(`"abc"`), &p); err == nil {
		t.Error(`expected error unmarshalling "abc"`)
	}
}

func mustMarshal(t *testing.T, v any) []byte {
	t.Helper()
	data, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	return data
}

func TestLoadRejectsMalformedModels(t *testing.T) {
	valid := func() modelJSON { return train(t, 1, "google").toJSON() }

	tests := []struct {
		name   string
		mutate func(*modelJSON)
	}{
		{"missing init entry", func(a *modelJSON) { delete(a.Init, "a") }},
		{"extra init entry", func(a *modelJSON) { a.Init["_"] = 0 }},
		{"invalid init key", func(a *modelJSON) { delete(a.Init, "a"); a.Init["_"] = 0 }},
		{"multi-char init key", func(a *modelJSON) { delete(a.Init, "a"); a.Init["ab"] = 0 }},
		{"missing transition row", func(a *modelJSON) { delete(a.Transitions, "a") }},
		{"invalid transition row key", func(a *modelJSON) {
			row := a.Transitions["a"]
			delete(a.Transitions, "a")
			a.Transitions["."] = row
		}},
		{"short transition row", func(a *modelJSON) { delete(a.Transitions["a"], "b") }},
		{"invalid transition column key", func(a *modelJSON) {
			delete(a.Transitions["a"], "b")
			a.Transitions["a"]["_"] = 0
		}},
		{"positive init value", func(a *modelJSON) { a.Init["a"] = 5 }},
		{"positive transition value", func(a *modelJSON) { a.Transitions["a"]["b"] = 0.001 }},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			aux := valid()
			tt.mutate(&aux)
			path := filepath.Join(t.TempDir(), "model.json")
			if err := os.WriteFile(path, mustMarshal(t, aux), 0o644); err != nil {
				t.Fatal(err)
			}
			if _, err := Load(path); err == nil {
				t.Error("expected Load to fail")
			}
		})
	}
}

func TestLoadErrors(t *testing.T) {
	dir := t.TempDir()
	if _, err := Load(filepath.Join(dir, "missing.json")); err == nil {
		t.Error("expected error for missing file")
	}

	bad := filepath.Join(dir, "bad.json")
	if err := os.WriteFile(bad, []byte("{not json"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := Load(bad); err == nil {
		t.Error("expected error for invalid JSON")
	}

	badValue := filepath.Join(dir, "bad-value.json")
	if err := os.WriteFile(badValue, []byte(`{"init": {"a": "oops"}}`), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := Load(badValue); err == nil {
		t.Error("expected error for a non-numeric log-probability")
	}
}

func TestTrainRejectsNonFiniteK(t *testing.T) {
	for _, k := range []float64{math.NaN(), math.Inf(1), math.Inf(-1)} {
		if _, err := Train(feed("google"), k); err == nil {
			t.Errorf("Train(k=%v): expected error", k)
		}
	}
}

// assertNoTempFiles fails if Save left any temporary files behind in dir.
func assertNoTempFiles(t *testing.T, dir string, keep ...string) {
	t.Helper()
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	for _, e := range entries {
		found := false
		for _, k := range keep {
			if e.Name() == k {
				found = true
			}
		}
		if !found {
			t.Errorf("unexpected file left in %s: %s", dir, e.Name())
		}
	}
}

func TestSaveOverwritesExistingFile(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "model.json")

	if err := train(t, 1, "google").Save(path); err != nil {
		t.Fatalf("first Save: %v", err)
	}
	second := train(t, 1, "facebook", "github")
	if err := second.Save(path); err != nil {
		t.Fatalf("second Save: %v", err)
	}

	loaded, err := Load(path)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	if loaded.transitions != second.transitions || loaded.trainedNames != second.trainedNames {
		t.Error("loaded model is not the one saved last")
	}
	assertNoTempFiles(t, dir, "model.json")
}

// A Save that fails must leave the existing model file untouched.
func TestSaveFailureKeepsExistingFile(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "model.json")

	if err := train(t, 1, "google").Save(path); err != nil {
		t.Fatalf("Save: %v", err)
	}
	before, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}

	bad := train(t, 1, "facebook")
	bad.transitions[0][0] = math.NaN() // JSON cannot encode NaN
	if err := bad.Save(path); err == nil {
		t.Fatal("expected Save to fail for a model containing NaN")
	}

	after, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("model file missing after failed Save: %v", err)
	}
	if string(before) != string(after) {
		t.Error("failed Save changed the existing model file")
	}
	assertNoTempFiles(t, dir, "model.json")
}

func TestSaveMissingDirectory(t *testing.T) {
	path := filepath.Join(t.TempDir(), "missing", "model.json")
	if err := train(t, 1, "google").Save(path); err == nil {
		t.Error("expected error saving into a missing directory")
	}
}

func TestSaveFilePermissions(t *testing.T) {
	path := filepath.Join(t.TempDir(), "model.json")
	if err := train(t, 1, "google").Save(path); err != nil {
		t.Fatal(err)
	}
	info, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	if perm := info.Mode().Perm(); perm != 0o644 {
		t.Errorf("model file permissions = %o, want 644", perm)
	}
}

// 0 (probability 1) and -Inf (probability 0) are both valid log-probabilities.
func TestLoadAcceptsBoundaryLogProbs(t *testing.T) {
	aux := train(t, 1, "google").toJSON()
	aux.Init["a"] = 0
	aux.Transitions["a"]["b"] = logProb(negInf)
	path := filepath.Join(t.TempDir(), "model.json")
	if err := os.WriteFile(path, mustMarshal(t, aux), 0o644); err != nil {
		t.Fatal(err)
	}
	m, err := Load(path)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	if *m.init('a') != 0 || !math.IsInf(*m.trans('a', 'b'), -1) {
		t.Errorf("Init(a) = %v, Trans(a,b) = %v, want 0 and -Inf", *m.init('a'), *m.trans('a', 'b'))
	}
}

// JSON cannot hold NaN, but toModel must still reject it.
func TestToModelRejectsNaN(t *testing.T) {
	aux := train(t, 1, "google").toJSON()
	aux.Init["a"] = logProb(math.NaN())
	if _, err := aux.toModel(); err == nil {
		t.Error("expected error for NaN init value")
	}

	aux = train(t, 1, "google").toJSON()
	aux.Transitions["a"]["b"] = logProb(math.NaN())
	if _, err := aux.toModel(); err == nil {
		t.Error("expected error for NaN transition value")
	}
}
