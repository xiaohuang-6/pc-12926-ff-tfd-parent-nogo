# PC-12926: Clustering Obstruction for Frustration-Free Quasi-Local TFD Parents

This package presents a rigorous, self-contained negative partial result for **PC-12926** (*Uniformly gapped parents for two-dimensional thermofield doubles*): ordinary uniform exponential clustering of a 2D finite-range Gibbs state (and even of its canonical purification $|\mathrm{TFD}\rangle$) does **not** suffice to guarantee the existence of a uniformly gapped, frustration-free, rapidly decaying quasi-local parent Hamiltonian on the doubled lattice — even allowing non-symmetric, non-commuting, non-diagonal-preserving quantum interactions and any uniformly bounded ground-space degeneracy.

## Contents

- `proof.md` — Complete self-contained proofs of:
  - **Theorem 1** (uniform exponential clustering of $\pi_N$ at $\beta = 50$, $k = \lfloor 2N/5 \rfloor$, decay rate $28$) and **Corollary 1** (clustering of local observables in $|\mathrm{TFD}_N\rangle$).
  - **Theorem 2** (exponentially closing spectral gap $\lambda_2(\mathcal{H}_N^{\mathrm{HB}}) \le e^{220 - 46N}$ for all $N \ge 10$ of the single-site heat-bath Glauber parent, via a Full-Line Dichotomy saddle bound, an injective boundary-inversion map, and a prefix-free BFS dual encoding).
  - **Theorem 3** (Quantum Dominance Lemma, Finite-Volume Poincaré Comparison Lemma, and universal no-go theorem $\lambda_2(K_N) \to 0$ for every frustration-free rapidly decaying quasi-local parent $K_N$, covering finite-range, exponential, stretched-exponential, and power-law $\alpha > 5$ decay).
  - **Corollary 4** (extension to any uniformly bounded ground-space degeneracy $D_0$ via $M = \lceil \log_2(D_0 + 1) \rceil$ decoupled copies on a single 2D square lattice).
- `verify.py` — Independent verification script using `flint.arb` (80 digits), `Decimal` (`ROUND_FLOOR`/`ROUND_CEILING`), `numpy`, and `scipy`.
- `check_output.txt` — Exact output produced by `python3 -B verify.py`.
- `candidate.json` — Structured metadata and key verified claims.
- `log.md` — Research log, duplicate check, sources opened, dead ends, and verification record.

## Reproduction

```bash
python3 -B verify.py
```

Requires Python 3 with `numpy`, `scipy`, and `python-flint` (`flint.arb`). Exit status is `0` with a final JSON summary line containing `"status": "PASS"`.

## Key Verified Results

- Parameters: $\Lambda_N = \{-N, \dots, N\}^2$, $k = \lfloor 2N/5 \rfloor$, $\beta = 50$, $J = 1$, boundary fields $h_v \in \{0, 1\}$.
- Theorem 1: $|\mathrm{Cov}_{\pi_N}(f_A, f_B)| \le 2\|f_A\|_\infty\|f_B\|_\infty \min(|A|, |B|) e^{-28\,\mathrm{dist}_1(A, B)}$ for all $N \ge 10$ and disjoint $A, B$.
- Theorem 2: $\lambda_2(\mathcal{H}_N^{\mathrm{HB}}) \le e^{220 - 46N}$ for all $N \ge 10$ (e.g., $\le 10^{-104.23}$ at $N = 10$, $\le 10^{-1902.21}$ at $N = 100$).
- Theorem 3 (certified `flint.arb` examples, $C_0 = 1$):
  - Finite-range $r_0 = 1$: $\lambda_2(K_N) \le 10^{-28.66}$ at $N = 41$, $\le 10^{-1000}$ at $N = 141$.
  - Exponentially quasi-local ($\mu = 1$): $\lambda_2(K_N) \le 10^{-9.60}$ at $N = 20000$, $\le 10^{-10.12}$ at $N = 30000$, $\le 10^{-10.81}$ at $N = 100000$ (with $r_* = \lceil 4\ln(2N+1) \rceil$).
  - Power-law quasi-local ($\alpha = 6$): $\lambda_2(K_N) \le 10^{-2.60}$ at $N = 10^{10}$, $\le 10^{-3.10}$ at $N = 10^{12}$ (with $r_* = \lfloor N^{9/20} \rfloor$).
- Quantum Dominance Lemma check (`k_X` leaking out of $\mathcal{H}_{\mathrm{diag}}$ with norm `0.594921`, imaginary norm `1.445125`, non-commutativity `0.214966`, $|\mathrm{TFD}\rangle$ residual `3.88e-17`): max ratio `0.297304 <= 1`.
- Finite-Volume Poincaré Comparison check on $2\times 1$, $2\times 2$, $3\times 1$ Ising patches: max normalized ratio `0.01154738 <= 1`.

## Scope and Limitations

This result does **not** settle non-frustration-free quasi-local parent Hamiltonians (whose local terms do not individually annihilate $|\mathrm{TFD}_N\rangle$), nor does it provide a translation-invariant (boundary-field-free) counterexample. It complements `arXiv:2611.17433` (Theorems 22–23) by proving that ordinary short-range clustering cannot replace strong correlation decay for any frustration-free rapidly decaying quasi-local parent.

## Reproduction and provenance

Run `sh verify.sh` in this directory. The recorded output is in [check_output.txt](check_output.txt). The derivation is in [proof.md](proof.md) and the research summary in [log.md](log.md).

[Timestamped research trajectory](trace/events.jsonl) includes the recoverable research tool calls, their outputs and final verification. Each row is one pair. Timestamps are in UTC. Earlier screening results need not be part of the proof. Event names beginning with A refer to Antigravity and C to Codex. The last row records a fresh run of the packaged check. Failed attempts are retained where logged. The source harness may have truncated output. External works may be represented by their locators. Private conversation, internal reasoning, unrelated operations, local identifiers and access details are excluded or redacted. Historical commands depend on session state and should not be executed.

Original text and data are offered under CC BY 4.0 and original code under Apache-2.0. External sources remain subject to their own terms.
