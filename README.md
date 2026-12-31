# qpu_priors

Empirical decoder prior calibration from syndrome shots (for real QPU and simulated noise).

Real QPU hardware does not follow uniform textbook SI1000 error rates, readout error, $T_1/T_2$, gate infidelities, and drift vary across qubits and over time. Rather than relying on an idealized analytical circuit noise model, this repository demonstrates recovering space-time Tanner-graph priors directly from detector spin correlations:

$$(1 - 2p_{uv})^2 = \frac{\langle x_u \rangle \langle x_v \rangle}{\langle x_u x_v \rangle}, \qquad x_u = 1 - 2D_u \in \{+1, -1\}$$

Tested on a `d=3, r=1` bit-flip repetition code under `SI1000(p=0.005)` noise (`200k` calibration shots, `100k` test shots decoded with `ldpc.BpLsdDecoder`), empirical correlation calibration matches `stim`'s exact analytical DEM priors within **`0.000759`** and achieves **identical** logical error rate (`620/100000`).

Parity, residual, and $\mathcal{O}(1/\sqrt{N_{\text{shots}}})$ convergence dashboard

![Tanner-Graph Empirical Prior Calibration](docs/img/priors.svg)

## Install & Run

```bash
git clone https://github.com/marcosj/qpu_priors
cd qpu_priors
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python priors.py [-c circuit] [-o output.npz]
python viz.py [output.npz]
```

## Output

```text
Edge         Stim exact   Calibrated       |Diff|
(0, -1)        0.011308     0.011178     0.000131
(0, 1)         0.011308     0.010958     0.000351
(0, 2)         0.036983     0.036667     0.000315
(0, 3)         0.002667     0.002914     0.000248
(1, -1)        0.011634     0.011543     0.000091
(1, 3)         0.036983     0.036224     0.000759
(2, -1)        0.032896     0.032534     0.000363
(2, 3)         0.032585     0.032341     0.000243
(3, -1)        0.032585     0.032167     0.000417
Max abs diff: 0.000759
LER (Stim exact): 620/100000 = 0.006200
LER (Calibrated): 620/100000 = 0.006200
```

# ToDo
- Add QPU input
- Code agnostic Tanner graph
