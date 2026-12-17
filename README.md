# Quantum Simulations of Semiconductor Spectroscopy

This repository simulates optical spectroscopy of a two-band semiconductor on a
digital quantum computer and compares it with a classical solution of the
semiconductor Bloch equations (SBE).

A weak Gaussian probe pulse drives interband polarization in a parabolic
two-band model. The polarization and band populations are tracked in time, and
the linear optical susceptibility is obtained as the ratio of the Fourier
transforms of the polarization and the field. Quantum dynamics are simulated with
Qiskit Aer (Trotterized time evolution, optional hardware noise, a dephasing
channel). MPI can be used to spread independent k-points across processes, so the
code is suited to HPC clusters.

## Solvers

All solvers live in `run_engine.py` and read their parameters from `config.ini`.

| Class | Description | Output label |
|---|---|---|
| `Dynamics_classical` | Classical SBE without Coulomb terms, integrated with 4th-order Runge–Kutta. Reference solution. | `class_` |
| `Dynamics_quantum` | All k-points in one circuit with `2 * N_sites` qubits (Jordan–Wigner mapping). | `quant_` |
| `Dynamics_quantum_decoupled` | Each k-point simulated as an independent 2-qubit circuit. k-points are distributed over MPI ranks and gathered with `Allreduce`. | `quant_dec_` |

`run_engine1.py` is identical to `run_engine.py` except that the decoupled solver
calls `run_with_prerun()`, which first builds all estimator inputs and pickles
them to `pubs.pkl`, then executes them.

## Installation

Requires Python 3.12+ (tested with Python 3.14, Qiskit 2.6, Qiskit Aer 0.18).

```bash
git clone https://github.com/freude/sbe_qc.git
cd sbe_qc
```

With [uv](https://docs.astral.sh/uv/), install the locked dependencies (drop
`--extra mpi` to skip MPI support):

```bash
uv sync --extra mpi
```

Or with pip:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

`mpi4py` is listed in `requirements.txt` and needs an MPI library to build. On
Debian/Ubuntu:

```bash
sudo apt install openmpi-bin libopenmpi-dev
```

Without `mpi4py` the code still runs, on a single process.

## Running

Run the decoupled quantum solver with a given configuration file (defaults to
`config.ini`):

```bash
python sbe_runner.py config.ini
```

Run it in parallel over k-points, e.g. on 4 MPI ranks:

```bash
mpirun -n 4 python sbe_runner.py config_cpu_mpi.ini
```

Run the quantum decoupled solver followed by the classical reference (reads
`config.ini` from the current directory):

```bash
python run_engine.py
```

Other solvers can be selected by editing the bottom of `sbe_runner.py`, or from
Python:

```python
import run_engine
dyn = run_engine.Dynamics_classical()
dyn.run()
dyn.visualise()
```

## Output

When `[system] temp = True`, each run writes NumPy arrays to `tmp_dir`, named
`<quantity>_<label><timestamp>_<random>.npy`. Previous files with the same
quantity and label are deleted first.

| Quantity | Shape | Meaning |
|---|---|---|
| `time` | `(num_steps,)` | Time grid; sample `j` is the state at `time[j]`, starting from the initial state at `t = 0`. |
| `field` | `(num_steps,)` | Probe field on the time grid. |
| `pop_data_cond` | `(N_sites, num_steps)` | Conduction-band occupation per k-point. |
| `pop_data_val` | `(N_sites, num_steps)` | Valence-band occupation per k-point. |
| `pol_data1`, `pol_data2` | `(N_sites, num_steps)` | Real and imaginary parts of the microscopic polarization per k-point. |

Rows are ordered by k, `k = linspace(0, k_max, N_sites)`. The classical and quantum
solvers use the same labels, ordering and sign conventions, so their outputs can be
compared directly.

`make_plots.py` loads the newest classical and quantum result files from
`directory` (set at the top of the script) and plots polarizations, populations
and absorption spectra side by side.

## Units and conventions

- Energies are in eV and ħ = 1, so time is measured in ħ/eV (≈ 0.658 fs) and
  frequencies in eV.
- Bands are parabolic: `E_c(k) = band_gap + k²/m_e`, `E_v(k) = -k²/m_h`.
- In the quantum solvers, qubits `0..N-1` hold the valence band (in reverse k
  order) and qubits `N..2N-1` hold the conduction band. The initial state has the
  valence band filled and the conduction band empty (`init_vb = 1`, `init_cb = 0`).
- Dephasing: the classical solver damps the polarization at rate
  `2 * dephasing_energy`. The quantum solvers insert a `delay` on every qubit after
  each Trotter step and attach a phase-flip channel to it, which gives the same
  overall decay rate.
- Each Trotter step evaluates the field at the midpoint of the step.

## Configuration file: `config.ini`

`config_cpu_mpi.ini` is an example configuration for a noisy MPI run on CPUs.

### `[system]`

| Key | Description |
|---|---|
| `N_sites` | Number of k-points. |
| `k_max` | Largest wave vector; k-points are evenly spaced in `[0, k_max]`. |
| `temp` | Save results to `tmp_dir` (`True`/`False`). |
| `tmp_dir` | Output directory; created if missing. |

### `[band_structure]`

| Key | Description |
|---|---|
| `band_gap` | Band gap at k = 0, in eV. |
| `m_e`, `m_h` | Electron and hole effective masses. |

### `[dynamics]`

| Key | Description |
|---|---|
| `num_steps` | Number of time samples (Trotter steps + 1). |
| `evolution_time` | Total simulated time. |
| `dephasing_energy` | Dephasing rate (default `0.025`). |
| `init_cb`, `init_vb` | Optional initial band occupations, `0` or `1` (defaults `0` and `1`). |

### `[pulse]`

Gaussian probe `amp * exp(-(t - t0)² / (2 sigma²))`.

| Key | Description |
|---|---|
| `t0` | Pulse centre. |
| `sigma` | Pulse width. |
| `amp` | Pulse amplitude; keep it small to stay in the linear regime. |

### `[run_options]`

Passed to the Aer `EstimatorV2` as run options.

| Key | Description |
|---|---|
| `shots` | Number of shots. |
| `blocking_enable`, `blocking_qubits` | Aer qubit blocking, to reduce memory for wide circuits. |
| `cuStateVec_enable` | Use NVIDIA cuStateVec (GPU only). |
| `optimization_level` | Optimization level. |

### `[backend_options]`

| Key | Description |
|---|---|
| `method` | `statevector` or `matrix_product_state`. |
| `device` | `CPU` or `GPU`. |
| `batched_shots_gpu` | Batch shots on the GPU (`True`/`False`). |

### `[noise_model]`

| Key | Description |
|---|---|
| `noise` | Enable gate noise in addition to dephasing (`True`/`False`). |
| `model` | `frombackend` (noise model of the IBM fake backend `FakeKyoto`), `bitflip` (bit flip with p = 0.003 on single-qubit gates) or `depol` (depolarizing, p = 0.05). |

The dephasing channel is always applied, whatever `noise` is set to.

## Known issues

- With Qiskit 2.6 on Python 3.14 the transpiler occasionally fails with
  `pyo3_runtime.PanicException: RefCell already borrowed`. This happens
  intermittently and is not caused by the input; re-running usually succeeds.

## License

MIT License.
