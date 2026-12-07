"""Numerical proposals and exact acceptance for an essential-matrix SOS bound."""

from fractions import Fraction
import time

import numpy as np


DIM = 13
COEFFICIENTS = 7
MULTIPLIER_BITS = (32, 48, 64)
LP_STEPS = 40
LP_SECONDS = .05
MULTIPLIER_LIMIT = 100.
MIN_NUMERIC_EIGENVALUE = 1e-8


def _constraint_forms():
    """Integer quadratic-form matrices for 2(||t||^2-c^2) and 2(EE^T+tt^T-c^2I)."""
    forms = []
    scale = np.zeros((DIM, DIM), dtype=np.int64)
    for i in range(9, 12):
        scale[i, i] = 2
    scale[12, 12] = -2
    forms.append(scale)
    for i in range(3):
        for j in range(i, 3):
            form = np.zeros((DIM, DIM), dtype=np.int64)
            for k in range(3):
                a, b = 3*i+k, 3*j+k
                if a == b:
                    form[a, a] += 2
                else:
                    form[a, b] += 1
                    form[b, a] += 1
            a, b = 9+i, 9+j
            if a == b:
                form[a, a] += 2
            else:
                form[a, b] += 1
                form[b, a] += 1
            if i == j:
                form[12, 12] = -2
            forms.append(form)
    return np.array(forms)


CONSTRAINT_FORMS = _constraint_forms()
CONSTRAINT_FORMS.setflags(write=False)


def _positive_definite(matrix):
    """Exact symmetric Schur test. The supplied lower triangle is copied."""
    lower = [[Fraction(value) for value in row[:i+1]] for i, row in enumerate(matrix)]
    for k, row in enumerate(lower):
        pivot = row[k]
        if pivot <= 0:
            return False
        for i in range(k+1, len(lower)):
            factor = lower[i][k]/pivot
            for j in range(k+1, i+1):
                lower[i][j] -= factor*lower[j][k]
    return True


def _certificate_matrix(gram, half_threshold, numerators, bits):
    if (len(gram) != 9 or any(len(row) != 9 for row in gram)
            or len(numerators) != COEFFICIENTS or any(type(x) is not int for x in numerators)
            or type(bits) is not int or bits not in MULTIPLIER_BITS
            or type(half_threshold) not in (int, Fraction) or half_threshold < 0
            or any(type(value) not in (int, Fraction) for row in gram for value in row)
            or any(gram[i][j] != gram[j][i] for i in range(9) for j in range(i))):
        raise ValueError("Malformed exact certificate")
    denominator = 1 << bits
    matrix = [[Fraction(0) for _ in range(DIM)] for _ in range(DIM)]
    for i in range(9):
        for j in range(9):
            matrix[i][j] = Fraction(gram[i][j])-(half_threshold if i == j else 0)
    for numerator, form in zip(numerators, CONSTRAINT_FORMS, strict=True):
        multiplier = Fraction(numerator, denominator)
        if not multiplier:
            continue
        for i in range(DIM):
            for j in range(DIM):
                matrix[i][j] += multiplier*int(form[i, j])
    return matrix


def check_certificate(gram, half_threshold, numerators, bits):
    """Accept only an exact strict dual certificate; no numerical margin is trusted."""
    return _positive_definite(_certificate_matrix(gram, half_threshold, numerators, bits))


def propose(gram, half_threshold):
    """Try a finite exchange LP; only exact rational positivity can return a proof."""
    from scipy.optimize import linprog

    g = np.array([[float(gram[i][j]) for j in range(9)] for i in range(9)])
    shift = float(half_threshold)
    base = np.zeros((DIM, DIM), dtype=np.float64)
    base[:9, :9] = g-np.eye(9)*shift
    normalizer = max(float(np.max(np.abs(base))), 1e-12)
    base /= normalizer
    forms = CONSTRAINT_FORMS.astype(np.float64)
    rows, bounds = [], []
    for i in range(DIM):
        v = np.eye(DIM)[i]
        rows.append(np.r_[-np.einsum("i,kij,j->k", v, forms, v), 1.])
        bounds.append(float(v@base@v))
    objective = np.r_[np.zeros(COEFFICIENTS), -1.]
    bounds_x = [(-MULTIPLIER_LIMIT, MULTIPLIER_LIMIT)]*COEFFICIENTS+[(None, None)]
    start = time.monotonic()
    for step in range(1, LP_STEPS+1):
        remaining = LP_SECONDS*LP_STEPS-(time.monotonic()-start)
        if remaining <= 0:
            return {"certificate": None, "status": "proposal_time_cap", "lp_iterations": step-1}
        result = linprog(objective, A_ub=rows, b_ub=bounds, bounds=bounds_x,
                         method="highs-ds", options={"time_limit": min(LP_SECONDS, remaining),
                         "primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9})
        if result.status == 2:
            return {"certificate": None, "status": "exchange_lp_infeasible", "lp_iterations": step}
        if not result.success or not np.isfinite(result.x).all():
            return {"certificate": None, "status": f"exchange_lp_status_{result.status}", "lp_iterations": step}
        if result.x[-1] <= 1e-9:
            return {"certificate": None, "status": "no_numerical_margin", "lp_iterations": step}
        matrix = base+np.einsum("k,kij->ij", result.x[:-1], forms)
        eigenvalues, vectors = np.linalg.eigh((matrix+matrix.T)/2)
        if eigenvalues[0] > MIN_NUMERIC_EIGENVALUE:
            for bits in MULTIPLIER_BITS:
                nums = [round(value*normalizer*(1 << bits)) for value in result.x[:-1]]
                try:
                    exact = check_certificate(gram, half_threshold, nums, bits)
                except (ArithmeticError, ValueError):
                    exact = False
                if exact:
                    return {"certificate": {"multiplier_bits": bits, "multiplier_numerators": nums},
                            "status": "exact_pd", "lp_iterations": step,
                            "proposal_min_eigenvalue_normalized": float(eigenvalues[0])}
            return {"certificate": None, "status": "rounded_proposal_not_pd", "lp_iterations": step,
                    "proposal_min_eigenvalue_normalized": float(eigenvalues[0])}
        weakest = np.argsort(eigenvalues)[:4]
        for index in weakest:
            v = vectors[:, index]
            rows.append(np.r_[-np.einsum("i,kij,j->k", v, forms, v), 1.])
            bounds.append(float(v@base@v))
    return {"certificate": None, "status": "exchange_cut_cap", "lp_iterations": LP_STEPS}
