"""Independent checks for sensitivity layout and finite-difference semantics (GC.2.1)."""
import math
import unittest

DIM = 64
LAYERS = 5


def pair_index(L: int, M: int) -> int:
    idx = 0
    for a in range(LAYERS):
        for b in range(a + 1, LAYERS):
            if a == L and b == M:
                return idx
            idx += 1
    return -1


def sens_at(data: list[float], L: int, M: int, i: int, j: int) -> float:
    p = pair_index(L, M)
    if p < 0:
        return 0.0
    return data[p * DIM * DIM + i * DIM + j]


def central_fd(f_plus, f_minus, h: float) -> float:
    return (f_plus - f_minus) / (2.0 * h)


class LinearChainModel:
    """x_{l+1,j} = sum_i W[l,i,j] * x_{l,i}; analytical d x_{M,j}/d x_{L,i} for adjacent steps."""

    def __init__(self, weights: list[list[list[float]]]):
        self.weights = weights
        self.n_layers = len(weights) + 1
        self.dim = len(weights[0])

    def propagate(self, x_at_L: list[float], L: int, M: int) -> list[float]:
        """State after layer L is x_at_L; return state after layer M (M > L)."""
        state = list(x_at_L)
        for l in range(L, M):
            W = self.weights[l]
            nxt = [0.0] * self.dim
            for j in range(self.dim):
                s = 0.0
                for i in range(self.dim):
                    s += W[i][j] * state[i]
                nxt[j] = s
            state = nxt
        return state

    def _weight_jacobian(self, W: list[list[float]]) -> list[list[float]]:
        # out_j = sum_i W[i][j] * in_i  => d out_j / d in_i = W[i][j]
        return [[W[i][j] for i in range(self.dim)] for j in range(self.dim)]

    @staticmethod
    def _matmul(A: list[list[float]], B: list[list[float]]) -> list[list[float]]:
        n = len(A)
        out = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(n):
                s = 0.0
                for k in range(n):
                    s += A[i][k] * B[k][j]
                out[i][j] = s
        return out

    def analytical(self, L: int, M: int, i: int, j: int) -> float:
        if M <= L:
            return 0.0
        acc = [[1.0 if a == b else 0.0 for b in range(self.dim)] for a in range(self.dim)]
        for l in range(L, M):
            acc = self._matmul(self._weight_jacobian(self.weights[l]), acc)
        return acc[j][i]

    def fd_matrix(self, blocks: list[list[float]], h: float = 0.002) -> list[float]:
        out = [0.0] * (10 * DIM * DIM)
        for L in range(self.n_layers - 1):
            for i in range(self.dim):
                xp = list(blocks[L])
                xm = list(blocks[L])
                xp[i] += h
                xm[i] -= h
                for M in range(L + 1, self.n_layers):
                    yp = self.propagate(xp, L, M)
                    ym = self.propagate(xm, L, M)
                    off = pair_index(L, M) * DIM * DIM
                    for j in range(self.dim):
                        out[off + i * DIM + j] = central_fd(yp[j], ym[j], h)
        return out


class TestSensitivity(unittest.TestCase):
    def test_pair_index_roundtrip(self):
        pairs = [(0, 1), (0, 4), (2, 4), (3, 4)]
        for L, M in pairs:
            p = pair_index(L, M)
            self.assertGreaterEqual(p, 0)
            self.assertLess(p, 10)

    def test_delta_sign(self):
        a = 0.01
        b = -0.02
        self.assertAlmostEqual(b - a, -0.03)

    def test_analytical_vs_fd_small(self):
        rng_seed = 3
        dim = 4
        weights = []
        for l in range(4):
            W = [[0.0] * dim for _ in range(dim)]
            for i in range(dim):
                for j in range(dim):
                    W[i][j] = math.sin((l + 1) * (i + 2) * (j + 3) + rng_seed) * 0.1
            weights.append(W)
        model = LinearChainModel(weights)
        blocks = [[math.cos(i + k) * 0.05 for i in range(dim)] for k in range(5)]
        h_vals = [0.002, 0.0015, 0.001, 0.0005]
        for h in h_vals:
            fd = model.fd_matrix(blocks, h)
            for L in range(4):
                for M in range(L + 1, 5):
                    for i in range(dim):
                        for j in range(dim):
                            ana = model.analytical(L, M, i, j)
                            est = sens_at(fd, L, M, i, j)
                            tol = 5e-3 + abs(ana) * 1e-2
                            self.assertLessEqual(
                                abs(est - ana),
                                tol,
                                f"L{L} M{M} i{i} j{j} h={h}",
                            )

    def test_no_nan_finite_fd(self):
        weights = [
            [[0.25, 0], [0, 0.25]],
            [[0.5, 0.1], [0.2, 0.5]],
            [[1.0, 0.0], [0.0, 1.0]],
            [[0.8, 0.2], [0.1, 0.9]],
        ]
        model = LinearChainModel(weights)
        blocks = [[1.0, -0.5] for _ in range(5)]
        fd = model.fd_matrix(blocks, 0.002)
        for v in fd:
            self.assertTrue(math.isfinite(v))


if __name__ == "__main__":
    unittest.main()