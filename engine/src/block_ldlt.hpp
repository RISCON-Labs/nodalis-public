#pragma once

#include <Eigen/OrderingMethods>
#include <Eigen/SparseCore>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

namespace nodalis {

struct alignas(32) Mat4 {
    double m[16];  // row-major 4x4

    inline void zero() { std::memset(m, 0, sizeof(m)); }
    inline double &operator()(int r, int c) { return m[r * 4 + c]; }
    inline double operator()(int r, int c) const { return m[r * 4 + c]; }
};

struct alignas(32) Vec4 {
    double v[4];
    inline void zero() { v[0] = v[1] = v[2] = v[3] = 0.0; }
};

// C = A * B
inline Mat4 mat4_mul(const Mat4 &A, const Mat4 &B) {
    Mat4 C;
    for (int i = 0; i < 4; ++i) {
        const double a0 = A.m[i * 4 + 0];
        const double a1 = A.m[i * 4 + 1];
        const double a2 = A.m[i * 4 + 2];
        const double a3 = A.m[i * 4 + 3];
        for (int j = 0; j < 4; ++j) {
            C.m[i * 4 + j] = a0 * B.m[0 + j] + a1 * B.m[4 + j] + a2 * B.m[8 + j] + a3 * B.m[12 + j];
        }
    }
    return C;
}

// C -= A * B^T
inline void mat4_sub_mul_t(Mat4 &C, const Mat4 &A, const Mat4 &B) {
    for (int i = 0; i < 4; ++i) {
        const double a0 = A.m[i * 4 + 0];
        const double a1 = A.m[i * 4 + 1];
        const double a2 = A.m[i * 4 + 2];
        const double a3 = A.m[i * 4 + 3];
        for (int j = 0; j < 4; ++j) {
            C.m[i * 4 + j] -= a0 * B.m[j * 4 + 0] + a1 * B.m[j * 4 + 1] +
                              a2 * B.m[j * 4 + 2] + a3 * B.m[j * 4 + 3];
        }
    }
}

// y += A * x
inline void mat4_add_mv(double *y, const Mat4 &A, const double *x) {
    const double x0 = x[0], x1 = x[1], x2 = x[2], x3 = x[3];
    y[0] += A.m[0] * x0 + A.m[1] * x1 + A.m[2] * x2 + A.m[3] * x3;
    y[1] += A.m[4] * x0 + A.m[5] * x1 + A.m[6] * x2 + A.m[7] * x3;
    y[2] += A.m[8] * x0 + A.m[9] * x1 + A.m[10] * x2 + A.m[11] * x3;
    y[3] += A.m[12] * x0 + A.m[13] * x1 + A.m[14] * x2 + A.m[15] * x3;
}

// y -= A * x
inline void mat4_sub_mv(double *y, const Mat4 &A, const double *x) {
    const double x0 = x[0], x1 = x[1], x2 = x[2], x3 = x[3];
    y[0] -= A.m[0] * x0 + A.m[1] * x1 + A.m[2] * x2 + A.m[3] * x3;
    y[1] -= A.m[4] * x0 + A.m[5] * x1 + A.m[6] * x2 + A.m[7] * x3;
    y[2] -= A.m[8] * x0 + A.m[9] * x1 + A.m[10] * x2 + A.m[11] * x3;
    y[3] -= A.m[12] * x0 + A.m[13] * x1 + A.m[14] * x2 + A.m[15] * x3;
}

// y += A^T * x
inline void mat4_add_mtv(double *y, const Mat4 &A, const double *x) {
    const double x0 = x[0], x1 = x[1], x2 = x[2], x3 = x[3];
    y[0] += A.m[0] * x0 + A.m[4] * x1 + A.m[8] * x2 + A.m[12] * x3;
    y[1] += A.m[1] * x0 + A.m[5] * x1 + A.m[9] * x2 + A.m[13] * x3;
    y[2] += A.m[2] * x0 + A.m[6] * x1 + A.m[10] * x2 + A.m[14] * x3;
    y[3] += A.m[3] * x0 + A.m[7] * x1 + A.m[11] * x2 + A.m[15] * x3;
}

// y -= A^T * x
inline void mat4_sub_mtv(double *y, const Mat4 &A, const double *x) {
    const double x0 = x[0], x1 = x[1], x2 = x[2], x3 = x[3];
    y[0] -= A.m[0] * x0 + A.m[4] * x1 + A.m[8] * x2 + A.m[12] * x3;
    y[1] -= A.m[1] * x0 + A.m[5] * x1 + A.m[9] * x2 + A.m[13] * x3;
    y[2] -= A.m[2] * x0 + A.m[6] * x1 + A.m[10] * x2 + A.m[14] * x3;
    y[3] -= A.m[3] * x0 + A.m[7] * x1 + A.m[11] * x2 + A.m[15] * x3;
}

// Exact symmetric 4x4 cyclic Jacobi eigendecomposition with symmetric Ruiz equilibration:
// D_tilde = S * A * S = Q * diag(ev) * Q^T  (exact same inertia as A by Sylvester's law!).
// Computes exact inertia (n_pos, n_neg) and exact inverse A_inv = S * Q * diag(1/ev) * Q^T * S.
inline bool sym4_eig_inv(const Mat4 &A_in, double piv_tol,
                         int &n_pos, int &n_neg, double &min_abs_ev, Mat4 &A_inv) {
    double a[4][4];
    double q[4][4];
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            double v = 0.5 * (A_in.m[i * 4 + j] + A_in.m[j * 4 + i]);
            if (!std::isfinite(v)) return false;
            a[i][j] = v;
            q[i][j] = (i == j) ? 1.0 : 0.0;
        }
    }

    // 3-sweep symmetric diagonal Ruiz equilibration S * A * S (preserves inertia exactly!)
    double sc[4] = { 1.0, 1.0, 1.0, 1.0 };
    for (int sw = 0; sw < 3; ++sw) {
        for (int i = 0; i < 4; ++i) {
            double rm = 0.0;
            for (int j = 0; j < 4; ++j) rm = std::max(rm, std::abs(a[i][j]));
            if (rm == 0.0) {
                n_pos = 0; n_neg = 0; min_abs_ev = 0.0;
                return false;
            }
            double s = 1.0 / std::sqrt(rm);
            sc[i] *= s;
            for (int j = 0; j < 4; ++j) {
                a[i][j] *= s;
                a[j][i] *= s;
            }
        }
    }

    // Cyclic Jacobi sweeps on equilibrated O(1) symmetric 4x4 matrix
    for (int sweep = 0; sweep < 15; ++sweep) {
        double off = std::abs(a[0][1]) + std::abs(a[0][2]) + std::abs(a[0][3]) +
                     std::abs(a[1][2]) + std::abs(a[1][3]) + std::abs(a[2][3]);
        if (off < 1e-15) break;
        for (int p = 0; p < 3; ++p) {
            for (int r = p + 1; r < 4; ++r) {
                double apr = a[p][r];
                if (std::abs(apr) < 1e-16) continue;
                double tau = (a[r][r] - a[p][p]) / (2.0 * apr);
                double t = (tau >= 0.0) ? (1.0 / (tau + std::hypot(1.0, tau)))
                                        : (-1.0 / (-tau + std::hypot(1.0, tau)));
                double c = 1.0 / std::hypot(1.0, t);
                double s = t * c;
                double app = a[p][p];
                double arr = a[r][r];
                a[p][p] = app - t * apr;
                a[r][r] = arr + t * apr;
                a[p][r] = a[r][p] = 0.0;
                for (int k = 0; k < 4; ++k) {
                    if (k != p && k != r) {
                        double akp = a[k][p];
                        double akr = a[k][r];
                        a[k][p] = a[p][k] = c * akp - s * akr;
                        a[k][r] = a[r][k] = s * akp + c * akr;
                    }
                    double qkp = q[k][p];
                    double qkr = q[k][r];
                    q[k][p] = c * qkp - s * qkr;
                    q[k][r] = s * qkp + c * qkr;
                }
            }
        }
    }

    double ev[4];
    n_pos = 0;
    n_neg = 0;
    min_abs_ev = 1e300;
    for (int i = 0; i < 4; ++i) {
        ev[i] = a[i][i];
        if (!std::isfinite(ev[i])) return false;
        double aev = std::abs(ev[i]);
        if (aev < min_abs_ev) min_abs_ev = aev;
        if (ev[i] > piv_tol) ++n_pos;
        else if (ev[i] < -piv_tol) ++n_neg;
    }
    if (n_pos + n_neg != 4) return false;

    double inv_ev[4] = { 1.0 / ev[0], 1.0 / ev[1], 1.0 / ev[2], 1.0 / ev[3] };
    for (int i = 0; i < 4; ++i) {
        for (int j = i; j < 4; ++j) {
            double s = q[i][0] * inv_ev[0] * q[j][0] +
                       q[i][1] * inv_ev[1] * q[j][1] +
                       q[i][2] * inv_ev[2] * q[j][2] +
                       q[i][3] * inv_ev[3] * q[j][3];
            double v = sc[i] * s * sc[j];
            A_inv.m[i * 4 + j] = v;
            A_inv.m[j * 4 + i] = v;
        }
    }
    return true;
}

struct FactorResult {
    bool ok = false;
    int n_pos = 0;
    int n_neg = 0;
    int n_zero = 0;
    double min_abs_pivot = 0.0;
};

// Symbolic-Once, Factor-Many 4x4 Block Sparse Symmetric Indefinite LDL^T Solver
class BlockLDLT4 {
public:
    int n = 0;                          // number of 4x4 block nodes (= nb)
    std::vector<int> perm;              // perm[new_id] = old_id
    std::vector<int> inv_perm;          // inv_perm[old_id] = new_id

    // Original lower-triangular A blocks in permuted ordering
    // (stored in CSR/CSC per column j: row > j)
    std::vector<int> A_col_ptr;
    std::vector<int> A_row_idx;
    std::vector<int> A_to_L_slot;       // maps each A_lower slot directly to L_val slot
    std::vector<Mat4> A_diag;
    std::vector<Mat4> A_lower;

    // L factor strictly lower-triangular CSC in permuted ordering
    std::vector<int> parent;
    std::vector<int> L_col_ptr;
    std::vector<int> L_row_idx;
    std::vector<Mat4> L_val;
    std::vector<Mat4> D_val;
    std::vector<Mat4> D_inv;

    // Reusable numeric workspaces (zero alloc per iteration)
    std::vector<Mat4> W;
    std::vector<int> head;
    std::vector<int> next_col;
    std::vector<int> col_ptr_cur;
    std::vector<double> p_rhs;
    std::vector<double> p_sol;
    std::vector<double> p_res;
    std::vector<double> p_corr;

    // Build AMD ordering + symbolic elimination tree + L sparsity pattern ONCE
    void analyze(int num_nodes,
                 const std::vector<std::pair<int, int>> &undirected_edges,
                 const std::vector<uint8_t> &put_last) {
        n = num_nodes;
        perm.assign(n, 0);
        inv_perm.assign(n, 0);

        // Separate normal nodes and put_last nodes (e.g., ref buses & fixed-V buses)
        std::vector<int> free_nodes, last_nodes;
        free_nodes.reserve(n);
        for (int i = 0; i < n; ++i) {
            if (i < static_cast<int>(put_last.size()) && put_last[i]) last_nodes.push_back(i);
            else free_nodes.push_back(i);
        }

        if (!free_nodes.empty()) {
            const int nf = static_cast<int>(free_nodes.size());
            std::vector<int> old_to_f(n, -1);
            for (int k = 0; k < nf; ++k) old_to_f[free_nodes[k]] = k;

            std::vector<Eigen::Triplet<double>> trips;
            trips.reserve(undirected_edges.size() * 2 + nf);
            for (int k = 0; k < nf; ++k) trips.emplace_back(k, k, 1.0);
            for (const auto &e : undirected_edges) {
                int fu = old_to_f[e.first];
                int fv = old_to_f[e.second];
                if (fu >= 0 && fv >= 0 && fu != fv) {
                    trips.emplace_back(fu, fv, 1.0);
                    trips.emplace_back(fv, fu, 1.0);
                }
            }
            Eigen::SparseMatrix<double> adj(nf, nf);
            adj.setFromTriplets(trips.begin(), trips.end());
            adj.makeCompressed();

            Eigen::AMDOrdering<int> amd;
            Eigen::PermutationMatrix<Eigen::Dynamic, Eigen::Dynamic, int> pmat;
            amd(adj, pmat);
            const auto &idx = pmat.indices();
            // Eigen AMD: pmat * A * pmat^T => perm[new] = old is idx[new]
            for (int k = 0; k < nf; ++k) {
                perm[k] = free_nodes[idx[k]];
            }
            for (size_t k = 0; k < last_nodes.size(); ++k) {
                perm[nf + static_cast<int>(k)] = last_nodes[k];
            }
        } else {
            for (int i = 0; i < n; ++i) perm[i] = i;
        }
        for (int i = 0; i < n; ++i) inv_perm[perm[i]] = i;

        // Build deduplicated upper adjacency (col q -> rows p < q) and lower A CSC (col p -> rows q > p)
        std::vector<std::vector<int>> upper_cols(n);
        std::vector<std::vector<int>> lower_cols(n);
        for (const auto &e : undirected_edges) {
            if (e.first == e.second) continue;
            int a = inv_perm[e.first];
            int b = inv_perm[e.second];
            int lo = std::min(a, b);
            int hi = std::max(a, b);
            upper_cols[hi].push_back(lo);
            lower_cols[lo].push_back(hi);
        }
        for (int j = 0; j < n; ++j) {
            auto &u = upper_cols[j];
            std::sort(u.begin(), u.end());
            u.erase(std::unique(u.begin(), u.end()), u.end());
            auto &l = lower_cols[j];
            std::sort(l.begin(), l.end());
            l.erase(std::unique(l.begin(), l.end()), l.end());
        }

        // Elimination tree (CSparse etree)
        parent.assign(n, -1);
        std::vector<int> ancestor(n, -1);
        for (int k = 0; k < n; ++k) {
            for (int i : upper_cols[k]) {
                int r = i;
                while (r != -1 && r < k) {
                    int next = ancestor[r];
                    ancestor[r] = k;
                    if (next == -1) {
                        parent[r] = k;
                        break;
                    }
                    r = next;
                }
            }
        }

        // Compute exact L pattern by up-looking row-by-row reach (Tim Davis LDL symbolic)
        std::vector<std::vector<int>> L_cols(n);
        std::vector<int> flag(n, -1);
        for (int k = 0; k < n; ++k) {
            flag[k] = k;
            for (int i : upper_cols[k]) {
                int cur = i;
                while (cur != -1 && flag[cur] != k) {
                    flag[cur] = k;
                    L_cols[cur].push_back(k);
                    cur = parent[cur];
                }
            }
        }

        // Pack L CSC (each L_cols[j] is already sorted in ascending order since k increases 0..n-1!)
        L_col_ptr.assign(n + 1, 0);
        for (int j = 0; j < n; ++j) {
            L_col_ptr[j + 1] = L_col_ptr[j] + static_cast<int>(L_cols[j].size());
        }
        const int nnz_L = L_col_ptr[n];
        L_row_idx.resize(nnz_L);
        for (int j = 0; j < n; ++j) {
            std::memcpy(L_row_idx.data() + L_col_ptr[j], L_cols[j].data(), L_cols[j].size() * sizeof(int));
        }

        // Pack A_lower CSC and precompute A_to_L_slot
        A_col_ptr.assign(n + 1, 0);
        for (int j = 0; j < n; ++j) {
            A_col_ptr[j + 1] = A_col_ptr[j] + static_cast<int>(lower_cols[j].size());
        }
        const int nnz_A = A_col_ptr[n];
        A_row_idx.resize(nnz_A);
        A_to_L_slot.resize(nnz_A);
        for (int j = 0; j < n; ++j) {
            int lp = L_col_ptr[j];
            for (size_t k = 0; k < lower_cols[j].size(); ++k) {
                int r = lower_cols[j][k];
                int ap = A_col_ptr[j] + static_cast<int>(k);
                A_row_idx[ap] = r;
                while (L_row_idx[lp] < r) ++lp;
                A_to_L_slot[ap] = lp;
            }
        }

        // Pre-allocate numeric storage & workspaces
        A_diag.resize(n);
        A_lower.resize(nnz_A);
        L_val.resize(nnz_L);
        D_val.resize(n);
        D_inv.resize(n);
        W.resize(n);
        head.resize(n);
        next_col.resize(n);
        col_ptr_cur.resize(n);
        p_rhs.resize(4 * n);
        p_sol.resize(4 * n);
        p_res.resize(4 * n);
        p_corr.resize(4 * n);
    }

    // Find flat slot in A_lower for undirected edge (old_u, old_v), returning (slot, transposed_flag)
    // If transposed_flag == false, stored block is A(row=inv_u, col=inv_v) with inv_u > inv_v.
    // If transposed_flag == true, inv_u < inv_v so block is A(row=inv_v, col=inv_u) = block(u,v)^T.
    std::pair<int, bool> find_edge_slot(int old_u, int old_v) const {
        int pu = inv_perm[old_u];
        int pv = inv_perm[old_v];
        bool trans = false;
        int row = pu, col = pv;
        if (row < col) {
            std::swap(row, col);
            trans = true;
        }
        const int beg = A_col_ptr[col];
        const int end = A_col_ptr[col + 1];
        const auto it = std::lower_bound(A_row_idx.begin() + beg, A_row_idx.begin() + end, row);
        return { static_cast<int>(it - A_row_idx.begin()), trans };
    }

    void zero_matrix() {
        for (int i = 0; i < n; ++i) A_diag[i].zero();
        for (size_t i = 0; i < A_lower.size(); ++i) A_lower[i].zero();
    }

    FactorResult factor(double piv_tol = 1e-13) {
        FactorResult res;
        res.min_abs_pivot = 1e300;
        std::fill(head.begin(), head.end(), -1);

        for (int j = 0; j < n; ++j) {
            // Initialize column j workspace W
            W[j] = A_diag[j];
            for (int p = L_col_ptr[j]; p < L_col_ptr[j + 1]; ++p) {
                W[L_row_idx[p]].zero();
            }
            for (int ap = A_col_ptr[j]; ap < A_col_ptr[j + 1]; ++ap) {
                W[A_row_idx[ap]] = A_lower[ap];
            }

            // Left-looking updates from all k < j with L(j, k) != 0
            int k = head[j];
            while (k != -1) {
                const int k_next = next_col[k];
                const int p_jk = col_ptr_cur[k];
                const Mat4 &L_jk = L_val[p_jk];
                const Mat4 T = mat4_mul(L_jk, D_val[k]);

                // Diagonal block update: W[j] -= T * L_jk^T
                mat4_sub_mul_t(W[j], T, L_jk);

                // Strictly lower entries in col k
                const int p_end = L_col_ptr[k + 1];
                for (int p = p_jk + 1; p < p_end; ++p) {
                    mat4_sub_mul_t(W[L_row_idx[p]], L_val[p], T);
                }

                // Advance column k pointer into next row list
                const int p_next = p_jk + 1;
                if (p_next < p_end) {
                    col_ptr_cur[k] = p_next;
                    const int next_row = L_row_idx[p_next];
                    next_col[k] = head[next_row];
                    head[next_row] = k;
                }
                k = k_next;
            }

            // Symmetrize D_j and compute exact 4x4 eigendecomposition + inverse
            Mat4 &Dj = D_val[j];
            for (int r = 0; r < 4; ++r) {
                for (int c = r; c < 4; ++c) {
                    double v = 0.5 * (W[j](r, c) + W[j](c, r));
                    Dj(r, c) = v;
                    Dj(c, r) = v;
                }
            }
            int np = 0, nn = 0;
            double minev = 0.0;
            if (!sym4_eig_inv(Dj, piv_tol, np, nn, minev, D_inv[j])) {
                res.ok = false;
                res.n_zero += 4 - np - nn;
                res.min_abs_pivot = std::min(res.min_abs_pivot, minev);
                return res;
            }
            res.n_pos += np;
            res.n_neg += nn;
            if (minev < res.min_abs_pivot) res.min_abs_pivot = minev;

            // Scale off-diagonal column j of L: L_ij = W[i] * D_j^{-1}
            const Mat4 &Dinv_j = D_inv[j];
            for (int p = L_col_ptr[j]; p < L_col_ptr[j + 1]; ++p) {
                L_val[p] = mat4_mul(W[L_row_idx[p]], Dinv_j);
            }

            // Register column j into linked list of its first off-diagonal row
            if (L_col_ptr[j] < L_col_ptr[j + 1]) {
                col_ptr_cur[j] = L_col_ptr[j];
                const int first_row = L_row_idx[L_col_ptr[j]];
                next_col[j] = head[first_row];
                head[first_row] = j;
            }
        }

        res.ok = true;
        return res;
    }

    // Solve L D L^T y = b in permuted coordinates (in-place on y)
    void solve_permuted_inplace(double *y) const {
        // Forward: L z = b
        for (int j = 0; j < n; ++j) {
            const double *yj = y + 4 * j;
            for (int p = L_col_ptr[j]; p < L_col_ptr[j + 1]; ++p) {
                mat4_sub_mv(y + 4 * L_row_idx[p], L_val[p], yj);
            }
        }
        // Diagonal: D w = z
        for (int j = 0; j < n; ++j) {
            double *yj = y + 4 * j;
            double tmp[4] = { 0.0, 0.0, 0.0, 0.0 };
            mat4_add_mv(tmp, D_inv[j], yj);
            yj[0] = tmp[0]; yj[1] = tmp[1]; yj[2] = tmp[2]; yj[3] = tmp[3];
        }
        // Backward: L^T y = w
        for (int j = n - 1; j >= 0; --j) {
            double *yj = y + 4 * j;
            for (int p = L_col_ptr[j]; p < L_col_ptr[j + 1]; ++p) {
                mat4_sub_mtv(yj, L_val[p], y + 4 * L_row_idx[p]);
            }
        }
    }

    // Compute y = A * x in permuted coordinates
    void spmv_permuted(const double *x, double *y) const {
        std::memset(y, 0, static_cast<size_t>(4 * n) * sizeof(double));
        for (int j = 0; j < n; ++j) {
            const double *xj = x + 4 * j;
            double *yj = y + 4 * j;
            mat4_add_mv(yj, A_diag[j], xj);
            for (int ap = A_col_ptr[j]; ap < A_col_ptr[j + 1]; ++ap) {
                const int i = A_row_idx[ap];
                mat4_add_mv(y + 4 * i, A_lower[ap], xj);
                mat4_add_mtv(yj, A_lower[ap], x + 4 * i);
            }
        }
    }

    // y = A * x in ORIGINAL bus ordering (A = the currently assembled matrix).
    void multiply(const double *x_orig, double *y_orig) {
        for (int j = 0; j < n; ++j) {
            std::memcpy(p_corr.data() + 4 * j, x_orig + 4 * perm[j], 4 * sizeof(double));
        }
        spmv_permuted(p_corr.data(), p_res.data());
        for (int j = 0; j < n; ++j) {
            std::memcpy(y_orig + 4 * perm[j], p_res.data() + 4 * j, 4 * sizeof(double));
        }
    }

    // Full solve in original bus ordering with 1 step of iterative refinement
    void solve(const double *rhs_orig, double *sol_orig, int refine_steps = 1) {
        for (int j = 0; j < n; ++j) {
            const int old_j = perm[j];
            std::memcpy(p_rhs.data() + 4 * j, rhs_orig + 4 * old_j, 4 * sizeof(double));
        }
        std::memcpy(p_sol.data(), p_rhs.data(), static_cast<size_t>(4 * n) * sizeof(double));
        solve_permuted_inplace(p_sol.data());

        for (int ref = 0; ref < refine_steps; ++ref) {
            spmv_permuted(p_sol.data(), p_res.data());
            double max_r = 0.0, max_b = 1.0;
            for (int i = 0; i < 4 * n; ++i) {
                double r = p_rhs[i] - p_res[i];
                p_corr[i] = r;
                max_r = std::max(max_r, std::abs(r));
                max_b = std::max(max_b, std::abs(p_rhs[i]));
            }
            if (max_r <= 1e-13 * max_b) break;
            solve_permuted_inplace(p_corr.data());
            for (int i = 0; i < 4 * n; ++i) p_sol[i] += p_corr[i];
        }

        for (int j = 0; j < n; ++j) {
            const int old_j = perm[j];
            std::memcpy(sol_orig + 4 * old_j, p_sol.data() + 4 * j, 4 * sizeof(double));
        }
    }
};

}  // namespace nodalis
