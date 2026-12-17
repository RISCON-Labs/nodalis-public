// Nodalis AC-OPF v3 — Compiled C++17 Sparse Polar Primal-Dual Interior-Point Engine
// Zero case-name / topology hardcoding. Exact analytical sparse derivatives +
// symbolic-once 4x4 block-sparse AMD LDL^T with exact Sylvester inertia control.
//
// v3 changes against v2 (see CHANGES.diff / ROOT_CAUSE.ko.md):
//  1. Partial condensation of the active-inequality border: a border inequality keeps a
//     curvature-capped part of its barrier term inside K_bus and only the remainder is carried
//     by the Woodbury border. v2 dropped the whole barrier term from K_bus, so its inertia
//     test demanded positive curvature in directions that the active constraints already
//     block and answered with large primal regularization.
//  2. Iterative refinement of the full bordered KKT solve with an inexact-Newton stopping
//     test in the natural residual units.
//  3. Second-order correction in the monotone / filter line search.
//  4. Attempt order: the monotone filter strategy runs first, from two voltage starts; two
//     adaptive Mehrotra attempts are kept as fallbacks. Four attempts, caps 250/250/200/180,
//     total 880 iterations = the v2 total (v2: 200/180/250/250).

#include "block_ldlt.hpp"
#include "matpower_io.hpp"

#include <Eigen/Cholesky>
#include <Eigen/Dense>
#include <Eigen/SparseCholesky>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace nodalis {

static double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

enum IneqType : uint8_t {
    IN_SF = 0,
    IN_ST = 1,
    IN_ANGMAX = 2,
    IN_ANGMIN = 3
};

struct UniqueEdge {
    int u = 0;  // u < v
    int v = 0;
    int slot = -1;
    bool trans = false;  // whether (u,v) is stored transposed in A_lower
    bool has_angmin = false;
    bool has_angmax = false;
    double angmin_rad = -kPi;
    double angmax_rad = kPi;
};

struct IneqMeta {
    IneqType type = IN_SF;
    int idx = 0;        // branch idx for IN_SF/IN_ST, edge idx for IN_ANG*
    double param = 0.0; // inv_smax2 for thermal, angmax/angmin for angle
};

struct PhysCheck {
    double obj_cost = 0.0;
    double max_p_bal = 0.0;
    double max_q_bal = 0.0;
    double max_vm_viol = 0.0;
    double max_pg_viol = 0.0;
    double max_qg_viol = 0.0;
    double max_th_viol_pu = 0.0;
    double max_ang_viol_rad = 0.0;
    double max_overall = 0.0;
    bool ok_1e7 = false;
};

struct SolveResult {
    bool converged = false;
    std::string status = "FAILED";
    std::string code = "NODALIS-NOT-RUN";
    int iterations = 0;
    int attempts = 0;
    int nnz_L_blocks = 0;
    double parse_ms = 0.0;
    double symbolic_ms = 0.0;
    double solve_ms = 0.0;
    double total_ms = 0.0;
    double obj_cost = 0.0;
    double max_eq = 0.0;
    double max_ineq = 0.0;
    double rel_dual = 0.0;
    double mu = 0.0;
    PhysCheck phys;
    std::vector<double> vm;
    std::vector<double> va;
    std::vector<double> pg;
    std::vector<double> qg;
};

struct OpfProblem {
    const Grid *grid = nullptr;
    int nb = 0;
    int ng = 0;
    int nl = 0;
    int ne = 0;
    int nh = 0;
    double f_scale = 1.0;
    double fixed_cost = 0.0;

    std::vector<uint8_t> theta_fixed;
    std::vector<uint8_t> vm_fixed;
    std::vector<uint8_t> pg_fixed;
    std::vector<uint8_t> qg_fixed;
    std::vector<double> pd_eff;
    std::vector<double> qd_eff;

    // Bus -> free generator index lists
    std::vector<std::vector<int>> bus_free_pg;
    std::vector<std::vector<int>> bus_free_qg;

    // Unique edges & branch -> edge map
    std::vector<UniqueEdge> edges;
    std::vector<int> br_edge;      // unique edge idx for branch l
    std::vector<uint8_t> br_rev;   // 1 if br.fbus > br.tbus

    std::vector<IneqMeta> ineqs;
    std::vector<int> br_in_sf;     // ineq idx for branch l from-end thermal (-1 if none)
    std::vector<int> br_in_st;     // ineq idx for branch l to-end thermal (-1 if none)
    std::vector<double> bus_reg_scale;  // local admittance-based primal reg scale (>= 1.0)

    BlockLDLT4 ldlt;

    // Workspaces for iterative refinement of the bordered KKT solve (size 4 * nb)
    std::vector<double> kkt_ky, kkt_res, kkt_dy, kkt_best;

    bool build(const Grid &g, std::string &err_code) {
        grid = &g;
        nb = static_cast<int>(g.buses.size());
        ng = static_cast<int>(g.gens.size());
        nl = static_cast<int>(g.branches.size());

        theta_fixed.assign(nb, 0);
        vm_fixed.assign(nb, 0);
        pg_fixed.assign(ng, 0);
        qg_fixed.assign(ng, 0);
        pd_eff.resize(nb);
        qd_eff.resize(nb);
        bus_free_pg.assign(nb, {});
        bus_free_qg.assign(nb, {});

        const double eps_fix = 1e-10;
        std::vector<uint8_t> put_last(nb, 0);
        for (int i = 0; i < nb; ++i) {
            pd_eff[i] = g.buses[i].pd_pu;
            qd_eff[i] = g.buses[i].qd_pu;
            if (g.buses[i].is_ref) {
                theta_fixed[i] = 1;
                put_last[i] = 1;
            }
            if (g.buses[i].vmax - g.buses[i].vmin <= eps_fix) {
                vm_fixed[i] = 1;
                put_last[i] = 1;
            }
        }

        fixed_cost = 0.0;
        double max_cgrad = 0.0;
        for (int k = 0; k < ng; ++k) {
            const Gen &gn = g.gens[k];
            if (gn.pmax_pu - gn.pmin_pu <= eps_fix) {
                pg_fixed[k] = 1;
                double p0 = gn.pmin_pu;
                pd_eff[gn.bus] -= p0;
                fixed_cost += gn.c2_pu * p0 * p0 + gn.c1_pu * p0 + gn.c0;
            } else {
                bus_free_pg[gn.bus].push_back(k);
                double pmid = 0.5 * (gn.pmin_pu + gn.pmax_pu);
                double gr = std::abs(2.0 * gn.c2_pu * pmid + gn.c1_pu);
                if (gr > max_cgrad) max_cgrad = gr;
                fixed_cost += gn.c0;
            }
            if (gn.qmax_pu - gn.qmin_pu <= eps_fix) {
                qg_fixed[k] = 1;
                qd_eff[gn.bus] -= gn.qmin_pu;
            } else {
                bus_free_qg[gn.bus].push_back(k);
            }
        }
        f_scale = (max_cgrad <= 1.0) ? 1.0 : (1.0 / max_cgrad);

        // Deduplicate parallel edges & merge angle difference bounds
        std::map<std::pair<int, int>, int> edge_map;
        br_edge.resize(nl);
        br_rev.resize(nl);
        edges.clear();
        for (int l = 0; l < nl; ++l) {
            const Branch &br = g.branches[l];
            int u = br.fbus, v = br.tbus;
            bool rev = false;
            if (u > v) {
                std::swap(u, v);
                rev = true;
            }
            auto key = std::make_pair(u, v);
            auto it = edge_map.find(key);
            int eid = -1;
            if (it == edge_map.end()) {
                eid = static_cast<int>(edges.size());
                edge_map[key] = eid;
                UniqueEdge ue;
                ue.u = u;
                ue.v = v;
                edges.push_back(ue);
            } else {
                eid = it->second;
            }
            br_edge[l] = eid;
            br_rev[l] = rev ? 1 : 0;

            // Merge angle bounds oriented as (theta_u - theta_v)
            UniqueEdge &ue = edges[eid];
            if (!rev) {
                if (br.has_angmin) {
                    ue.angmin_rad = ue.has_angmin ? std::max(ue.angmin_rad, br.angmin_rad) : br.angmin_rad;
                    ue.has_angmin = true;
                }
                if (br.has_angmax) {
                    ue.angmax_rad = ue.has_angmax ? std::min(ue.angmax_rad, br.angmax_rad) : br.angmax_rad;
                    ue.has_angmax = true;
                }
            } else {
                if (br.has_angmax) {
                    double lo = -br.angmax_rad;
                    ue.angmin_rad = ue.has_angmin ? std::max(ue.angmin_rad, lo) : lo;
                    ue.has_angmin = true;
                }
                if (br.has_angmin) {
                    double hi = -br.angmin_rad;
                    ue.angmax_rad = ue.has_angmax ? std::min(ue.angmax_rad, hi) : hi;
                    ue.has_angmax = true;
                }
            }
        }
        ne = static_cast<int>(edges.size());
        for (int e = 0; e < ne; ++e) {
            if (edges[e].has_angmin && edges[e].has_angmax &&
                edges[e].angmin_rad > edges[e].angmax_rad + 1e-12) {
                err_code = "NODALIS-INFEASIBLE-ANGLE-CONFLICT";
                return false;
            }
        }

        // Build general inequalities list
        ineqs.clear();
        br_in_sf.assign(nl, -1);
        br_in_st.assign(nl, -1);
        for (int l = 0; l < nl; ++l) {
            const Branch &br = g.branches[l];
            if (br.smax_pu > 0.0) {
                double inv_s2 = 1.0 / (br.smax_pu * br.smax_pu);
                br_in_sf[l] = static_cast<int>(ineqs.size());
                ineqs.push_back({ IN_SF, l, inv_s2 });
                br_in_st[l] = static_cast<int>(ineqs.size());
                ineqs.push_back({ IN_ST, l, inv_s2 });
            }
        }
        for (int e = 0; e < ne; ++e) {
            if (edges[e].has_angmax) {
                ineqs.push_back({ IN_ANGMAX, e, edges[e].angmax_rad });
            }
            if (edges[e].has_angmin) {
                ineqs.push_back({ IN_ANGMIN, e, edges[e].angmin_rad });
            }
        }
        nh = static_cast<int>(ineqs.size());

        // Symbolic AMD ordering + elimination tree ONCE
        std::vector<std::pair<int, int>> graph_edges;
        graph_edges.reserve(ne);
        for (int e = 0; e < ne; ++e) graph_edges.emplace_back(edges[e].u, edges[e].v);
        ldlt.analyze(nb, graph_edges, put_last);
        kkt_ky.assign(4 * nb, 0.0);
        kkt_res.assign(4 * nb, 0.0);
        kkt_dy.assign(4 * nb, 0.0);
        kkt_best.assign(4 * nb, 0.0);
        for (int e = 0; e < ne; ++e) {
            auto [slot, tr] = ldlt.find_edge_slot(edges[e].u, edges[e].v);
            edges[e].slot = slot;
            edges[e].trans = tr;
        }

        // Compute local bus admittance scale for heterogeneous grids (e.g. substation jumpers)
        std::vector<double> ysum(nb, 0.0);
        for (const auto &br : g.branches) {
            double ym = 1.0 / std::hypot(br.r, br.x);
            ysum[br.fbus] += ym;
            ysum[br.tbus] += ym;
        }
        std::vector<double> ysorted = ysum;
        std::sort(ysorted.begin(), ysorted.end());
        double ymed = std::max(ysorted[nb / 2], 1.0);
        bus_reg_scale.resize(nb);
        for (int i = 0; i < nb; ++i) {
            bus_reg_scale[i] = std::clamp(ysum[i] / ymed, 1.0, 1e4);
        }
        return true;
    }
};

struct IpmState {
    std::vector<double> va, vm, pg, qg;
    std::vector<double> lam_p, lam_q;
    std::vector<double> s, z;         // general inequalities (size nh)
    std::vector<double> zlv, zuv;     // Vm box multipliers (size nb)
    std::vector<double> zlp, zup;     // Pg box multipliers (size ng)
    std::vector<double> zlq, zuq;     // Qg box multipliers (size ng)

    void alloc(const OpfProblem &p) {
        va.assign(p.nb, 0.0);
        vm.assign(p.nb, 1.0);
        pg.assign(p.ng, 0.0);
        qg.assign(p.ng, 0.0);
        lam_p.assign(p.nb, 0.0);
        lam_q.assign(p.nb, 0.0);
        s.assign(p.nh, 1.0);
        z.assign(p.nh, 1.0);
        zlv.assign(p.nb, 0.0);
        zuv.assign(p.nb, 0.0);
        zlp.assign(p.ng, 0.0);
        zup.assign(p.ng, 0.0);
        zlq.assign(p.ng, 0.0);
        zuq.assign(p.ng, 0.0);
    }
};

struct EvalCache {
    double f_scaled = 0.0;
    double f_raw = 0.0;
    std::vector<double> gp, gq;       // nodal balance (nb)
    std::vector<double> h;            // general ineq values (nh)
    std::vector<double> rh;           // h + s (nh)
    std::vector<double> r_va, r_vm;   // stationarity residuals (nb)
    std::vector<double> r_pg, r_qg;   // gen stationarity residuals (ng)

    // Precomputed edge trig + branch flows & gradients (size ne / nl)
    std::vector<double> e_cos, e_sin; // cos/sin(va[u] - va[v]) for unique edge e
    std::vector<double> pf, qf, pt, qt;
    // Branch thermal gradients w.r.t. (va_f, vm_f, va_t, vm_t)
    std::vector<std::array<double, 4>> dpf, dqf, dpt, dqt;
    std::vector<std::array<double, 4>> dhf, dht;

    double max_eq = 0.0;
    double max_rh = 0.0;
    double max_ineq = 0.0;
    double theta_l1 = 0.0;
    double max_dual = 0.0;
    double scale_dual = 1.0;
    double rel_dual = 0.0;
    double mu = 0.0;
    double max_comp = 0.0;
    int n_comp = 0;

    void alloc(const OpfProblem &p) {
        gp.resize(p.nb); gq.resize(p.nb);
        h.resize(p.nh); rh.resize(p.nh);
        r_va.resize(p.nb); r_vm.resize(p.nb);
        r_pg.resize(p.ng); r_qg.resize(p.ng);
        e_cos.resize(p.ne); e_sin.resize(p.ne);
        pf.resize(p.nl); qf.resize(p.nl); pt.resize(p.nl); qt.resize(p.nl);
        dpf.resize(p.nl); dqf.resize(p.nl); dpt.resize(p.nl); dqt.resize(p.nl);
        dhf.resize(p.nl); dht.resize(p.nl);
    }
};

static PhysCheck verify_physics(const Grid &g,
                                const std::vector<double> &vm,
                                const std::vector<double> &va,
                                const std::vector<double> &pg,
                                const std::vector<double> &qg) {
    PhysCheck pc;
    const int nb = static_cast<int>(g.buses.size());
    const int ng = static_cast<int>(g.gens.size());
    const int nl = static_cast<int>(g.branches.size());

    std::vector<double> pb(nb, 0.0), qb(nb, 0.0);
    for (int i = 0; i < nb; ++i) {
        const Bus &b = g.buses[i];
        double v = vm[i];
        if (!is_fin(v) || !is_fin(va[i])) {
            pc.max_overall = std::numeric_limits<double>::infinity();
            return pc;
        }
        pc.max_vm_viol = std::max({ pc.max_vm_viol, b.vmin - v, v - b.vmax });
        double v2 = v * v;
        pb[i] = b.gs_pu * v2 + b.pd_pu;
        qb[i] = -b.bs_pu * v2 + b.qd_pu;
    }
    double cost = 0.0;
    for (int k = 0; k < ng; ++k) {
        const Gen &gn = g.gens[k];
        double pk = pg[k], qk = qg[k];
        if (!is_fin(pk) || !is_fin(qk)) {
            pc.max_overall = std::numeric_limits<double>::infinity();
            return pc;
        }
        pc.max_pg_viol = std::max({ pc.max_pg_viol, gn.pmin_pu - pk, pk - gn.pmax_pu });
        pc.max_qg_viol = std::max({ pc.max_qg_viol, gn.qmin_pu - qk, qk - gn.qmax_pu });
        pb[gn.bus] -= pk;
        qb[gn.bus] -= qk;
        cost += gn.c2_pu * pk * pk + gn.c1_pu * pk + gn.c0;
    }
    pc.obj_cost = cost;

    for (int l = 0; l < nl; ++l) {
        const Branch &br = g.branches[l];
        int i = br.fbus, j = br.tbus;
        double vi = vm[i], vj = vm[j];
        double dth = va[i] - va[j];
        double c = std::cos(dth), s = std::sin(dth);
        double vi2 = vi * vi, vj2 = vj * vj;
        double cij = vi * vj * c, sij = vi * vj * s;

        double pf = br.g_ff * vi2 + br.g_ft * cij + br.b_ft * sij;
        double qf = -br.b_ff * vi2 - br.b_ft * cij + br.g_ft * sij;
        double pt = br.g_tt * vj2 + br.g_tf * cij - br.b_tf * sij;
        double qt = -br.b_tt * vj2 - br.b_tf * cij - br.g_tf * sij;

        pb[i] += pf; qb[i] += qf;
        pb[j] += pt; qb[j] += qt;

        if (br.smax_pu > 0.0) {
            double sf = std::hypot(pf, qf);
            double st = std::hypot(pt, qt);
            pc.max_th_viol_pu = std::max({ pc.max_th_viol_pu, sf - br.smax_pu, st - br.smax_pu });
        }
        if (br.has_angmin || br.has_angmax) {
            double dw = std::atan2(s, c);
            if (br.has_angmin) pc.max_ang_viol_rad = std::max(pc.max_ang_viol_rad, br.angmin_rad - dw);
            if (br.has_angmax) pc.max_ang_viol_rad = std::max(pc.max_ang_viol_rad, dw - br.angmax_rad);
        }
    }

    for (int i = 0; i < nb; ++i) {
        pc.max_p_bal = std::max(pc.max_p_bal, std::abs(pb[i]));
        pc.max_q_bal = std::max(pc.max_q_bal, std::abs(qb[i]));
    }
    pc.max_overall = std::max({
        pc.max_p_bal, pc.max_q_bal,
        pc.max_vm_viol, pc.max_pg_viol, pc.max_qg_viol,
        pc.max_th_viol_pu, pc.max_ang_viol_rad
    });
    pc.ok_1e7 = is_fin(pc.obj_cost) && is_fin(pc.max_overall) && (pc.max_overall <= 1e-7);
    return pc;
}

// Evaluate objective, constraints, and all first derivatives (primal + dual residuals)
static void evaluate_state(const OpfProblem &p, const IpmState &st, EvalCache &ev) {
    const Grid &g = *p.grid;
    const int nb = p.nb, ng = p.ng, nl = p.nl, ne = p.ne, nh = p.nh;

    // 1. Bus shunts & effective demand
    for (int i = 0; i < nb; ++i) {
        const Bus &b = g.buses[i];
        double v = st.vm[i];
        double v2 = v * v;
        ev.gp[i] = b.gs_pu * v2 + p.pd_eff[i];
        ev.gq[i] = -b.bs_pu * v2 + p.qd_eff[i];
        ev.r_va[i] = 0.0;
        ev.r_vm[i] = 2.0 * v * (st.lam_p[i] * b.gs_pu - st.lam_q[i] * b.bs_pu);
    }

    // 2. Objective & free generators
    double f_raw = p.fixed_cost;
    double scale_d = 1.0;
    for (int k = 0; k < ng; ++k) {
        const Gen &gn = g.gens[k];
        if (!p.pg_fixed[k]) {
            double pk = st.pg[k];
            f_raw += gn.c2_pu * pk * pk + gn.c1_pu * pk;
            double gf = p.f_scale * (2.0 * gn.c2_pu * pk + gn.c1_pu);
            scale_d = std::max(scale_d, std::abs(gf));
            ev.gp[gn.bus] -= pk;
            ev.r_pg[k] = gf - st.lam_p[gn.bus] - st.zlp[k] + st.zup[k];
        } else {
            ev.r_pg[k] = 0.0;
        }
        if (!p.qg_fixed[k]) {
            double qk = st.qg[k];
            ev.gq[gn.bus] -= qk;
            ev.r_qg[k] = -st.lam_q[gn.bus] - st.zlq[k] + st.zuq[k];
        } else {
            ev.r_qg[k] = 0.0;
        }
    }
    ev.f_raw = f_raw;
    ev.f_scaled = p.f_scale * f_raw;

    // 3. Unique edge trig
    for (int e = 0; e < ne; ++e) {
        double dth = st.va[p.edges[e].u] - st.va[p.edges[e].v];
        ev.e_cos[e] = std::cos(dth);
        ev.e_sin[e] = std::sin(dth);
    }

    // 4. Branches: flows, nodal balance, Jacobian contributions to r_va/r_vm, thermal limits
    for (int l = 0; l < nl; ++l) {
        const Branch &br = g.branches[l];
        const int i = br.fbus, j = br.tbus;
        const int eid = p.br_edge[l];
        const double c = ev.e_cos[eid];
        const double s = p.br_rev[l] ? -ev.e_sin[eid] : ev.e_sin[eid]; // sin(va_i - va_j)

        const double vi = st.vm[i], vj = st.vm[j];
        const double vivj = vi * vj;

        // From-end (at i): delta = va_i - va_j
        const double af = br.g_ft * c + br.b_ft * s;
        const double bf = -br.b_ft * c + br.g_ft * s;
        const double pf = br.g_ff * vi * vi + vivj * af;
        const double qf = -br.b_ff * vi * vi + vivj * bf;

        // To-end (at j): delta_t = va_j - va_i = -delta => cos=c, sin=-s
        const double at = br.g_tf * c - br.b_tf * s;
        const double bt = -br.b_tf * c - br.g_tf * s;
        const double pt = br.g_tt * vj * vj + vivj * at;
        const double qt = -br.b_tt * vj * vj + vivj * bt;

        ev.pf[l] = pf; ev.qf[l] = qf;
        ev.pt[l] = pt; ev.qt[l] = qt;

        ev.gp[i] += pf; ev.gq[i] += qf;
        ev.gp[j] += pt; ev.gq[j] += qt;

        // Gradients w.r.t. (va_i, vm_i, va_j, vm_j)
        const std::array<double, 4> dpf = { -vivj * bf, 2.0 * br.g_ff * vi + vj * af,  vivj * bf, vi * af };
        const std::array<double, 4> dqf = {  vivj * af, -2.0 * br.b_ff * vi + vj * bf, -vivj * af, vi * bf };
        const std::array<double, 4> dpt = {  vivj * bt, vj * at, -vivj * bt, 2.0 * br.g_tt * vj + vi * at };
        const std::array<double, 4> dqt = { -vivj * at, vj * bt,  vivj * at, -2.0 * br.b_tt * vj + vi * bt };
        ev.dpf[l] = dpf; ev.dqf[l] = dqf;
        ev.dpt[l] = dpt; ev.dqt[l] = dqt;

        // Equality Lagrange multiplier contributions to r_va, r_vm
        const double lpi = st.lam_p[i], lqi = st.lam_q[i];
        const double lpj = st.lam_p[j], lqj = st.lam_q[j];
        ev.r_va[i] += lpi * dpf[0] + lqi * dqf[0] + lpj * dpt[0] + lqj * dqt[0];
        ev.r_vm[i] += lpi * dpf[1] + lqi * dqf[1] + lpj * dpt[1] + lqj * dqt[1];
        ev.r_va[j] += lpi * dpf[2] + lqi * dqf[2] + lpj * dpt[2] + lqj * dqt[2];
        ev.r_vm[j] += lpi * dpf[3] + lqi * dqf[3] + lpj * dpt[3] + lqj * dqt[3];

        // Thermal inequalities
        const int isf = p.br_in_sf[l];
        if (isf >= 0) {
            const double inv_s2 = p.ineqs[isf].param;
            ev.h[isf] = inv_s2 * (pf * pf + qf * qf) - 1.0;
            const double c2 = 2.0 * inv_s2;
            const std::array<double, 4> dhf = {
                c2 * (pf * dpf[0] + qf * dqf[0]),
                c2 * (pf * dpf[1] + qf * dqf[1]),
                c2 * (pf * dpf[2] + qf * dqf[2]),
                c2 * (pf * dpf[3] + qf * dqf[3]),
            };
            ev.dhf[l] = dhf;
            const double zf = st.z[isf];
            ev.r_va[i] += zf * dhf[0]; ev.r_vm[i] += zf * dhf[1];
            ev.r_va[j] += zf * dhf[2]; ev.r_vm[j] += zf * dhf[3];

            const int ist = p.br_in_st[l];
            ev.h[ist] = inv_s2 * (pt * pt + qt * qt) - 1.0;
            const std::array<double, 4> dht = {
                c2 * (pt * dpt[0] + qt * dqt[0]),
                c2 * (pt * dpt[1] + qt * dqt[1]),
                c2 * (pt * dpt[2] + qt * dqt[2]),
                c2 * (pt * dpt[3] + qt * dqt[3]),
            };
            ev.dht[l] = dht;
            const double zt = st.z[ist];
            ev.r_va[i] += zt * dht[0]; ev.r_vm[i] += zt * dht[1];
            ev.r_va[j] += zt * dht[2]; ev.r_vm[j] += zt * dht[3];
        }
    }

    // 5. Angle difference inequalities
    for (int m = 0; m < nh; ++m) {
        const IneqMeta &im = p.ineqs[m];
        if (im.type == IN_ANGMAX) {
            const UniqueEdge &ue = p.edges[im.idx];
            ev.h[m] = (st.va[ue.u] - st.va[ue.v]) - im.param;
            ev.r_va[ue.u] += st.z[m];
            ev.r_va[ue.v] -= st.z[m];
        } else if (im.type == IN_ANGMIN) {
            const UniqueEdge &ue = p.edges[im.idx];
            ev.h[m] = im.param - (st.va[ue.u] - st.va[ue.v]);
            ev.r_va[ue.u] -= st.z[m];
            ev.r_va[ue.v] += st.z[m];
        }
    }

    // 6. Vm box duals & fixed variable masking
    for (int i = 0; i < nb; ++i) {
        if (p.theta_fixed[i]) ev.r_va[i] = 0.0;
        if (p.vm_fixed[i]) {
            ev.r_vm[i] = 0.0;
        } else {
            ev.r_vm[i] += -st.zlv[i] + st.zuv[i];
        }
    }

    // 7. Residual norms & complementarity
    double max_eq = 0.0, max_rh = 0.0, max_ineq = 0.0, theta_l1 = 0.0;
    for (int i = 0; i < nb; ++i) {
        double ap = std::abs(ev.gp[i]);
        double aq = std::abs(ev.gq[i]);
        max_eq = std::max({ max_eq, ap, aq });
        theta_l1 += ap + aq;
        scale_d = std::max({ scale_d, std::abs(st.lam_p[i]), std::abs(st.lam_q[i]) });
    }
    double mu_sum = 0.0, max_comp = 0.0;
    int n_comp = 0;
    for (int m = 0; m < nh; ++m) {
        double rhm = ev.h[m] + st.s[m];
        ev.rh[m] = rhm;
        double ar = std::abs(rhm);
        if (ar > max_rh) max_rh = ar;
        if (ev.h[m] > max_ineq) max_ineq = ev.h[m];
        theta_l1 += ar;
        double cm = st.s[m] * st.z[m];
        mu_sum += cm;
        if (cm > max_comp) max_comp = cm;
        scale_d = std::max(scale_d, st.z[m]);
        ++n_comp;
    }
    for (int i = 0; i < nb; ++i) {
        if (!p.vm_fixed[i]) {
            double sl = st.vm[i] - g.buses[i].vmin;
            double su = g.buses[i].vmax - st.vm[i];
            double cl = sl * st.zlv[i], cu = su * st.zuv[i];
            mu_sum += cl + cu;
            max_comp = std::max({ max_comp, std::abs(cl), std::abs(cu) });
            scale_d = std::max({ scale_d, st.zlv[i], st.zuv[i] });
            n_comp += 2;
        }
    }
    for (int k = 0; k < ng; ++k) {
        const Gen &gn = g.gens[k];
        if (!p.pg_fixed[k]) {
            double sl = st.pg[k] - gn.pmin_pu;
            double su = gn.pmax_pu - st.pg[k];
            double cl = sl * st.zlp[k], cu = su * st.zup[k];
            mu_sum += cl + cu;
            max_comp = std::max({ max_comp, std::abs(cl), std::abs(cu) });
            scale_d = std::max({ scale_d, st.zlp[k], st.zup[k] });
            n_comp += 2;
        }
        if (!p.qg_fixed[k]) {
            double sl = st.qg[k] - gn.qmin_pu;
            double su = gn.qmax_pu - st.qg[k];
            double cl = sl * st.zlq[k], cu = su * st.zuq[k];
            mu_sum += cl + cu;
            max_comp = std::max({ max_comp, std::abs(cl), std::abs(cu) });
            scale_d = std::max({ scale_d, st.zlq[k], st.zuq[k] });
            n_comp += 2;
        }
    }

    double max_dual = 0.0;
    for (int i = 0; i < nb; ++i) max_dual = std::max({ max_dual, std::abs(ev.r_va[i]), std::abs(ev.r_vm[i]) });
    for (int k = 0; k < ng; ++k) max_dual = std::max({ max_dual, std::abs(ev.r_pg[k]), std::abs(ev.r_qg[k]) });

    ev.max_eq = max_eq;
    ev.max_rh = max_rh;
    ev.max_ineq = max_ineq;
    ev.theta_l1 = theta_l1;
    ev.max_dual = max_dual;
    ev.scale_dual = scale_d;
    ev.rel_dual = max_dual / scale_d;
    ev.n_comp = n_comp;
    ev.mu = (n_comp > 0) ? (mu_sum / static_cast<double>(n_comp)) : 0.0;
    ev.max_comp = max_comp;
}

// Compute log-barrier merit function phi_mu(x, s) for filter line search
static double compute_barrier_phi(const OpfProblem &p, const IpmState &st, double f_scaled, double mu_bar) {
    const Grid &g = *p.grid;
    double log_sum = 0.0;
    for (int m = 0; m < p.nh; ++m) {
        if (st.s[m] <= 0.0) return std::numeric_limits<double>::infinity();
        log_sum += std::log(st.s[m]);
    }
    for (int i = 0; i < p.nb; ++i) {
        if (!p.vm_fixed[i]) {
            double sl = st.vm[i] - g.buses[i].vmin;
            double su = g.buses[i].vmax - st.vm[i];
            if (sl <= 0.0 || su <= 0.0) return std::numeric_limits<double>::infinity();
            log_sum += std::log(sl) + std::log(su);
        }
    }
    for (int k = 0; k < p.ng; ++k) {
        const Gen &gn = g.gens[k];
        if (!p.pg_fixed[k]) {
            double sl = st.pg[k] - gn.pmin_pu;
            double su = gn.pmax_pu - st.pg[k];
            if (sl <= 0.0 || su <= 0.0) return std::numeric_limits<double>::infinity();
            log_sum += std::log(sl) + std::log(su);
        }
        if (!p.qg_fixed[k]) {
            double sl = st.qg[k] - gn.qmin_pu;
            double su = gn.qmax_pu - st.qg[k];
            if (sl <= 0.0 || su <= 0.0) return std::numeric_limits<double>::infinity();
            log_sum += std::log(sl) + std::log(su);
        }
    }
    return f_scaled - mu_bar * log_sum;
}

// Helper: add a 2x2 symmetric block to bus block (row 0..1, col 0..1)
static inline void add_diag_h2(Mat4 &D, double h00, double h01, double h11) {
    D(0, 0) += h00;
    D(0, 1) += h01;
    D(1, 0) += h01;
    D(1, 1) += h11;
}

// Helper: add an off-diagonal 4x4 contribution for pair (a, b) into BlockLDLT4's A_lower
// Block B represents A(row_bus=a, col_bus=b) where local coords are [va, vm, lam_p, lam_q].
static inline void add_edge_4x4(BlockLDLT4 &ldlt, int slot, bool edge_trans, bool pair_rev,
                                int r, int c, double val) {
    // edge_trans == true means A_lower[slot] stores A(row=v, col=u) = A(u, v)^T.
    // pair_rev == true means (a, b) == (v, u) rather than (u, v).
    // Net transpose needed if (edge_trans != pair_rev).
    if (edge_trans == pair_rev) {
        ldlt.A_lower[slot](r, c) += val;
    } else {
        ldlt.A_lower[slot](c, r) += val;
    }
}

// Helper: add symmetric 2x2 primal Hessian block H(i, j) for branch (i, j)
static inline void add_edge_h2(BlockLDLT4 &ldlt, int slot, bool edge_trans, bool pair_rev,
                               double h00, double h01, double h10, double h11) {
    if (edge_trans == pair_rev) {
        Mat4 &M = ldlt.A_lower[slot];
        M(0, 0) += h00; M(0, 1) += h01;
        M(1, 0) += h10; M(1, 1) += h11;
    } else {
        Mat4 &M = ldlt.A_lower[slot];
        M(0, 0) += h00; M(1, 0) += h01;
        M(0, 1) += h10; M(1, 1) += h11;
    }
}

// Sparse gradient row of general inequality m w.r.t. the bus unknowns (fixed coordinates masked).
// idx4 holds positions 4*bus + {0: va, 1: vm}; at most 4 non-zeros.
static inline void ineq_grad_row(const OpfProblem &p, const EvalCache &ev, int m,
                                 int idx4[4], double val4[4], int &nnz) {
    const Grid &g = *p.grid;
    const IneqMeta &im = p.ineqs[m];
    if (im.type == IN_SF || im.type == IN_ST) {
        const Branch &br = g.branches[im.idx];
        const auto &dh = (im.type == IN_SF) ? ev.dhf[im.idx] : ev.dht[im.idx];
        idx4[0] = 4 * br.fbus + 0; val4[0] = p.theta_fixed[br.fbus] ? 0.0 : dh[0];
        idx4[1] = 4 * br.fbus + 1; val4[1] = p.vm_fixed[br.fbus] ? 0.0 : dh[1];
        idx4[2] = 4 * br.tbus + 0; val4[2] = p.theta_fixed[br.tbus] ? 0.0 : dh[2];
        idx4[3] = 4 * br.tbus + 1; val4[3] = p.vm_fixed[br.tbus] ? 0.0 : dh[3];
        nnz = 4;
    } else {
        const UniqueEdge &ue = p.edges[im.idx];
        const double sg = (im.type == IN_ANGMAX) ? 1.0 : -1.0;
        idx4[0] = 4 * ue.u + 0; val4[0] = p.theta_fixed[ue.u] ? 0.0 : sg;
        idx4[1] = 4 * ue.v + 0; val4[1] = p.theta_fixed[ue.v] ? 0.0 : -sg;
        nnz = 2;
    }
}

// Active-set Woodbury border for tight branch inequalities (z_m / s_m > sig_cap)
// Eliminates normal-equations 1e10 - 1e10 cancellation while keeping exact 4x4 bus LDL^T.
//
// PARTIAL CONDENSATION (v3): for a border inequality the barrier weight sigma = z/s is split
// as sigma = sig_c + sigma', sigma' = sigma - sig_c > 0. The part sig_c stays condensed in
// K_bus (sig_c * dh * dh^T) and only the remainder is carried by the border with
// E' = 1 / sigma'. This is an exact algebraic reformulation of the same Newton system:
//     [ K + B^T Sc B   B^T ] [ dx  ]   [ f + B^T Sc rz ]
//     [ B              -E' ] [ dz' ] = [ rz            ],   dz = dz' + Sc * (B dx - rz).
// sig_c = min(sig_cap, kCurvCap / |dh|^2): the condensed curvature along the constraint normal
// is strong (so K_bus sees that the active inequality blocks that direction and the classical
// inertia test on K_bus is meaningful) but bounded by kCurvCap, so it never swamps the
// Lagrangian Hessian in floating point (the 1e10 - 1e10 cancellation the border exists for).
struct ActiveBorder {
    std::vector<int> act_idx;            // inequality indices m in border (size r)
    std::vector<uint8_t> is_act;         // size nh
    std::vector<double> sig_c;           // size nh: condensed barrier weight of border inequalities
    std::vector<double> e_eff;           // effective border diagonal E'_a (+ dc, + lift) used in S
    double sig_cap = 1e5;                // border threshold on z/s and upper bound of sig_c
    Eigen::MatrixXd U;                   // (4*nb) x r : solves K_bus * U = B^T
    Eigen::LLT<Eigen::MatrixXd> S_llt;   // Cholesky of SPD Schur S = E + B * U (r x r)
    bool ok = true;

    void select(const OpfProblem &p, const IpmState &st, double sig_cap_in = 1e5, int max_r = 512) {
        sig_cap = sig_cap_in;
        act_idx.clear();
        is_act.assign(p.nh, 0);
        std::vector<std::pair<double, int>> cands;
        for (int m = 0; m < p.nh; ++m) {
            double sig = st.z[m] / st.s[m];
            if (sig > sig_cap) cands.emplace_back(sig, m);
        }
        if (static_cast<int>(cands.size()) > max_r) {
            std::partial_sort(cands.begin(), cands.begin() + max_r, cands.end(),
                              [](const auto &a, const auto &b) { return a.first > b.first; });
            cands.resize(max_r);
        }
        act_idx.reserve(cands.size());
        for (const auto &c : cands) {
            act_idx.push_back(c.second);
            is_act[c.second] = 1;
        }
    }

    // Condensed weights of the selected border inequalities (needs the current gradients).
    void set_condensed_weights(const OpfProblem &p, const EvalCache &ev, double curv_cap = 1e8) {
        sig_c.assign(p.nh, 0.0);
        for (int m : act_idx) {
            int idx4[4], nnz = 0;
            double val4[4];
            ineq_grad_row(p, ev, m, idx4, val4, nnz);
            double b2 = 0.0;
            for (int t = 0; t < nnz; ++t) b2 += val4[t] * val4[t];
            sig_c[m] = (b2 > 0.0) ? std::min(sig_cap, curv_cap / b2) : 0.0;
        }
    }

    // Build U = K_bus^{-1} B^T and Cholesky factor S = diag(E' + dc) + B * U,
    // E'_a = 1 / (z_a / s_a - sig_c_a) (remainder of the partially condensed barrier weight).
    bool build_schur(OpfProblem &p, const IpmState &st, const EvalCache &ev, double dc) {
        const int r = static_cast<int>(act_idx.size());
        ok = true;
        e_eff.assign(r, 0.0);
        if (r == 0) return true;

        const int n4 = 4 * p.nb;
        U.resize(n4, r);

        for (int a = 0; a < r; ++a) {
            int idx4[4], nnz = 0;
            double val4[4];
            ineq_grad_row(p, ev, act_idx[a], idx4, val4, nnz);
            std::memset(p.ldlt.p_sol.data(), 0, static_cast<size_t>(n4) * sizeof(double));
            for (int t = 0; t < nnz; ++t) {
                int bus = idx4[t] >> 2;
                int loc = idx4[t] & 3;
                p.ldlt.p_sol[4 * p.ldlt.inv_perm[bus] + loc] = val4[t];
            }
            p.ldlt.solve_permuted_inplace(p.ldlt.p_sol.data());
            double *ua = U.col(a).data();
            for (int j = 0; j < p.nb; ++j) {
                const int old_j = p.ldlt.perm[j];
                std::memcpy(ua + 4 * old_j, p.ldlt.p_sol.data() + 4 * j, 4 * sizeof(double));
            }
        }

        // Form S = E + B * U (symmetric r x r)
        Eigen::MatrixXd S(r, r);
        for (int a = 0; a < r; ++a) {
            int idx4[4], nnz = 0;
            double val4[4];
            ineq_grad_row(p, ev, act_idx[a], idx4, val4, nnz);
            for (int b = a; b < r; ++b) {
                const double *ub = U.col(b).data();
                double dot = 0.0;
                for (int t = 0; t < nnz; ++t) dot += val4[t] * ub[idx4[t]];
                S(a, b) = dot;
                S(b, a) = dot;
            }
            const int m = act_idx[a];
            e_eff[a] = 1.0 / (st.z[m] / st.s[m] - sig_c[m]) + dc;
            S(a, a) += e_eff[a];
        }

        S_llt.compute(S);
        if (S_llt.info() != Eigen::Success) {
            // Mild dual regularization for redundant parallel active constraints
            double reg = std::max(dc, 1e-11);
            for (int tries = 0; tries < 6; ++tries) {
                Eigen::MatrixXd Sr = S;
                Sr.diagonal().array() += reg;
                S_llt.compute(Sr);
                if (S_llt.info() == Eigen::Success) {
                    for (int a = 0; a < r; ++a) e_eff[a] += reg;
                    ok = true;
                    return true;
                }
                reg *= 10.0;
            }
            ok = false;
            return false;
        }
        return true;
    }
};

// Assemble the exact 4*nb x 4*nb bus-reduced symmetric KKT matrix into p.ldlt
// Also populates d_pg[k], d_qg[k] for generator Schur recovery.
// Inequalities marked in active_border (if non-null) are condensed with the capped weight
// border->sig_c[m]; their remaining barrier weight is carried by the Woodbury border.
static void assemble_reduced_kkt(OpfProblem &p, const IpmState &st, const EvalCache &ev,
                                 double delta_w, double delta_c,
                                 std::vector<double> &d_pg, std::vector<double> &d_qg,
                                 const ActiveBorder *border = nullptr) {
    const Grid &g = *p.grid;
    const int nb = p.nb, ng = p.ng, nl = p.nl, nh = p.nh;
    BlockLDLT4 &ldlt = p.ldlt;
    ldlt.zero_matrix();

    // 1. Generator Schur diagonal terms
    std::vector<double> cp(nb, delta_c), cq(nb, delta_c);
    for (int k = 0; k < ng; ++k) {
        const Gen &gn = g.gens[k];
        if (!p.pg_fixed[k]) {
            double sl = st.pg[k] - gn.pmin_pu;
            double su = gn.pmax_pu - st.pg[k];
            double dp = 2.0 * gn.c2_pu * p.f_scale + st.zlp[k] / sl + st.zup[k] / su + delta_w;
            d_pg[k] = dp;
            cp[gn.bus] += 1.0 / dp;
        } else {
            d_pg[k] = 1.0;
        }
        if (!p.qg_fixed[k]) {
            double sl = st.qg[k] - gn.qmin_pu;
            double su = gn.qmax_pu - st.qg[k];
            double dq = st.zlq[k] / sl + st.zuq[k] / su + delta_w;
            d_qg[k] = dq;
            cq[gn.bus] += 1.0 / dq;
        } else {
            d_qg[k] = 1.0;
        }
    }

    // 2. Bus diagonal blocks: shunts, Vm barrier, admittance-scaled primal reg, dual Schur -cp/-cq
    for (int i = 0; i < nb; ++i) {
        const Bus &b = g.buses[i];
        Mat4 &Di = ldlt.A_diag[ldlt.inv_perm[i]];
        double sig_v = 0.0;
        if (!p.vm_fixed[i]) {
            sig_v = st.zlv[i] / (st.vm[i] - b.vmin) + st.zuv[i] / (b.vmax - st.vm[i]);
        }
        double dw_i = delta_w * p.bus_reg_scale[i];
        Di(0, 0) += dw_i;
        Di(1, 1) += 2.0 * (st.lam_p[i] * b.gs_pu - st.lam_q[i] * b.bs_pu) + sig_v + dw_i;
        double jpv = 2.0 * b.gs_pu * st.vm[i];
        double jqv = -2.0 * b.bs_pu * st.vm[i];
        Di(2, 1) += jpv; Di(1, 2) += jpv;
        Di(3, 1) += jqv; Di(1, 3) += jqv;
        Di(2, 2) -= cp[i];
        Di(3, 3) -= cq[i];
    }

    // 3. Branch power-balance Jacobian + fused Lagrangian Hessian + non-border thermal barrier
    for (int l = 0; l < nl; ++l) {
        const Branch &br = g.branches[l];
        const int i = br.fbus, j = br.tbus;
        const int pi = ldlt.inv_perm[i], pj = ldlt.inv_perm[j];
        const int eid = p.br_edge[l];
        const int slot = p.edges[eid].slot;
        const bool etr = p.edges[eid].trans;
        const bool rev = (p.br_rev[l] != 0);

        const double c = ev.e_cos[eid];
        const double s = rev ? -ev.e_sin[eid] : ev.e_sin[eid];
        const double vi = st.vm[i], vj = st.vm[j];
        const double vivj = vi * vj;

        const double af = br.g_ft * c + br.b_ft * s;
        const double bf = -br.b_ft * c + br.g_ft * s;
        const double at = br.g_tf * c - br.b_tf * s;
        const double bt = -br.b_tf * c - br.g_tf * s;

        const auto &dpf = ev.dpf[l];
        const auto &dqf = ev.dqf[l];
        const auto &dpt = ev.dpt[l];
        const auto &dqt = ev.dqt[l];

        Mat4 &Di = ldlt.A_diag[pi];
        Mat4 &Dj = ldlt.A_diag[pj];

        Di(2, 0) += dpf[0]; Di(0, 2) += dpf[0];
        Di(2, 1) += dpf[1]; Di(1, 2) += dpf[1];
        Di(3, 0) += dqf[0]; Di(0, 3) += dqf[0];
        Di(3, 1) += dqf[1]; Di(1, 3) += dqf[1];
        add_edge_4x4(ldlt, slot, etr, rev, 2, 0, dpf[2]);
        add_edge_4x4(ldlt, slot, etr, rev, 2, 1, dpf[3]);
        add_edge_4x4(ldlt, slot, etr, rev, 3, 0, dqf[2]);
        add_edge_4x4(ldlt, slot, etr, rev, 3, 1, dqf[3]);

        Dj(2, 0) += dpt[2]; Dj(0, 2) += dpt[2];
        Dj(2, 1) += dpt[3]; Dj(1, 2) += dpt[3];
        Dj(3, 0) += dqt[2]; Dj(0, 3) += dqt[2];
        Dj(3, 1) += dqt[3]; Dj(1, 3) += dqt[3];
        add_edge_4x4(ldlt, slot, etr, rev, 0, 2, dpt[0]);
        add_edge_4x4(ldlt, slot, etr, rev, 1, 2, dpt[1]);
        add_edge_4x4(ldlt, slot, etr, rev, 0, 3, dqt[0]);
        add_edge_4x4(ldlt, slot, etr, rev, 1, 3, dqt[1]);

        double lp_f = st.lam_p[i];
        double lq_f = st.lam_q[i];
        double lp_t = st.lam_p[j];
        double lq_t = st.lam_q[j];

        const int isf = p.br_in_sf[l];
        if (isf >= 0) {
            const int ist = p.br_in_st[l];
            const double inv_s2 = p.ineqs[isf].param;
            const double zf = st.z[isf], sf = st.s[isf];
            const double zt = st.z[ist], st_sl = st.s[ist];
            const double c2zf = 2.0 * inv_s2 * zf;
            const double c2zt = 2.0 * inv_s2 * zt;
            lp_f += c2zf * ev.pf[l];
            lq_f += c2zf * ev.qf[l];
            lp_t += c2zt * ev.pt[l];
            lq_t += c2zt * ev.qt[l];

            // Border inequalities keep the capped barrier weight sig_c in K_bus (partial condensation)
            const double sigf = (border && border->is_act[isf]) ? border->sig_c[isf] : (zf / sf);
            const double sigt = (border && border->is_act[ist]) ? border->sig_c[ist] : (zt / st_sl);
            const auto &dhf = ev.dhf[l];
            const auto &dht = ev.dht[l];

            double H4[4][4];
            for (int a = 0; a < 4; ++a) {
                for (int b = a; b < 4; ++b) {
                    double v = c2zf * (dpf[a] * dpf[b] + dqf[a] * dqf[b]) + sigf * (dhf[a] * dhf[b])
                             + c2zt * (dpt[a] * dpt[b] + dqt[a] * dqt[b]) + sigt * (dht[a] * dht[b]);
                    H4[a][b] = v;
                    H4[b][a] = v;
                }
            }
            add_diag_h2(Di, H4[0][0], H4[0][1], H4[1][1]);
            add_diag_h2(Dj, H4[2][2], H4[2][3], H4[3][3]);
            add_edge_h2(ldlt, slot, etr, rev, H4[0][2], H4[0][3], H4[1][2], H4[1][3]);
        }

        {
            const double uf = lp_f * af + lq_f * bf;
            const double wf = -lp_f * bf + lq_f * af;
            add_diag_h2(Di, -vivj * uf, vj * wf, 2.0 * (lp_f * br.g_ff - lq_f * br.b_ff));
            add_diag_h2(Dj, -vivj * uf, -vi * wf, 0.0);
            add_edge_h2(ldlt, slot, etr, rev, vivj * uf, vi * wf, -vj * wf, uf);
        }
        {
            const double ut = lp_t * at + lq_t * bt;
            const double wt = -lp_t * bt + lq_t * at;
            add_diag_h2(Dj, -vivj * ut, vi * wt, 2.0 * (lp_t * br.g_tt - lq_t * br.b_tt));
            add_diag_h2(Di, -vivj * ut, -vj * wt, 0.0);
            add_edge_h2(ldlt, slot, etr, rev, vivj * ut, -vi * wt, vj * wt, ut);
        }
    }

    // 4. Angle-difference inequality barrier Hessian terms (border: capped weight sig_c)
    for (int m = 0; m < nh; ++m) {
        const IneqMeta &im = p.ineqs[m];
        if (im.type == IN_ANGMAX || im.type == IN_ANGMIN) {
            const UniqueEdge &ue = p.edges[im.idx];
            const double sig = (border && border->is_act[m]) ? border->sig_c[m] : (st.z[m] / st.s[m]);
            ldlt.A_diag[ldlt.inv_perm[ue.u]](0, 0) += sig;
            ldlt.A_diag[ldlt.inv_perm[ue.v]](0, 0) += sig;
            add_edge_h2(ldlt, ue.slot, ue.trans, false, -sig, 0.0, 0.0, 0.0);
        }
    }

    // 5. Enforce exact fixed coordinates (reference bus va_r = 0, fixed Vm) by zeroing row/col & diag=+1
    for (int i = 0; i < nb; ++i) {
        if (!p.theta_fixed[i] && !p.vm_fixed[i]) continue;
        const int pi = ldlt.inv_perm[i];
        Mat4 &Di = ldlt.A_diag[pi];
        if (p.theta_fixed[i]) {
            for (int c = 0; c < 4; ++c) { Di(0, c) = 0.0; Di(c, 0) = 0.0; }
            Di(0, 0) = 1.0;
        }
        if (p.vm_fixed[i]) {
            for (int c = 0; c < 4; ++c) { Di(1, c) = 0.0; Di(c, 1) = 0.0; }
            Di(1, 1) = 1.0;
        }
    }
    // Zero incident off-diagonal blocks for fixed coordinates
    for (int e = 0; e < p.ne; ++e) {
        const UniqueEdge &ue = p.edges[e];
        const bool u_t = (p.theta_fixed[ue.u] != 0), u_v = (p.vm_fixed[ue.u] != 0);
        const bool v_t = (p.theta_fixed[ue.v] != 0), v_v = (p.vm_fixed[ue.v] != 0);
        if (!u_t && !u_v && !v_t && !v_v) continue;
        Mat4 &M = ldlt.A_lower[ue.slot];
        // If !ue.trans, rows belong to u and cols belong to v; if ue.trans, rows belong to v and cols belong to u
        const bool row_t = ue.trans ? v_t : u_t;
        const bool row_v = ue.trans ? v_v : u_v;
        const bool col_t = ue.trans ? u_t : v_t;
        const bool col_v = ue.trans ? u_v : v_v;
        if (row_t) for (int c = 0; c < 4; ++c) M(0, c) = 0.0;
        if (row_v) for (int c = 0; c < 4; ++c) M(1, c) = 0.0;
        if (col_t) for (int r = 0; r < 4; ++r) M(r, 0) = 0.0;
        if (col_v) for (int r = 0; r < 4; ++r) M(r, 1) = 0.0;
    }
}

// Optional replacement of the constraint residuals (power balance gp/gq and inequality
// residual rh = h + s) on the right-hand side of the Newton system. Used by the second-order
// correction, which re-solves the SAME factored KKT system for c_soc = alpha * c(x_k) + c(x_trial).
struct ConstraintResidual {
    std::vector<double> gp, gq, rh;
};

// Diagnostics of the most recent bordered KKT solve: scaled residual before / after refinement
// (1.0 == the inexact-Newton tolerance) and the number of refinement steps taken.
static double g_lin_res0 = 0.0;
static double g_lin_res = 0.0;
static int g_lin_refine_steps = 0;

struct IpmStep {
    std::vector<double> dva, dvm, dpg, dqg;
    std::vector<double> dlam_p, dlam_q;
    std::vector<double> ds, dz;
    std::vector<double> dzlv, dzuv, dzlp, dzup, dzlq, dzuq;

    void alloc(const OpfProblem &p) {
        dva.resize(p.nb); dvm.resize(p.nb);
        dpg.resize(p.ng); dqg.resize(p.ng);
        dlam_p.resize(p.nb); dlam_q.resize(p.nb);
        ds.resize(p.nh); dz.resize(p.nh);
        dzlv.resize(p.nb); dzuv.resize(p.nb);
        dzlp.resize(p.ng); dzup.resize(p.ng);
        dzlq.resize(p.ng); dzuq.resize(p.ng);
    }
};

// Solve the already-factored reduced KKT + optional ActiveBorder Woodbury system
static void solve_kkt_step(OpfProblem &p, const IpmState &st, const EvalCache &ev,
                           const std::vector<double> &d_pg, const std::vector<double> &d_qg,
                           const ActiveBorder &border,
                           double sigma_mu, double corr_wt, const IpmStep *aff,
                           std::vector<double> &rhs_bus, std::vector<double> &sol_bus,
                           std::vector<double> &rhs_pg, std::vector<double> &rhs_qg,
                           IpmStep &out, const ConstraintResidual *cres = nullptr) {
    const Grid &g = *p.grid;
    const int nb = p.nb, ng = p.ng, nh = p.nh;
    const std::vector<double> &c_gp = cres ? cres->gp : ev.gp;
    const std::vector<double> &c_gq = cres ? cres->gq : ev.gq;
    const std::vector<double> &c_rh = cres ? cres->rh : ev.rh;

    // 1. Initialize bus RHS: [-r_va, -r_vm, -gp, -gq]
    for (int i = 0; i < nb; ++i) {
        rhs_bus[4 * i + 0] = -ev.r_va[i];
        rhs_bus[4 * i + 1] = -ev.r_vm[i];
        rhs_bus[4 * i + 2] = -c_gp[i];
        rhs_bus[4 * i + 3] = -c_gq[i];
    }

    // 2. Vm box RHS contribution
    for (int i = 0; i < nb; ++i) {
        if (!p.vm_fixed[i]) {
            double sl = st.vm[i] - g.buses[i].vmin;
            double su = g.buses[i].vmax - st.vm[i];
            double rcl = sl * st.zlv[i] - sigma_mu;
            double rcu = su * st.zuv[i] - sigma_mu;
            if (corr_wt != 0.0 && aff) {
                rcl += corr_wt * aff->dvm[i] * aff->dzlv[i];
                rcu -= corr_wt * aff->dvm[i] * aff->dzuv[i];
            }
            rhs_bus[4 * i + 1] += -rcl / sl + rcu / su;
        }
    }

    // 3. Generator box RHS + Schur accumulation into bus dual RHS
    for (int k = 0; k < ng; ++k) {
        const Gen &gn = g.gens[k];
        if (!p.pg_fixed[k]) {
            double sl = st.pg[k] - gn.pmin_pu;
            double su = gn.pmax_pu - st.pg[k];
            double rcl = sl * st.zlp[k] - sigma_mu;
            double rcu = su * st.zup[k] - sigma_mu;
            if (corr_wt != 0.0 && aff) {
                rcl += corr_wt * aff->dpg[k] * aff->dzlp[k];
                rcu -= corr_wt * aff->dpg[k] * aff->dzup[k];
            }
            double rp = -ev.r_pg[k] - rcl / sl + rcu / su;
            rhs_pg[k] = rp;
            rhs_bus[4 * gn.bus + 2] += rp / d_pg[k];
        } else {
            rhs_pg[k] = 0.0;
        }
        if (!p.qg_fixed[k]) {
            double sl = st.qg[k] - gn.qmin_pu;
            double su = gn.qmax_pu - st.qg[k];
            double rcl = sl * st.zlq[k] - sigma_mu;
            double rcu = su * st.zuq[k] - sigma_mu;
            if (corr_wt != 0.0 && aff) {
                rcl += corr_wt * aff->dqg[k] * aff->dzlq[k];
                rcu -= corr_wt * aff->dqg[k] * aff->dzuq[k];
            }
            double rq = -ev.r_qg[k] - rcl / sl + rcu / su;
            rhs_qg[k] = rq;
            rhs_bus[4 * gn.bus + 3] += rq / d_qg[k];
        } else {
            rhs_qg[k] = 0.0;
        }
    }

    // 4. General inequality Schur RHS. Border inequalities contribute only the condensed
    //    (capped) part w_c = -sig_c * rz, rz = -rh + rc / z; the rest goes through the border.
    for (int m = 0; m < nh; ++m) {
        const IneqMeta &im = p.ineqs[m];
        double rc = st.s[m] * st.z[m] - sigma_mu;
        if (corr_wt != 0.0 && aff) {
            rc += corr_wt * aff->ds[m] * aff->dz[m];
        }
        double w = border.is_act[m]
            ? (-border.sig_c[m] * (-c_rh[m] + rc / st.z[m]))
            : ((st.z[m] * c_rh[m] - rc) / st.s[m]);
        if (im.type == IN_SF) {
            const Branch &br = g.branches[im.idx];
            const auto &dh = ev.dhf[im.idx];
            rhs_bus[4 * br.fbus + 0] -= w * dh[0];
            rhs_bus[4 * br.fbus + 1] -= w * dh[1];
            rhs_bus[4 * br.tbus + 0] -= w * dh[2];
            rhs_bus[4 * br.tbus + 1] -= w * dh[3];
        } else if (im.type == IN_ST) {
            const Branch &br = g.branches[im.idx];
            const auto &dh = ev.dht[im.idx];
            rhs_bus[4 * br.fbus + 0] -= w * dh[0];
            rhs_bus[4 * br.fbus + 1] -= w * dh[1];
            rhs_bus[4 * br.tbus + 0] -= w * dh[2];
            rhs_bus[4 * br.tbus + 1] -= w * dh[3];
        } else if (im.type == IN_ANGMAX) {
            const UniqueEdge &ue = p.edges[im.idx];
            rhs_bus[4 * ue.u + 0] -= w;
            rhs_bus[4 * ue.v + 0] += w;
        } else {
            const UniqueEdge &ue = p.edges[im.idx];
            rhs_bus[4 * ue.u + 0] += w;
            rhs_bus[4 * ue.v + 0] -= w;
        }
    }

    // 5. Mask fixed coordinates
    for (int i = 0; i < nb; ++i) {
        if (p.theta_fixed[i]) rhs_bus[4 * i + 0] = 0.0;
        if (p.vm_fixed[i]) rhs_bus[4 * i + 1] = 0.0;
    }

    // 6. Solve the full bordered KKT system
    //        [ K_bus  B^T ] [ y   ]   [ rhs_bus ]
    //        [ B      -E' ] [ dz' ] = [ rz      ]
    //    by the Woodbury / Schur-complement route (K_bus * y0 = b1, S * dz' = B * y0 - b2,
    //    y = y0 - U * dz'), followed by iterative refinement on the FULL system.
    const int r = static_cast<int>(border.act_idx.size());
    Eigen::VectorXd dz_act(r), rz_vec(r);
    for (int a = 0; a < r; ++a) {
        const int m = border.act_idx[a];
        double rc = st.s[m] * st.z[m] - sigma_mu;
        if (corr_wt != 0.0 && aff) rc += corr_wt * aff->ds[m] * aff->dz[m];
        rz_vec[a] = -c_rh[m] + rc / st.z[m];
    }

    auto solve_bordered = [&](const double *b1, const Eigen::VectorXd &b2, double *y,
                              Eigen::VectorXd &dz, int inner_refine) {
        p.ldlt.solve(b1, y, inner_refine);
        if (r == 0) return;
        for (int a = 0; a < r; ++a) {
            int idx4[4], nnz = 0;
            double val4[4];
            ineq_grad_row(p, ev, border.act_idx[a], idx4, val4, nnz);
            double by = 0.0;
            for (int t = 0; t < nnz; ++t) by += val4[t] * y[idx4[t]];
            dz[a] = by - b2[a];
        }
        dz = border.S_llt.solve(dz).eval();
        Eigen::Map<Eigen::VectorXd> y_map(y, 4 * nb);
        y_map.noalias() -= border.U * dz;
    };

    solve_bordered(rhs_bus.data(), rz_vec, sol_bus.data(), dz_act, 2);

    // 6b. Iterative refinement of the full bordered system. The Schur complement S is formed
    //     from solves with the ill-conditioned K_bus and is itself ill-conditioned when active
    //     constraints are nearly redundant, so the first Woodbury solution can leave residuals
    //     far above the KKT residual the Newton step is supposed to remove. Rows 0/1 of every
    //     bus block are stationarity rows (units of the dual residual), rows 2/3 are power
    //     balance rows and border rows are inequality rows (units of the primal residual), so
    //     the stopping test is an inexact-Newton test in the natural residual units.
    {
        const double kLinEta = 1e-2;
        const double tol_d = std::max(kLinEta * ev.max_dual, 1e-9 * ev.scale_dual);
        const double tol_p = std::max(kLinEta * std::max(ev.max_eq, ev.max_rh), 1e-10);
        std::vector<double> &ky = p.kkt_ky;
        std::vector<double> &res1 = p.kkt_res;
        std::vector<double> &dy = p.kkt_dy;
        std::vector<double> &y_best = p.kkt_best;
        Eigen::VectorXd res2(r), ddz(r), dz_best(r);
        double best_score = std::numeric_limits<double>::infinity();
        const int kMaxRefine = 4;
        g_lin_refine_steps = 0;
        for (int ref = 0; ref <= kMaxRefine; ++ref) {
            p.ldlt.multiply(sol_bus.data(), ky.data());
            for (int i = 0; i < 4 * nb; ++i) res1[i] = rhs_bus[i] - ky[i];
            double res_b = 0.0;
            for (int a = 0; a < r; ++a) {
                int idx4[4], nnz = 0;
                double val4[4];
                ineq_grad_row(p, ev, border.act_idx[a], idx4, val4, nnz);
                double by = 0.0;
                for (int t = 0; t < nnz; ++t) {
                    by += val4[t] * sol_bus[idx4[t]];
                    res1[idx4[t]] -= val4[t] * dz_act[a];
                }
                res2[a] = rz_vec[a] - (by - border.e_eff[a] * dz_act[a]);
                res_b = std::max(res_b, std::abs(res2[a]));
            }
            double res_s = 0.0, res_g = 0.0;
            for (int i = 0; i < nb; ++i) {
                if (p.theta_fixed[i]) res1[4 * i + 0] = 0.0;
                if (p.vm_fixed[i]) res1[4 * i + 1] = 0.0;
                res_s = std::max({ res_s, std::abs(res1[4 * i + 0]), std::abs(res1[4 * i + 1]) });
                res_g = std::max({ res_g, std::abs(res1[4 * i + 2]), std::abs(res1[4 * i + 3]) });
            }
            const double score = std::max({ res_s / tol_d, res_g / tol_p, res_b / tol_p });
            if (ref == 0) g_lin_res0 = score;
            if (!is_fin(score) || score >= best_score) {
                // Refinement stopped contracting: restore the best iterate seen so far.
                if (ref > 0) {
                    std::memcpy(sol_bus.data(), y_best.data(), static_cast<size_t>(4 * nb) * sizeof(double));
                    dz_act = dz_best;
                }
                break;
            }
            best_score = score;
            g_lin_res = score;
            if (score <= 1.0 || ref == kMaxRefine) break;
            std::memcpy(y_best.data(), sol_bus.data(), static_cast<size_t>(4 * nb) * sizeof(double));
            dz_best = dz_act;
            solve_bordered(res1.data(), res2, dy.data(), ddz, 1);
            for (int i = 0; i < 4 * nb; ++i) sol_bus[i] += dy[i];
            dz_act += ddz;
            ++g_lin_refine_steps;
        }
    }

    // 7. Unpack bus steps & recover Vm box dual steps
    for (int i = 0; i < nb; ++i) {
        out.dva[i] = p.theta_fixed[i] ? 0.0 : sol_bus[4 * i + 0];
        out.dvm[i] = p.vm_fixed[i] ? 0.0 : sol_bus[4 * i + 1];
        out.dlam_p[i] = sol_bus[4 * i + 2];
        out.dlam_q[i] = sol_bus[4 * i + 3];
        if (!p.vm_fixed[i]) {
            double sl = st.vm[i] - g.buses[i].vmin;
            double su = g.buses[i].vmax - st.vm[i];
            double rcl = sl * st.zlv[i] - sigma_mu;
            double rcu = su * st.zuv[i] - sigma_mu;
            if (corr_wt != 0.0 && aff) {
                rcl += corr_wt * aff->dvm[i] * aff->dzlv[i];
                rcu -= corr_wt * aff->dvm[i] * aff->dzuv[i];
            }
            out.dzlv[i] = (-rcl - st.zlv[i] * out.dvm[i]) / sl;
            out.dzuv[i] = (-rcu + st.zuv[i] * out.dvm[i]) / su;
        } else {
            out.dzlv[i] = 0.0;
            out.dzuv[i] = 0.0;
        }
    }

    // 8. Recover generator steps & box dual steps
    for (int k = 0; k < ng; ++k) {
        const Gen &gn = g.gens[k];
        if (!p.pg_fixed[k]) {
            out.dpg[k] = (rhs_pg[k] + out.dlam_p[gn.bus]) / d_pg[k];
            double sl = st.pg[k] - gn.pmin_pu;
            double su = gn.pmax_pu - st.pg[k];
            double rcl = sl * st.zlp[k] - sigma_mu;
            double rcu = su * st.zup[k] - sigma_mu;
            if (corr_wt != 0.0 && aff) {
                rcl += corr_wt * aff->dpg[k] * aff->dzlp[k];
                rcu -= corr_wt * aff->dpg[k] * aff->dzup[k];
            }
            out.dzlp[k] = (-rcl - st.zlp[k] * out.dpg[k]) / sl;
            out.dzup[k] = (-rcu + st.zup[k] * out.dpg[k]) / su;
        } else {
            out.dpg[k] = 0.0; out.dzlp[k] = 0.0; out.dzup[k] = 0.0;
        }
        if (!p.qg_fixed[k]) {
            out.dqg[k] = (rhs_qg[k] + out.dlam_q[gn.bus]) / d_qg[k];
            double sl = st.qg[k] - gn.qmin_pu;
            double su = gn.qmax_pu - st.qg[k];
            double rcl = sl * st.zlq[k] - sigma_mu;
            double rcu = su * st.zuq[k] - sigma_mu;
            if (corr_wt != 0.0 && aff) {
                rcl += corr_wt * aff->dqg[k] * aff->dzlq[k];
                rcu -= corr_wt * aff->dqg[k] * aff->dzuq[k];
            }
            out.dzlq[k] = (-rcl - st.zlq[k] * out.dqg[k]) / sl;
            out.dzuq[k] = (-rcu + st.zuq[k] * out.dqg[k]) / su;
        } else {
            out.dqg[k] = 0.0; out.dzlq[k] = 0.0; out.dzuq[k] = 0.0;
        }
    }

    // 9. Recover general inequality slack & dual steps
    for (int m = 0; m < nh; ++m) {
        if (border.is_act[m]) continue;
        const IneqMeta &im = p.ineqs[m];
        double jdx = 0.0;
        if (im.type == IN_SF) {
            const Branch &br = g.branches[im.idx];
            const auto &dh = ev.dhf[im.idx];
            jdx = dh[0] * out.dva[br.fbus] + dh[1] * out.dvm[br.fbus]
                + dh[2] * out.dva[br.tbus] + dh[3] * out.dvm[br.tbus];
        } else if (im.type == IN_ST) {
            const Branch &br = g.branches[im.idx];
            const auto &dh = ev.dht[im.idx];
            jdx = dh[0] * out.dva[br.fbus] + dh[1] * out.dvm[br.fbus]
                + dh[2] * out.dva[br.tbus] + dh[3] * out.dvm[br.tbus];
        } else if (im.type == IN_ANGMAX) {
            const UniqueEdge &ue = p.edges[im.idx];
            jdx = out.dva[ue.u] - out.dva[ue.v];
        } else {
            const UniqueEdge &ue = p.edges[im.idx];
            jdx = -(out.dva[ue.u] - out.dva[ue.v]);
        }
        double dsm = -c_rh[m] - jdx;
        out.ds[m] = dsm;
        double rc = st.s[m] * st.z[m] - sigma_mu;
        if (corr_wt != 0.0 && aff) {
            rc += corr_wt * aff->ds[m] * aff->dz[m];
        }
        out.dz[m] = (-rc - st.z[m] * dsm) / st.s[m];
    }
    // Border inequalities: exact recovery WITHOUT dividing by tiny s_m!
    // Total multiplier step = border part dz' + condensed part sig_c * (B dx - rz).
    for (int a = 0; a < r; ++a) {
        const int m = border.act_idx[a];
        int idx4[4], nnz = 0;
        double val4[4];
        ineq_grad_row(p, ev, m, idx4, val4, nnz);
        double jdx = 0.0;
        for (int t = 0; t < nnz; ++t) jdx += val4[t] * sol_bus[idx4[t]];
        double dzm = dz_act[a] + border.sig_c[m] * (jdx - rz_vec[a]);
        out.dz[m] = dzm;
        double rc = st.s[m] * st.z[m] - sigma_mu;
        if (corr_wt != 0.0 && aff) rc += corr_wt * aff->ds[m] * aff->dz[m];
        out.ds[m] = (-rc - st.s[m] * dzm) / st.z[m];
    }
}

static void compute_max_steps(const OpfProblem &p, const IpmState &st, const IpmStep &step,
                              double tau, double &alpha_p, double &alpha_d) {
    const Grid &g = *p.grid;
    alpha_p = 1.0;
    alpha_d = 1.0;

    auto lim = [&](double val, double dval, double &alpha) {
        if (dval < 0.0) {
            double a = (-tau * val) / dval;
            if (a < alpha) alpha = a;
        }
    };

    for (int m = 0; m < p.nh; ++m) {
        lim(st.s[m], step.ds[m], alpha_p);
        lim(st.z[m], step.dz[m], alpha_d);
    }
    for (int i = 0; i < p.nb; ++i) {
        if (!p.vm_fixed[i]) {
            lim(st.vm[i] - g.buses[i].vmin, step.dvm[i], alpha_p);
            lim(g.buses[i].vmax - st.vm[i], -step.dvm[i], alpha_p);
            lim(st.zlv[i], step.dzlv[i], alpha_d);
            lim(st.zuv[i], step.dzuv[i], alpha_d);
        }
    }
    for (int k = 0; k < p.ng; ++k) {
        const Gen &gn = g.gens[k];
        if (!p.pg_fixed[k]) {
            lim(st.pg[k] - gn.pmin_pu, step.dpg[k], alpha_p);
            lim(gn.pmax_pu - st.pg[k], -step.dpg[k], alpha_p);
            lim(st.zlp[k], step.dzlp[k], alpha_d);
            lim(st.zup[k], step.dzup[k], alpha_d);
        }
        if (!p.qg_fixed[k]) {
            lim(st.qg[k] - gn.qmin_pu, step.dqg[k], alpha_p);
            lim(gn.qmax_pu - st.qg[k], -step.dqg[k], alpha_p);
            lim(st.zlq[k], step.dzlq[k], alpha_d);
            lim(st.zuq[k], step.dzuq[k], alpha_d);
        }
    }
    if (alpha_p < 0.0) alpha_p = 0.0;
    if (alpha_d < 0.0) alpha_d = 0.0;
}

// Fast native C++ DC Power-Flow / Merit-Order Warm Start (zero external solver, < 1 ms)
static void compute_dc_warmstart(const OpfProblem &p, std::vector<double> &va_out, std::vector<double> &pg_out) {
    const Grid &g = *p.grid;
    const int nb = p.nb, ng = p.ng;
    pg_out.resize(ng);
    va_out.assign(nb, 0.0);

    // 1. Merit-order active power dispatch matching total load + small loss estimate
    double total_pd = 0.0;
    for (int i = 0; i < nb; ++i) total_pd += g.buses[i].pd_pu + g.buses[i].gs_pu;
    double target_p = total_pd * 1.02;

    std::vector<int> order(ng);
    for (int k = 0; k < ng; ++k) order[k] = k;
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        double pa = 0.5 * (g.gens[a].pmin_pu + g.gens[a].pmax_pu);
        double pb = 0.5 * (g.gens[b].pmin_pu + g.gens[b].pmax_pu);
        double ma = 2.0 * g.gens[a].c2_pu * pa + g.gens[a].c1_pu;
        double mb = 2.0 * g.gens[b].c2_pu * pb + g.gens[b].c1_pu;
        return ma < mb;
    });

    double cur_p = 0.0;
    for (int k = 0; k < ng; ++k) {
        if (p.pg_fixed[k]) {
            pg_out[k] = g.gens[k].pmin_pu;
        } else {
            double span = g.gens[k].pmax_pu - g.gens[k].pmin_pu;
            pg_out[k] = g.gens[k].pmin_pu + 0.05 * span;
        }
        cur_p += pg_out[k];
    }
    double rem = target_p - cur_p;
    if (rem > 0.0) {
        for (int k : order) {
            if (p.pg_fixed[k]) continue;
            double hi = g.gens[k].pmax_pu - 0.05 * (g.gens[k].pmax_pu - g.gens[k].pmin_pu);
            double avail = std::max(0.0, hi - pg_out[k]);
            double add = std::min(rem, avail);
            pg_out[k] += add;
            rem -= add;
            if (rem <= 0.0) break;
        }
    }

    // 2. Solve DC power flow B_dc * va = p_inj using Eigen SimplicialLDLT (AMD)
    std::vector<Eigen::Triplet<double>> trips;
    trips.reserve(p.nl * 4 + nb);
    Eigen::VectorXd rhs = Eigen::VectorXd::Zero(nb);
    for (int i = 0; i < nb; ++i) rhs[i] = -(g.buses[i].pd_pu + g.buses[i].gs_pu);
    for (int k = 0; k < ng; ++k) rhs[g.gens[k].bus] += pg_out[k];

    std::vector<double> diag(nb, 1e-6);
    for (const auto &br : g.branches) {
        double x = br.x;
        if (std::abs(x) < 1e-8) x = (x >= 0.0 ? 1e-8 : -1e-8);
        double bij = 1.0 / (std::abs(x) * br.tap);
        diag[br.fbus] += bij;
        diag[br.tbus] += bij;
        if (!p.theta_fixed[br.fbus] && !p.theta_fixed[br.tbus]) {
            trips.emplace_back(br.fbus, br.tbus, -bij);
            trips.emplace_back(br.tbus, br.fbus, -bij);
        }
        double psh = -bij * br.shift_rad;
        rhs[br.fbus] -= psh;
        rhs[br.tbus] += psh;
    }
    for (int i = 0; i < nb; ++i) {
        if (p.theta_fixed[i]) {
            trips.emplace_back(i, i, 1.0);
            rhs[i] = 0.0;
        } else {
            trips.emplace_back(i, i, diag[i]);
        }
    }
    Eigen::SparseMatrix<double> B(nb, nb);
    B.setFromTriplets(trips.begin(), trips.end());
    B.makeCompressed();

    Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> chol;
    chol.compute(B);
    if (chol.info() == Eigen::Success) {
        Eigen::VectorXd sol = chol.solve(rhs);
        if (chol.info() == Eigen::Success) {
            for (int i = 0; i < nb; ++i) {
                double v = p.theta_fixed[i] ? 0.0 : sol[i];
                if (is_fin(v)) va_out[i] = std::clamp(v, -1.2, 1.2);
            }
        }
    }
}

enum InitMode {
    INIT_FLAT = 0,
    INIT_DC_MEHROTRA = 1,
    INIT_FLAT_LAM_AP = 2,
    INIT_VHIGH_MONOTONE = 3,
    INIT_VMID_MONOTONE = 4
};

static inline bool is_monotone_mode(InitMode mode) {
    return mode == INIT_VHIGH_MONOTONE || mode == INIT_VMID_MONOTONE;
}

// v_target > 0: uniform target voltage; v_target <= 0: per-bus midpoint of [vmin, vmax].
static void smooth_initial_vm_va(const OpfProblem &p, IpmState &st, double v_target, bool solve_shift_va) {
    const Grid &g = *p.grid;
    const int nb = p.nb;

    // 1. Uniform interior voltage start clamped to [vmin, vmax]
    std::vector<double> v0(nb);
    for (int i = 0; i < nb; ++i) {
        const Bus &b = g.buses[i];
        if (p.vm_fixed[i]) {
            st.vm[i] = b.vmin;
        } else {
            double margin = 0.05 * (b.vmax - b.vmin);
            const double vt_i = (v_target > 0.0) ? v_target : 0.5 * (b.vmin + b.vmax);
            st.vm[i] = std::clamp(vt_i, b.vmin + margin, b.vmax - margin);
        }
        if (st.vm[i] <= 0.0) st.vm[i] = 1.0;
        v0[i] = st.vm[i];
    }

    // 2. Exact sparse SPD tap-aware voltage smoothing across low-impedance lines & transformers
    //    Solves: min sum_l w_l * (Vm_f / tap - Vm_t)^2 + alpha * sum_i (Vm_i - v0_i)^2
    {
        std::vector<Eigen::Triplet<double>> vtrips;
        vtrips.reserve(p.nl * 4 + nb);
        Eigen::VectorXd vrhs(nb);
        std::vector<double> vdiag(nb, 1.0);
        for (int i = 0; i < nb; ++i) vrhs[i] = 1.0 * v0[i];
        for (const auto &br : g.branches) {
            double z2 = br.r * br.r + br.x * br.x;
            double w = std::clamp(1.0 / std::max(z2, 1e-8), 0.1, 1e6);
            double inv_t = 1.0 / br.tap;
            vdiag[br.fbus] += w * inv_t * inv_t;
            vdiag[br.tbus] += w;
            vtrips.emplace_back(br.fbus, br.tbus, -w * inv_t);
            vtrips.emplace_back(br.tbus, br.fbus, -w * inv_t);
        }
        for (int i = 0; i < nb; ++i) vtrips.emplace_back(i, i, vdiag[i]);
        Eigen::SparseMatrix<double> Lv(nb, nb);
        Lv.setFromTriplets(vtrips.begin(), vtrips.end());
        Lv.makeCompressed();
        Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> vchol;
        vchol.compute(Lv);
        if (vchol.info() == Eigen::Success) {
            Eigen::VectorXd vsol = vchol.solve(vrhs);
            if (vchol.info() == Eigen::Success) {
                for (int i = 0; i < nb; ++i) {
                    if (p.vm_fixed[i]) continue;
                    const Bus &b = g.buses[i];
                    double margin = 0.02 * (b.vmax - b.vmin);
                    double vi = vsol[i];
                    if (is_fin(vi)) st.vm[i] = std::clamp(vi, b.vmin + margin, b.vmax - margin);
                }
            }
        }
    }

    // 3. Phase-shift cancellation on bus angles (if any phase-shifting transformers exist)
    if (!solve_shift_va) return;
    bool has_shift = false;
    for (const auto &br : g.branches) {
        if (std::abs(br.shift_rad) > 1e-6) { has_shift = true; break; }
    }
    if (!has_shift) return;

    std::vector<Eigen::Triplet<double>> trips;
    trips.reserve(p.nl * 4 + nb);
    Eigen::VectorXd rhs = Eigen::VectorXd::Zero(nb);
    std::vector<double> diag(nb, 1e-6);
    for (const auto &br : g.branches) {
        double x = br.x;
        if (std::abs(x) < 1e-8) x = (x >= 0.0 ? 1e-8 : -1e-8);
        double bij = 1.0 / (std::abs(x) * br.tap);
        diag[br.fbus] += bij;
        diag[br.tbus] += bij;
        if (!p.theta_fixed[br.fbus] && !p.theta_fixed[br.tbus]) {
            trips.emplace_back(br.fbus, br.tbus, -bij);
            trips.emplace_back(br.tbus, br.fbus, -bij);
        }
        // Zero-flow phase shift balance: bij * (va_f - va_t - shift) = 0 => bij*(va_f - va_t) = bij*shift
        double psh = bij * br.shift_rad;
        rhs[br.fbus] += psh;
        rhs[br.tbus] -= psh;
    }
    for (int i = 0; i < nb; ++i) {
        if (p.theta_fixed[i]) {
            trips.emplace_back(i, i, 1.0);
            rhs[i] = 0.0;
        } else {
            trips.emplace_back(i, i, diag[i]);
        }
    }
    Eigen::SparseMatrix<double> B(nb, nb);
    B.setFromTriplets(trips.begin(), trips.end());
    B.makeCompressed();
    Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> chol;
    chol.compute(B);
    if (chol.info() == Eigen::Success) {
        Eigen::VectorXd sol = chol.solve(rhs);
        if (chol.info() == Eigen::Success) {
            for (int i = 0; i < nb; ++i) {
                double v = p.theta_fixed[i] ? 0.0 : sol[i];
                if (is_fin(v)) st.va[i] = std::clamp(v, -1.5, 1.5);
            }
        }
    }
}

static void init_ipm_state(const OpfProblem &p, IpmState &st, InitMode mode) {
    const Grid &g = *p.grid;
    st.alloc(p);

    if (mode == INIT_DC_MEHROTRA) {
        compute_dc_warmstart(p, st.va, st.pg);
        smooth_initial_vm_va(p, st, 1.0, false);
    } else {
        for (int i = 0; i < p.nb; ++i) st.va[i] = 0.0;
        for (int k = 0; k < p.ng; ++k) {
            st.pg[k] = p.pg_fixed[k] ? g.gens[k].pmin_pu : 0.5 * (g.gens[k].pmin_pu + g.gens[k].pmax_pu);
        }
        double vt = (mode == INIT_VHIGH_MONOTONE) ? 1.04 : ((mode == INIT_VMID_MONOTONE) ? -1.0 : 1.0);
        smooth_initial_vm_va(p, st, vt, true);
    }

    for (int k = 0; k < p.ng; ++k) {
        const Gen &gn = g.gens[k];
        if (p.qg_fixed[k]) {
            st.qg[k] = gn.qmin_pu;
        } else {
            st.qg[k] = 0.5 * (gn.qmin_pu + gn.qmax_pu);
        }
        if (!p.pg_fixed[k]) {
            double margin = std::min(0.05 * (gn.pmax_pu - gn.pmin_pu), 0.1);
            st.pg[k] = std::clamp(st.pg[k], gn.pmin_pu + margin, gn.pmax_pu - margin);
        }
    }

    double z0 = is_monotone_mode(mode) ? 2.0 : 1.0;
    for (int i = 0; i < p.nb; ++i) {
        if (!p.vm_fixed[i]) { st.zlv[i] = z0; st.zuv[i] = z0; }
    }
    for (int k = 0; k < p.ng; ++k) {
        if (!p.pg_fixed[k]) { st.zlp[k] = z0; st.zup[k] = z0; }
        if (!p.qg_fixed[k]) { st.zlq[k] = z0; st.zuq[k] = z0; }
    }

    EvalCache ev;
    ev.alloc(p);
    evaluate_state(p, st, ev);
    for (int m = 0; m < p.nh; ++m) {
        double sm = (ev.h[m] <= 0.0) ? std::max(-ev.h[m], 0.25) : std::max(1.0, 2.0 * ev.h[m]);
        st.s[m] = sm;
        st.z[m] = std::clamp(z0 / sm, 1e-4, z0);
    }
}

static bool g_verbose = false;

static bool run_ipm_attempt(OpfProblem &p, IpmState &st, InitMode mode,
                            int max_iter, double deadline_ms,
                            int &iters_used, int &inertia_iters, std::string &fail_code,
                            EvalCache &ev_final) {
    const Grid &g = *p.grid;
    const int nb = p.nb, ng = p.ng, nh = p.nh;
    const int target_pos = 2 * nb;
    const int target_neg = 2 * nb;

    init_ipm_state(p, st, mode);

    EvalCache ev, ev_try;
    ev.alloc(p);
    ev_try.alloc(p);

    IpmState st_try;
    st_try.alloc(p);

    IpmStep aff, step, step_soc;
    aff.alloc(p);
    step.alloc(p);
    step_soc.alloc(p);
    ConstraintResidual c_soc;

    std::vector<double> d_pg(ng), d_qg(ng);
    std::vector<double> rhs_bus(4 * nb), sol_bus(4 * nb);
    std::vector<double> rhs_pg(ng), rhs_qg(ng);

    const bool monotone_mode = is_monotone_mode(mode);
    const bool use_primal_lam_step = (mode == INIT_DC_MEHROTRA || mode == INIT_FLAT_LAM_AP || monotone_mode);
    double mu_bar = 0.1;
    double delta_w_last = 0.0;

    // Filter pairs (theta_l1, phi_mu) for monotone/safeguarded line search
    std::vector<std::pair<double, double>> filter;
    filter.reserve(128);

    const double tol_eq = 1e-8;
    const double tol_ineq = 1e-8;
    const double tol_dual = 1e-7;
    const double tol_mu = 1e-8;
    const double tol_comp = 1e-7;
    int accept_streak = 0;

    iters_used = 0;
    inertia_iters = 0;
    fail_code = "NODALIS-MAX-ITER";

    for (int it = 1; it <= max_iter; ++it) {
        if (now_ms() > deadline_ms) {
            fail_code = "NODALIS-TIMEOUT";
            break;
        }
        iters_used = it;
        evaluate_state(p, st, ev);

        double prim_inf = std::max(ev.max_eq, ev.max_rh);
        if (!is_fin(prim_inf) || !is_fin(ev.rel_dual) || !is_fin(ev.mu) ||
            prim_inf > 1e12 || ev.mu > 1e14) {
            fail_code = "NODALIS-DIVERGED";
            break;
        }

        if (g_verbose) {
            std::fprintf(stderr, "[mode=%d it=%3d] cost=%.4f eq=%.2e rh=%.2e dual=%.2e mu=%.2e mcomp=%.2e dw=%.1e dc=%.1e\n",
                         static_cast<int>(mode), it, ev.f_raw, ev.max_eq, ev.max_rh, ev.rel_dual, ev.mu, ev.max_comp, delta_w_last, 0.0);
        }

        if (ev.max_eq <= tol_eq && ev.max_ineq <= tol_ineq &&
            ev.rel_dual <= tol_dual && ev.mu <= tol_mu && ev.max_comp <= tol_comp) {
            ev_final = ev;
            fail_code = "OK";
            return true;
        }
        // Ipopt-equivalent acceptable_tol=1e-6 / acceptable_iter=5 with ultra-tight 1e-9 primal/mu gate
        if (ev.max_eq <= 1e-9 && ev.max_ineq <= 1e-9 &&
            ev.rel_dual <= 1e-6 && ev.mu <= 1e-9 && ev.max_comp <= 1e-8) {
            ++accept_streak;
            if (accept_streak >= 5) {
                ev_final = ev;
                fail_code = "OK";
                return true;
            }
        } else {
            accept_streak = 0;
        }

        // Update monotone barrier parameter if in monotone mode
        if (monotone_mode) {
            double e_mu = std::max({ prim_inf, ev.rel_dual, ev.max_comp });
            if (it == 1) {
                mu_bar = std::clamp(0.1 * ev.mu, 1e-2, 1.0);
            } else if (e_mu <= 10.0 * mu_bar || (prim_inf <= 1e-5 && ev.rel_dual <= 1e-4 && ev.mu <= 2.0 * mu_bar)) {
                mu_bar = std::max(1e-10, std::min(0.2 * mu_bar, std::pow(mu_bar, 1.5)));
                filter.clear();
            }
        }

        // Select tight branch inequalities for exact uncondensed Woodbury border (eliminates 1e10-1e10 cancellation!)
        ActiveBorder border;
        border.select(p, st, 1e5, 512);
        border.set_condensed_weights(p, ev);

        // Inertia-corrected sparse 4x4 block LDL^T + exact Woodbury Schur complement
        double dw = 0.0;
        double dc = 0.0;
        bool fact_ok = false;
        const double dw_min = 1e-20;
        for (int att = 0; att < 24; ++att) {
            assemble_reduced_kkt(p, st, ev, dw, dc, d_pg, d_qg, &border);
            FactorResult fr = p.ldlt.factor(1e-13);
            if (g_verbose && it >= 18 && it <= 25 && mode == INIT_FLAT) {
                std::fprintf(stderr, "   [att=%d r=%zu dw=%.1e dc=%.1e] ok=%d pos=%d/%d neg=%d/%d minpiv=%.2e\n",
                             att, border.act_idx.size(), dw, dc, fr.ok ? 1 : 0, fr.n_pos, target_pos, fr.n_neg, target_neg, fr.min_abs_pivot);
            }
            if (fr.ok && fr.n_pos == target_pos && fr.n_neg == target_neg) {
                if (border.build_schur(p, st, ev, dc)) {
                    fact_ok = true;
                    break;
                }
            }
            if (!fr.ok || fr.n_neg < target_neg || !border.ok) {
                if (dc == 0.0) dc = 1e-8 * std::pow(std::max(ev.mu, 1e-12), 0.25);
                else dc = std::min(dc * 10.0, 1e-2);
            }
            if (dw == 0.0) {
                dw = (delta_w_last > 0.0) ? std::max(dw_min, delta_w_last / 3.0) : 1e-4;
            } else {
                dw *= (delta_w_last > 0.0 ? 4.0 : 6.0);
            }
            if (dw > 1e12) break;
        }
        if (!fact_ok) {
            fail_code = "NODALIS-INERTIA-FAIL";
            break;
        }
        if (dw > 0.0) ++inertia_iters;
        delta_w_last = dw;

        double target_sigma_mu = 0.0;
        if (!monotone_mode) {
            // Mehrotra Predictor-Corrector
            solve_kkt_step(p, st, ev, d_pg, d_qg, border, 0.0, 0.0, nullptr,
                           rhs_bus, sol_bus, rhs_pg, rhs_qg, aff);
            double ap_aff = 1.0, ad_aff = 1.0;
            compute_max_steps(p, st, aff, 1.0, ap_aff, ad_aff);

            // Compute mu_aff
            double mu_aff_sum = 0.0;
            for (int m = 0; m < nh; ++m) {
                double sa = st.s[m] + ap_aff * aff.ds[m];
                double za = st.z[m] + ad_aff * aff.dz[m];
                if (sa > 0.0 && za > 0.0) mu_aff_sum += sa * za;
            }
            for (int i = 0; i < nb; ++i) {
                if (!p.vm_fixed[i]) {
                    double sl = (st.vm[i] - g.buses[i].vmin) + ap_aff * aff.dvm[i];
                    double su = (g.buses[i].vmax - st.vm[i]) - ap_aff * aff.dvm[i];
                    double zl = st.zlv[i] + ad_aff * aff.dzlv[i];
                    double zu = st.zuv[i] + ad_aff * aff.dzuv[i];
                    if (sl > 0.0 && zl > 0.0) mu_aff_sum += sl * zl;
                    if (su > 0.0 && zu > 0.0) mu_aff_sum += su * zu;
                }
            }
            for (int k = 0; k < ng; ++k) {
                const Gen &gn = g.gens[k];
                if (!p.pg_fixed[k]) {
                    double sl = (st.pg[k] - gn.pmin_pu) + ap_aff * aff.dpg[k];
                    double su = (gn.pmax_pu - st.pg[k]) - ap_aff * aff.dpg[k];
                    double zl = st.zlp[k] + ad_aff * aff.dzlp[k];
                    double zu = st.zup[k] + ad_aff * aff.dzup[k];
                    if (sl > 0.0 && zl > 0.0) mu_aff_sum += sl * zl;
                    if (su > 0.0 && zu > 0.0) mu_aff_sum += su * zu;
                }
                if (!p.qg_fixed[k]) {
                    double sl = (st.qg[k] - gn.qmin_pu) + ap_aff * aff.dqg[k];
                    double su = (gn.qmax_pu - st.qg[k]) - ap_aff * aff.dqg[k];
                    double zl = st.zlq[k] + ad_aff * aff.dzlq[k];
                    double zu = st.zuq[k] + ad_aff * aff.dzuq[k];
                    if (sl > 0.0 && zl > 0.0) mu_aff_sum += sl * zl;
                    if (su > 0.0 && zu > 0.0) mu_aff_sum += su * zu;
                }
            }
            double mu_aff = (ev.n_comp > 0) ? (mu_aff_sum / static_cast<double>(ev.n_comp)) : 0.0;
            double ratio = (ev.mu > 0.0) ? std::clamp(mu_aff / ev.mu, 0.0, 1.0) : 0.1;
            double sigma = std::clamp(ratio * ratio * ratio, 1e-4, 0.5);
            if (prim_inf > 1e-2 && sigma < 0.1) sigma = 0.1;
            // In non-convex regions (dw > 0 while far from optimum), avoid premature barrier collapse
            if (dw > 0.0 && ev.mu > 1e-3 && sigma < 0.25) sigma = 0.25;
            target_sigma_mu = std::max(sigma * ev.mu, 1e-10);
            if (prim_inf > 1e-5) {
                double res_floor = 1e-4 * std::min(1.0, prim_inf);
                if (res_floor > target_sigma_mu) target_sigma_mu = res_floor;
            }

            double corr_wt = (ap_aff > 0.1 && ad_aff > 0.1) ? 1.0 : 0.0;
            solve_kkt_step(p, st, ev, d_pg, d_qg, border, target_sigma_mu, corr_wt, &aff,
                           rhs_bus, sol_bus, rhs_pg, rhs_qg, step);
        } else {
            // Monotone barrier step (Ipopt-style)
            target_sigma_mu = mu_bar;
            solve_kkt_step(p, st, ev, d_pg, d_qg, border, mu_bar, 0.0, nullptr,
                           rhs_bus, sol_bus, rhs_pg, rhs_qg, step);
        }

        // Fraction-to-boundary step lengths
        double tau = std::clamp(1.0 - std::min(ev.mu, target_sigma_mu), 0.99, 0.995);
        double ap_max = 1.0, ad_max = 1.0;
        compute_max_steps(p, st, step, tau, ap_max, ad_max);

        // Safeguard extreme angle step (> 1.2 rad in one jump can flip cosine sign)
        double max_dva = 0.0;
        for (int i = 0; i < nb; ++i) max_dva = std::max(max_dva, std::abs(step.dva[i]));
        if (ap_max * max_dva > 1.2) {
            ap_max = 1.2 / max_dva;
        }

        // Backtracking line search (filter in monotone mode, merit/infeasibility safeguard in Mehrotra)
        double ap = ap_max;
        double cur_phi = compute_barrier_phi(p, st, ev.f_scaled, target_sigma_mu);
        double cur_theta = ev.theta_l1;

        auto apply_trial = [&](const IpmStep &step, double a_p, double a_d) {
            // Tier 0 uses classical Mehrotra coupled dual step (a_d);
            // Fallback tiers use Ipopt Eq. 14 primal-coupled equality multiplier step (a_p).
            const double a_lam = use_primal_lam_step ? a_p : a_d;
            for (int i = 0; i < nb; ++i) {
                st_try.va[i] = p.theta_fixed[i] ? 0.0 : (st.va[i] + a_p * step.dva[i]);
                st_try.vm[i] = p.vm_fixed[i] ? g.buses[i].vmin : (st.vm[i] + a_p * step.dvm[i]);
                st_try.lam_p[i] = st.lam_p[i] + a_lam * step.dlam_p[i];
                st_try.lam_q[i] = st.lam_q[i] + a_lam * step.dlam_q[i];
                st_try.zlv[i] = p.vm_fixed[i] ? 0.0 : std::max(1e-16, st.zlv[i] + a_d * step.dzlv[i]);
                st_try.zuv[i] = p.vm_fixed[i] ? 0.0 : std::max(1e-16, st.zuv[i] + a_d * step.dzuv[i]);
            }
            for (int k = 0; k < ng; ++k) {
                st_try.pg[k] = p.pg_fixed[k] ? g.gens[k].pmin_pu : (st.pg[k] + a_p * step.dpg[k]);
                st_try.qg[k] = p.qg_fixed[k] ? g.gens[k].qmin_pu : (st.qg[k] + a_p * step.dqg[k]);
                st_try.zlp[k] = p.pg_fixed[k] ? 0.0 : std::max(1e-16, st.zlp[k] + a_d * step.dzlp[k]);
                st_try.zup[k] = p.pg_fixed[k] ? 0.0 : std::max(1e-16, st.zup[k] + a_d * step.dzup[k]);
                st_try.zlq[k] = p.qg_fixed[k] ? 0.0 : std::max(1e-16, st.zlq[k] + a_d * step.dzlq[k]);
                st_try.zuq[k] = p.qg_fixed[k] ? 0.0 : std::max(1e-16, st.zuq[k] + a_d * step.dzuq[k]);
            }
            for (int m = 0; m < nh; ++m) {
                st_try.s[m] = std::max(1e-16, st.s[m] + a_p * step.ds[m]);
                st_try.z[m] = std::max(1e-16, st.z[m] + a_d * step.dz[m]);
            }
        };

        bool accepted = false;
        int soc_used = 0;
        double ad = ad_max;
        for (int bt = 0; bt < 14; ++bt) {
            double ad_try = (bt == 0) ? ad : std::min(ad, std::max(ap, 0.25 * ad));
            apply_trial(step, ap, ad_try);
            evaluate_state(p, st_try, ev_try);
            double new_theta = ev_try.theta_l1;
            double new_phi = compute_barrier_phi(p, st_try, ev_try.f_scaled, target_sigma_mu);

            if (!is_fin(new_theta) || !is_fin(new_phi)) {
                ap *= 0.5;
                continue;
            }
            if (!monotone_mode) {
                // Safeguarded Mehrotra acceptance: never allow catastrophic blowup of primal feasibility
                bool no_blowup = (new_theta <= std::max(1e-5, 2.5 * cur_theta));
                bool ok = (new_theta <= 0.99 * cur_theta) ||
                          (no_blowup && new_phi <= cur_phi + 1e-4 * std::abs(cur_phi) + 1e-4) ||
                          (new_theta <= 1e-6);
                if (ok) {
                    accepted = true;
                    break;
                }
            } else {
                // Wächter-Biegler filter check
                bool in_filter = false;
                for (const auto &fp : filter) {
                    if (new_theta >= (1.0 - 1e-5) * fp.first && new_phi >= fp.second - 1e-5 * fp.first) {
                        in_filter = true;
                        break;
                    }
                }
                if (!in_filter && (new_theta <= (1.0 - 1e-5) * cur_theta || new_phi <= cur_phi - 1e-5 * cur_theta)) {
                    if (new_phi > cur_phi - 1e-5 * cur_theta) {
                        filter.emplace_back(cur_theta, cur_phi);
                    }
                    accepted = true;
                    break;
                }

                // Second-order correction (Waechter & Biegler 2006, Sec. 2.4; Ipopt max_soc = 4).
                // When the FIRST trial step is rejected because the constraint violation grew, the
                // rejection is typically caused by the curvature of the constraints along a long
                // tangential step (Maratos effect), not by a bad direction. Re-solve the same
                // factored KKT system with c_soc = alpha * c(x_k) + c(x_k + alpha * d): the
                // corrected step removes the second-order constraint error. Without it the filter
                // can only accept ever smaller fractions of the Newton step and the iteration
                // stalls next to the solution.
                if (bt == 0 && new_theta >= cur_theta) {
                    const double kappa_soc = 0.99;
                    const int max_soc = 4;
                    c_soc.gp.resize(nb); c_soc.gq.resize(nb); c_soc.rh.resize(nh);
                    for (int i = 0; i < nb; ++i) {
                        c_soc.gp[i] = ap * ev.gp[i] + ev_try.gp[i];
                        c_soc.gq[i] = ap * ev.gq[i] + ev_try.gq[i];
                    }
                    for (int m = 0; m < nh; ++m) c_soc.rh[m] = ap * ev.rh[m] + ev_try.rh[m];
                    // As in the Ipopt implementation, every further correction must reduce the
                    // violation of the PREVIOUS trial point by the factor kappa_soc.
                    double theta_old_soc = new_theta;
                    for (int ps = 0; ps < max_soc; ++ps) {
                        solve_kkt_step(p, st, ev, d_pg, d_qg, border, mu_bar, 0.0, nullptr,
                                       rhs_bus, sol_bus, rhs_pg, rhs_qg, step_soc, &c_soc);
                        double ap_s = 1.0, ad_s = 1.0;
                        compute_max_steps(p, st, step_soc, tau, ap_s, ad_s);
                        double max_dva_s = 0.0;
                        for (int i = 0; i < nb; ++i) max_dva_s = std::max(max_dva_s, std::abs(step_soc.dva[i]));
                        if (ap_s * max_dva_s > 1.2) ap_s = 1.2 / max_dva_s;
                        apply_trial(step_soc, ap_s, ad_s);
                        evaluate_state(p, st_try, ev_try);
                        const double th_s = ev_try.theta_l1;
                        const double ph_s = compute_barrier_phi(p, st_try, ev_try.f_scaled, target_sigma_mu);
                        if (!is_fin(th_s) || !is_fin(ph_s)) break;
                        bool in_filter_s = false;
                        for (const auto &fp : filter) {
                            if (th_s >= (1.0 - 1e-5) * fp.first && ph_s >= fp.second - 1e-5 * fp.first) {
                                in_filter_s = true;
                                break;
                            }
                        }
                        if (in_filter_s) break;
                        ++soc_used;
                        if (th_s <= (1.0 - 1e-5) * cur_theta || ph_s <= cur_phi - 1e-5 * cur_theta) {
                            if (ph_s > cur_phi - 1e-5 * cur_theta) {
                                filter.emplace_back(cur_theta, cur_phi);
                            }
                            accepted = true;
                            ap = ap_s;
                            break;
                        }
                        if (th_s > kappa_soc * theta_old_soc) break;
                        for (int i = 0; i < nb; ++i) {
                            c_soc.gp[i] = ap_s * c_soc.gp[i] + ev_try.gp[i];
                            c_soc.gq[i] = ap_s * c_soc.gq[i] + ev_try.gq[i];
                        }
                        for (int m = 0; m < nh; ++m) c_soc.rh[m] = ap_s * c_soc.rh[m] + ev_try.rh[m];
                        theta_old_soc = th_s;
                    }
                    if (accepted) break;
                }
            }
            ap *= 0.5;
        }
        if (!accepted) {
            // Take minimal safeguarded step to avoid hard freeze
            ap = std::max(ap, 1e-4 * ap_max);
            apply_trial(step, ap, std::min(ad_max, std::max(ap, 0.1 * ad_max)));
        }

        if (g_verbose) {
            double mdva = 0.0, mdvm = 0.0, mdpg = 0.0, mdqg = 0.0, mdl = 0.0;
            for (int i = 0; i < nb; ++i) {
                mdva = std::max(mdva, std::abs(step.dva[i]));
                mdvm = std::max(mdvm, std::abs(step.dvm[i]));
                mdl = std::max({ mdl, std::abs(step.dlam_p[i]), std::abs(step.dlam_q[i]) });
            }
            for (int k = 0; k < ng; ++k) {
                mdpg = std::max(mdpg, std::abs(step.dpg[k]));
                mdqg = std::max(mdqg, std::abs(step.dqg[k]));
            }
            std::fprintf(stderr, "   step it=%d tmu=%.2e dw=%.1e dc=%.1e r=%zu lin=%.1e>%.1e(%d) apmax=%.3e admax=%.3e ap=%.3e acc=%d soc=%d |dva|=%.1e |dvm|=%.1e |dpg|=%.1e |dqg|=%.1e |dlam|=%.1e theta=%.3e\n",
                         it, target_sigma_mu, dw, dc, border.act_idx.size(), g_lin_res0, g_lin_res, g_lin_refine_steps,
                         ap_max, ad_max, ap, accepted ? 1 : 0, soc_used, mdva, mdvm, mdpg, mdqg, mdl, cur_theta);
        }

        st.va.swap(st_try.va); st.vm.swap(st_try.vm);
        st.pg.swap(st_try.pg); st.qg.swap(st_try.qg);
        st.lam_p.swap(st_try.lam_p); st.lam_q.swap(st_try.lam_q);
        st.s.swap(st_try.s); st.z.swap(st_try.z);
        st.zlv.swap(st_try.zlv); st.zuv.swap(st_try.zuv);
        st.zlp.swap(st_try.zlp); st.zup.swap(st_try.zup);
        st.zlq.swap(st_try.zlq); st.zuq.swap(st_try.zuq);

        // kappa_sigma primal-dual safeguard (Ipopt Section 2.1, kappa_sigma=1e10)
        // Prevents dual bound multipliers from freezing at 1e-16 or exploding relative to mu/s
        const double mu_ref = std::max(target_sigma_mu, 1e-12);
        const double ks = 1e10;
        auto clamp_z = [&](double sl, double &zv) {
            double lo = mu_ref / (ks * sl);
            double hi = (ks * mu_ref) / sl;
            if (zv < lo) zv = lo;
            else if (zv > hi) zv = hi;
        };
        for (int m = 0; m < nh; ++m) clamp_z(st.s[m], st.z[m]);
        for (int i = 0; i < nb; ++i) {
            if (!p.vm_fixed[i]) {
                clamp_z(st.vm[i] - g.buses[i].vmin, st.zlv[i]);
                clamp_z(g.buses[i].vmax - st.vm[i], st.zuv[i]);
            }
        }
        for (int k = 0; k < ng; ++k) {
            const Gen &gn = g.gens[k];
            if (!p.pg_fixed[k]) {
                clamp_z(st.pg[k] - gn.pmin_pu, st.zlp[k]);
                clamp_z(gn.pmax_pu - st.pg[k], st.zup[k]);
            }
            if (!p.qg_fixed[k]) {
                clamp_z(st.qg[k] - gn.qmin_pu, st.zlq[k]);
                clamp_z(gn.qmax_pu - st.qg[k], st.zuq[k]);
            }
        }

        // Detect dual blowup on provably infeasible nonlinear problems
        double max_z = 0.0;
        for (int m = 0; m < nh; ++m) max_z = std::max(max_z, st.z[m]);
        for (int i = 0; i < nb; ++i) max_z = std::max({ max_z, std::abs(st.lam_p[i]), std::abs(st.lam_q[i]) });
        if (max_z > 1e11 && prim_inf > 1e-3 && it > 35) {
            fail_code = "NODALIS-INFEASIBLE-DETECTED";
            break;
        }
        // Early bailout of an adaptive (Mehrotra) attempt if primal feasibility is still huge after 80 iterations
        if (!monotone_mode && it >= 80 && prim_inf > 1.0) {
            fail_code = "NODALIS-STALLED";
            break;
        }
    }

    evaluate_state(p, st, ev_final);
    return false;
}

static SolveResult solve_grid(const Grid &g, double timeout_s) {
    SolveResult sr;
    const double t_sym0 = now_ms();
    OpfProblem prob;
    std::string err_code;
    if (!prob.build(g, err_code)) {
        sr.converged = false;
        sr.status = "REJECTED";
        sr.code = err_code;
        sr.symbolic_ms = now_ms() - t_sym0;
        return sr;
    }
    sr.symbolic_ms = now_ms() - t_sym0;
    sr.nnz_L_blocks = prob.ldlt.L_col_ptr[prob.nb];

    const double t_solve0 = now_ms();
    const double deadline = t_solve0 + timeout_s * 1000.0;

    IpmState st;
    EvalCache ev_fin;
    ev_fin.alloc(prob);

    // Attempt order (v3): the monotone Fiacco-McCormick barrier strategy with the filter line
    // search and second-order correction is the only strategy with a globalization safeguard
    // on the barrier parameter, so it runs first, from two different voltage starts (1.04 pu and
    // the per-bus midpoint of the voltage bounds). Two adaptive Mehrotra predictor-corrector
    // attempts (no safeguard on the barrier parameter) are kept as fallbacks: the flat start and
    // the DC power-flow warm start (a different initial point). Every cap is a v2 value and the
    // total iteration budget equals the v2 total: 250 + 250 + 200 + 180 = 880
    // (v2: 200 + 180 + 250 + 250 = 880). The flat-start primal-coupled Mehrotra attempt of v2
    // (INIT_FLAT_LAM_AP) is not scheduled.
    const std::array<std::pair<InitMode, int>, 4> schedule = {{
        { INIT_VHIGH_MONOTONE, 250 },
        { INIT_VMID_MONOTONE, 250 },
        { INIT_FLAT, 200 },
        { INIT_DC_MEHROTRA, 180 },
    }};

    std::string last_code = "NODALIS-MAX-ITER";
    int total_iters = 0;
    bool has_best = false;
    double best_cost = std::numeric_limits<double>::infinity();
    IpmState best_st;
    EvalCache best_ev;
    PhysCheck best_pc;

    for (size_t a = 0; a < schedule.size(); ++a) {
        if (now_ms() > deadline) {
            if (!has_best) last_code = "NODALIS-TIMEOUT";
            break;
        }
        sr.attempts = static_cast<int>(a) + 1;
        int it_a = 0, in_a = 0;
        std::string c_a;
        bool conv_a = run_ipm_attempt(prob, st, schedule[a].first, schedule[a].second,
                                      deadline, it_a, in_a, c_a, ev_fin);
        total_iters += it_a;
        if (!has_best) last_code = c_a;
        if (g_verbose) std::fprintf(stderr, ">>> attempt=%zu it=%d inertia_it=%d conv=%d cost=%.4f\n", a, it_a, in_a, conv_a ? 1 : 0, ev_fin.f_raw);
        if (conv_a) {
            PhysCheck pc = verify_physics(g, st.vm, st.va, st.pg, st.qg);
            if (pc.ok_1e7) {
                if (!has_best || pc.obj_cost < best_cost) {
                    has_best = true;
                    best_cost = pc.obj_cost;
                    best_st = st;
                    best_ev = ev_fin;
                    best_pc = pc;
                }
                // Principled non-convexity check (rule unchanged from v2): if the first attempt
                // converged cleanly without heavy non-convex inertia corrections, accept
                // immediately (zero overhead). If it navigated strong non-convexity
                // (inertia_iters >= 12), run ONE complementary attempt (the next schedule entry,
                // the monotone run from the bound-midpoint start) and keep the cheaper certified
                // solution.
                if (a == 0 && in_a >= 12 && (deadline - now_ms()) > 2000.0) {
                    continue;
                }
                break;
            }
            if (!has_best) last_code = "NODALIS-VERIFY-FAIL";
        }
        if (has_best) break;
    }

    sr.solve_ms = now_ms() - t_solve0;
    sr.iterations = total_iters;
    if (has_best) {
        sr.max_eq = best_ev.max_eq;
        sr.max_ineq = best_ev.max_ineq;
        sr.rel_dual = best_ev.rel_dual;
        sr.mu = best_ev.mu;
        sr.vm = best_st.vm;
        sr.va = best_st.va;
        sr.pg = best_st.pg;
        sr.qg = best_st.qg;
        sr.phys = best_pc;
        sr.obj_cost = best_pc.obj_cost;
        sr.converged = true;
        sr.status = "CONVERGED";
        sr.code = "OK";
    } else {
        sr.max_eq = ev_fin.max_eq;
        sr.max_ineq = ev_fin.max_ineq;
        sr.rel_dual = ev_fin.rel_dual;
        sr.mu = ev_fin.mu;
        sr.vm = st.vm;
        sr.va = st.va;
        sr.pg = st.pg;
        sr.qg = st.qg;
        sr.phys = verify_physics(g, st.vm, st.va, st.pg, st.qg);
        sr.obj_cost = sr.phys.obj_cost;
        sr.converged = false;
        sr.status = "FAILED";
        sr.code = last_code;
    }
    return sr;
}

#ifndef NODALIS_BUILD_LIB
// Built-in finite-difference verification of exact analytical Jacobian & Hessian
static bool check_derivatives(const Grid &g) {
    OpfProblem p;
    std::string err;
    if (!p.build(g, err)) {
        std::cerr << "Build failed: " << err << "\n";
        return false;
    }
    IpmState st;
    init_ipm_state(p, st, INIT_FLAT);
    // Perturb state to non-trivial angles, voltages, and multipliers
    for (int i = 0; i < p.nb; ++i) {
        if (!p.theta_fixed[i]) st.va[i] = 0.07 * std::sin(static_cast<double>(i + 1));
        if (!p.vm_fixed[i]) st.vm[i] = g.buses[i].vmin + (0.3 + 0.4 * std::abs(std::cos(i + 1))) * (g.buses[i].vmax - g.buses[i].vmin);
        st.lam_p[i] = 1.3 * std::cos(0.7 * (i + 1));
        st.lam_q[i] = -0.9 * std::sin(0.5 * (i + 1));
    }
    for (int m = 0; m < p.nh; ++m) {
        st.z[m] = 0.5 + 0.3 * std::abs(std::sin(m + 1));
        st.s[m] = 0.4 + 0.2 * std::abs(std::cos(m + 1));
    }

    EvalCache ev0, ev_p, ev_m;
    ev0.alloc(p); ev_p.alloc(p); ev_m.alloc(p);
    evaluate_state(p, st, ev0);

    // 1. Check r_va, r_vm against FD of Lagrangian L(va, vm)
    auto eval_L = [&](const IpmState &s_in) -> double {
        EvalCache e;
        e.alloc(p);
        evaluate_state(p, s_in, e);
        double L = e.f_scaled;
        for (int i = 0; i < p.nb; ++i) L += s_in.lam_p[i] * e.gp[i] + s_in.lam_q[i] * e.gq[i];
        for (int m = 0; m < p.nh; ++m) L += s_in.z[m] * e.h[m];
        for (int i = 0; i < p.nb; ++i) {
            if (!p.vm_fixed[i]) L += -s_in.zlv[i] * (s_in.vm[i] - g.buses[i].vmin) - s_in.zuv[i] * (g.buses[i].vmax - s_in.vm[i]);
        }
        return L;
    };

    const double eps = 1e-6;
    double max_grad_err = 0.0, max_grad_norm = 1.0;
    for (int i = 0; i < p.nb; ++i) {
        if (!p.theta_fixed[i]) {
            IpmState sp = st, sm = st;
            sp.va[i] += eps; sm.va[i] -= eps;
            double fd = (eval_L(sp) - eval_L(sm)) / (2.0 * eps);
            max_grad_err = std::max(max_grad_err, std::abs(fd - ev0.r_va[i]));
            max_grad_norm = std::max(max_grad_norm, std::abs(fd));
        }
        if (!p.vm_fixed[i]) {
            IpmState sp = st, sm = st;
            sp.vm[i] += eps; sm.vm[i] -= eps;
            double fd = (eval_L(sp) - eval_L(sm)) / (2.0 * eps);
            max_grad_err = std::max(max_grad_err, std::abs(fd - ev0.r_vm[i]));
            max_grad_norm = std::max(max_grad_norm, std::abs(fd));
        }
    }
    double rel_grad_err = max_grad_err / max_grad_norm;

    // 2. Check full reduced KKT matrix K * v against FD of KKT map (with zero barrier sigma terms to test pure Hessian & Jacobian)
    // Test with exact barrier terms included: d(r_va, r_vm)/d(va, vm) + sum (z/s) dh*dh^T + sig_v
    std::vector<double> d_pg(p.ng), d_qg(p.ng);
    assemble_reduced_kkt(p, st, ev0, 0.0, 0.0, d_pg, d_qg);

    // Random deterministic direction on (va, vm, lam_p, lam_q)
    std::vector<double> dv(4 * p.nb, 0.0);
    for (int i = 0; i < p.nb; ++i) {
        dv[4 * i + 0] = p.theta_fixed[i] ? 0.0 : std::sin(1.7 * (i + 1));
        dv[4 * i + 1] = p.vm_fixed[i] ? 0.0 : std::cos(2.3 * (i + 1));
        dv[4 * i + 2] = 0.0;
        dv[4 * i + 3] = 0.0;
    }

    // Analytic K * dv via spmv_permuted
    std::vector<double> p_dv(4 * p.nb), p_kdv(4 * p.nb), kdv(4 * p.nb);
    for (int j = 0; j < p.nb; ++j) {
        int old_j = p.ldlt.perm[j];
        std::memcpy(p_dv.data() + 4 * j, dv.data() + 4 * old_j, 4 * sizeof(double));
    }
    p.ldlt.spmv_permuted(p_dv.data(), p_kdv.data());
    for (int j = 0; j < p.nb; ++j) {
        int old_j = p.ldlt.perm[j];
        std::memcpy(kdv.data() + 4 * old_j, p_kdv.data() + 4 * j, 4 * sizeof(double));
    }

    // FD of (r_va, r_vm, gp, gq) along dv + exact barrier outer product check
    IpmState sp = st, sm = st;
    for (int i = 0; i < p.nb; ++i) {
        sp.va[i] += eps * dv[4 * i + 0]; sm.va[i] -= eps * dv[4 * i + 0];
        sp.vm[i] += eps * dv[4 * i + 1]; sm.vm[i] -= eps * dv[4 * i + 1];
    }
    evaluate_state(p, sp, ev_p);
    evaluate_state(p, sm, ev_m);

    // Add barrier Hessian*dv terms that are not part of fixed-z d(r_va, r_vm)
    std::vector<double> fd_kdv(4 * p.nb, 0.0);
    for (int i = 0; i < p.nb; ++i) {
        fd_kdv[4 * i + 0] = (ev_p.r_va[i] - ev_m.r_va[i]) / (2.0 * eps);
        fd_kdv[4 * i + 1] = (ev_p.r_vm[i] - ev_m.r_vm[i]) / (2.0 * eps);
        if (!p.vm_fixed[i]) {
            double sig_v = st.zlv[i] / (st.vm[i] - g.buses[i].vmin) + st.zuv[i] / (g.buses[i].vmax - st.vm[i]);
            fd_kdv[4 * i + 1] += sig_v * dv[4 * i + 1];
        }
        fd_kdv[4 * i + 2] = (ev_p.gp[i] - ev_m.gp[i]) / (2.0 * eps);
        fd_kdv[4 * i + 3] = (ev_p.gq[i] - ev_m.gq[i]) / (2.0 * eps);
    }
    for (int m = 0; m < p.nh; ++m) {
        double dh_dv = (ev_p.h[m] - ev_m.h[m]) / (2.0 * eps);
        double w = (st.z[m] / st.s[m]) * dh_dv;
        const IneqMeta &im = p.ineqs[m];
        if (im.type == IN_SF) {
            const Branch &br = g.branches[im.idx];
            const auto &dh = ev0.dhf[im.idx];
            fd_kdv[4 * br.fbus + 0] += w * dh[0]; fd_kdv[4 * br.fbus + 1] += w * dh[1];
            fd_kdv[4 * br.tbus + 0] += w * dh[2]; fd_kdv[4 * br.tbus + 1] += w * dh[3];
        } else if (im.type == IN_ST) {
            const Branch &br = g.branches[im.idx];
            const auto &dh = ev0.dht[im.idx];
            fd_kdv[4 * br.fbus + 0] += w * dh[0]; fd_kdv[4 * br.fbus + 1] += w * dh[1];
            fd_kdv[4 * br.tbus + 0] += w * dh[2]; fd_kdv[4 * br.tbus + 1] += w * dh[3];
        } else if (im.type == IN_ANGMAX) {
            const UniqueEdge &ue = p.edges[im.idx];
            fd_kdv[4 * ue.u + 0] += w; fd_kdv[4 * ue.v + 0] -= w;
        } else {
            const UniqueEdge &ue = p.edges[im.idx];
            fd_kdv[4 * ue.u + 0] -= w; fd_kdv[4 * ue.v + 0] += w;
        }
    }
    for (int i = 0; i < p.nb; ++i) {
        if (p.theta_fixed[i]) fd_kdv[4 * i + 0] = 0.0;
        if (p.vm_fixed[i]) fd_kdv[4 * i + 1] = 0.0;
    }

    double max_kkt_err = 0.0, max_kkt_norm = 1.0;
    for (int i = 0; i < 4 * p.nb; ++i) {
        max_kkt_err = std::max(max_kkt_err, std::abs(kdv[i] - fd_kdv[i]));
        max_kkt_norm = std::max(max_kkt_norm, std::abs(fd_kdv[i]));
    }
    double rel_kkt_err = max_kkt_err / max_kkt_norm;
    std::cout << std::scientific << std::setprecision(3)
              << "CHECK_DERIVS grad_abs_err=" << max_grad_err
              << " grad_rel_err=" << rel_grad_err
              << " kkt_abs_err=" << max_kkt_err
              << " kkt_rel_err=" << rel_kkt_err << "\n";
    return (rel_grad_err < 1e-7 && rel_kkt_err < 1e-6);
}
#endif

static std::string result_to_json(const SolveResult &sr, const Grid &g, bool include_solution) {
    std::ostringstream os;
    os << std::setprecision(15);
    os << "{";
    os << "\"status\":\"" << sr.status << "\",";
    os << "\"code\":\"" << sr.code << "\",";
    os << "\"converged\":" << (sr.converged ? "true" : "false") << ",";
    os << "\"nb\":" << g.buses.size() << ",";
    os << "\"ng\":" << g.gens.size() << ",";
    os << "\"nl\":" << g.branches.size() << ",";
    os << "\"iterations\":" << sr.iterations << ",";
    os << "\"attempts\":" << sr.attempts << ",";
    os << "\"nnz_L_blocks\":" << sr.nnz_L_blocks << ",";
    os << "\"parse_ms\":" << std::fixed << std::setprecision(3) << sr.parse_ms << ",";
    os << "\"symbolic_ms\":" << sr.symbolic_ms << ",";
    os << "\"solve_time_ms\":" << (sr.symbolic_ms + sr.solve_ms) << ",";
    os << "\"ipm_only_ms\":" << sr.solve_ms << ",";
    os << "\"total_wall_ms\":" << sr.total_ms << ",";
    os << std::setprecision(15) << std::defaultfloat;
    if (is_fin(sr.obj_cost)) os << "\"cost\":" << sr.obj_cost << ",";
    else os << "\"cost\":null,";
    os << "\"max_p_bal_pu\":" << sr.phys.max_p_bal << ",";
    os << "\"max_q_bal_pu\":" << sr.phys.max_q_bal << ",";
    os << "\"max_eq\":" << sr.max_eq << ",";
    os << "\"max_ineq\":" << sr.max_ineq << ",";
    os << "\"rel_dual\":" << sr.rel_dual << ",";
    os << "\"mu\":" << sr.mu << ",";
    os << "\"phys_ok_1e7\":" << (sr.phys.ok_1e7 ? "true" : "false");

    if (include_solution && !sr.vm.empty()) {
        auto write_vec = [&](const char *key, const std::vector<double> &v) {
            os << ",\"" << key << "\":[";
            for (size_t i = 0; i < v.size(); ++i) {
                if (i) os << ",";
                if (is_fin(v[i])) os << std::setprecision(17) << v[i];
                else os << "null";
            }
            os << "]";
        };
        write_vec("vm", sr.vm);
        write_vec("va_rad", sr.va);
        write_vec("pg_pu", sr.pg);
        write_vec("qg_pu", sr.qg);
    }
    os << "}\n";
    return os.str();
}

}  // namespace nodalis

// Optional C ABI for zero-overhead Python ctypes integration
extern "C" int nodalis_solve_matpower_capi(const char *m_path, double timeout_s,
                                           int include_sol, char *out_buf, int out_cap) {
    if (!m_path || !out_buf || out_cap <= 0) return -1;
    double t0 = nodalis::now_ms();
    nodalis::Grid g;
    std::string err;
    double tp0 = nodalis::now_ms();
    bool parsed = nodalis::parse_matpower_file(m_path, g, err);
    double parse_ms = nodalis::now_ms() - tp0;

    nodalis::SolveResult sr;
    if (!parsed) {
        sr.converged = false;
        sr.status = "REJECTED";
        sr.code = err;
        sr.parse_ms = parse_ms;
        sr.total_ms = nodalis::now_ms() - t0;
    } else {
        sr = nodalis::solve_grid(g, timeout_s);
        sr.parse_ms = parse_ms;
        sr.total_ms = nodalis::now_ms() - t0;
    }
    std::string js = nodalis::result_to_json(sr, g, include_sol != 0);
    if (static_cast<int>(js.size()) + 1 > out_cap) {
        return static_cast<int>(js.size()) + 1;
    }
    std::memcpy(out_buf, js.c_str(), js.size() + 1);
    return 0;
}

#ifndef NODALIS_BUILD_LIB
int main(int argc, char **argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <case.m> [--timeout <sec>] [--sol-out <path>] [--check-derivs]\n";
        return 2;
    }
    std::string m_path = argv[1];
    double timeout_s = 60.0;
    std::string sol_out;
    bool check_derivs = false;
    for (int i = 2; i < argc; ++i) {
        if (std::strcmp(argv[i], "--timeout") == 0 && i + 1 < argc) {
            timeout_s = std::atof(argv[++i]);
        } else if (std::strcmp(argv[i], "--sol-out") == 0 && i + 1 < argc) {
            sol_out = argv[++i];
        } else if (std::strcmp(argv[i], "--check-derivs") == 0) {
            check_derivs = true;
        } else if (std::strcmp(argv[i], "--verbose") == 0) {
            nodalis::g_verbose = true;
        }
    }

    double t0 = nodalis::now_ms();
    nodalis::Grid g;
    std::string err;
    double tp0 = nodalis::now_ms();
    bool parsed = nodalis::parse_matpower_file(m_path, g, err);
    double parse_ms = nodalis::now_ms() - tp0;

    if (!parsed) {
        nodalis::SolveResult sr;
        sr.converged = false;
        sr.status = "REJECTED";
        sr.code = err;
        sr.parse_ms = parse_ms;
        sr.total_ms = nodalis::now_ms() - t0;
        std::cout << nodalis::result_to_json(sr, g, false);
        return 0;
    }

    if (check_derivs) {
        bool ok = nodalis::check_derivatives(g);
        return ok ? 0 : 1;
    }

    nodalis::SolveResult sr = nodalis::solve_grid(g, timeout_s);
    sr.parse_ms = parse_ms;
    sr.total_ms = nodalis::now_ms() - t0;

    if (!sol_out.empty()) {
        std::ofstream fout(sol_out, std::ios::out | std::ios::binary);
        fout << nodalis::result_to_json(sr, g, true);
    }
    std::cout << nodalis::result_to_json(sr, g, false);
    return 0;
}
#endif
