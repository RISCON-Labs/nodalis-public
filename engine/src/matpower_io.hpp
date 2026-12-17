#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <queue>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace nodalis {

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kDegToRad = kPi / 180.0;

struct Bus {
    int idx = 0;
    int bus_id = 0;
    int type = 1;
    double pd_pu = 0.0;
    double qd_pu = 0.0;
    double gs_pu = 0.0;
    double bs_pu = 0.0;
    double vm_init = 1.0;
    double va_init_rad = 0.0;
    double vmin = 0.9;
    double vmax = 1.1;
    bool is_ref = false;
};

struct Gen {
    int idx = 0;
    int orig_idx = 0;
    int bus = 0;
    double pmin_pu = 0.0;
    double pmax_pu = 0.0;
    double qmin_pu = 0.0;
    double qmax_pu = 0.0;
    double pg_init_pu = 0.0;
    double qg_init_pu = 0.0;
    double c2_pu = 0.0;
    double c1_pu = 0.0;
    double c0 = 0.0;
};

struct Branch {
    int idx = 0;
    int orig_idx = 0;
    int fbus = 0;
    int tbus = 0;
    double r = 0.0;
    double x = 0.0;
    double b = 0.0;
    double tap = 1.0;
    double shift_rad = 0.0;
    double smax_pu = 0.0;
    bool has_angmin = false;
    bool has_angmax = false;
    double angmin_rad = -kPi;
    double angmax_rad = kPi;
    double g_ff = 0.0, b_ff = 0.0;
    double g_ft = 0.0, b_ft = 0.0;
    double g_tf = 0.0, b_tf = 0.0;
    double g_tt = 0.0, b_tt = 0.0;
};

struct Grid {
    double base_mva = 100.0;
    std::vector<Bus> buses;
    std::vector<Gen> gens;
    std::vector<Branch> branches;
    std::vector<int> ref_buses;
};

inline bool is_fin(double x) {
    return std::isfinite(x);
}

inline std::string strip_matlab_comments(const std::string &raw) {
    std::string out;
    out.reserve(raw.size());
    bool in_comment = false;
    for (char ch : raw) {
        if (ch == '%') {
            in_comment = true;
        } else if (ch == '\n' || ch == '\r') {
            in_comment = false;
            out.push_back('\n');
        } else if (!in_comment) {
            out.push_back(ch);
        }
    }
    return out;
}

inline bool extract_scalar(const std::string &text, const std::string &name, double &out_val) {
    const std::string key = "mpc." + name;
    size_t pos = text.find(key);
    while (pos != std::string::npos) {
        size_t after = pos + key.size();
        if (after < text.size() && (std::isalnum(static_cast<unsigned char>(text[after])) || text[after] == '_')) {
            pos = text.find(key, after);
            continue;
        }
        size_t eq = text.find('=', after);
        if (eq == std::string::npos) return false;
        const char *p = text.c_str() + eq + 1;
        while (*p && std::isspace(static_cast<unsigned char>(*p))) ++p;
        char *endp = nullptr;
        double v = std::strtod(p, &endp);
        if (endp == p) return false;
        out_val = v;
        return true;
    }
    return false;
}

inline bool extract_matrix(const std::string &text, const std::string &name,
                           std::vector<std::vector<double>> &rows) {
    rows.clear();
    const std::string key = "mpc." + name;
    size_t pos = text.find(key);
    while (pos != std::string::npos) {
        size_t after = pos + key.size();
        if (after < text.size() && (std::isalnum(static_cast<unsigned char>(text[after])) || text[after] == '_')) {
            pos = text.find(key, after);
            continue;
        }
        size_t eq = text.find('=', after);
        if (eq == std::string::npos) return false;
        size_t lb = text.find('[', eq + 1);
        if (lb == std::string::npos) return false;
        size_t rb = text.find(']', lb + 1);
        if (rb == std::string::npos) return false;

        const char *p = text.c_str() + lb + 1;
        const char *end = text.c_str() + rb;
        std::vector<double> cur_row;
        cur_row.reserve(24);
        while (p < end) {
            while (p < end && (*p == ' ' || *p == '\t' || *p == ',')) ++p;
            if (p >= end) break;
            if (*p == ';' || *p == '\n' || *p == '\r') {
                if (!cur_row.empty()) {
                    rows.push_back(std::move(cur_row));
                    cur_row.clear();
                    cur_row.reserve(24);
                }
                ++p;
                continue;
            }
            char *nextp = nullptr;
            double v = std::strtod(p, &nextp);
            if (nextp == p) {
                // Handle unexpected token safely (fail closed)
                return false;
            }
            cur_row.push_back(v);
            p = nextp;
        }
        if (!cur_row.empty()) {
            rows.push_back(std::move(cur_row));
        }
        return true;
    }
    return false;
}

inline bool parse_matpower_file(const std::string &path, Grid &grid, std::string &err_code) {
    err_code = "OK";
    grid = Grid{};

    std::ifstream fin(path, std::ios::in | std::ios::binary);
    if (!fin) {
        err_code = "NODALIS-IO-OPEN-FAILED";
        return false;
    }
    std::ostringstream ss;
    ss << fin.rdbuf();
    std::string clean = strip_matlab_comments(ss.str());

    double base_mva = 100.0;
    if (!extract_scalar(clean, "baseMVA", base_mva)) {
        base_mva = 100.0;
    }
    if (!is_fin(base_mva) || base_mva <= 0.0) {
        err_code = "NODALIS-INVALID-BASEMVA";
        return false;
    }
    grid.base_mva = base_mva;

    std::vector<std::vector<double>> bus_rows, gen_rows, branch_rows, gencost_rows;
    if (!extract_matrix(clean, "bus", bus_rows) ||
        !extract_matrix(clean, "gen", gen_rows) ||
        !extract_matrix(clean, "branch", branch_rows) ||
        !extract_matrix(clean, "gencost", gencost_rows)) {
        err_code = "NODALIS-MATPOWER-PARSE-ERROR";
        return false;
    }
    if (gencost_rows.size() < gen_rows.size()) {
        err_code = "NODALIS-GENCOST-SHORT";
        return false;
    }

    std::unordered_map<int, int> bus_id_to_idx;
    bus_id_to_idx.reserve(bus_rows.size() * 2 + 1);
    grid.buses.reserve(bus_rows.size());

    for (const auto &r : bus_rows) {
        if (r.size() < 13) {
            err_code = "NODALIS-MALFORMED-BUS-ROW";
            return false;
        }
        for (size_t c = 0; c < 13; ++c) {
            if (!is_fin(r[c])) {
                err_code = "NODALIS-NONFINITE-INPUT";
                return false;
            }
        }
        int bid = static_cast<int>(std::llround(r[0]));
        int btype = static_cast<int>(std::llround(r[1]));
        if (btype == 4) continue;
        if (bus_id_to_idx.count(bid)) {
            err_code = "NODALIS-DUPLICATE-BUS-ID";
            return false;
        }
        Bus b;
        b.idx = static_cast<int>(grid.buses.size());
        b.bus_id = bid;
        b.type = btype;
        b.pd_pu = r[2] / base_mva;
        b.qd_pu = r[3] / base_mva;
        b.gs_pu = r[4] / base_mva;
        b.bs_pu = r[5] / base_mva;
        b.vm_init = r[7];
        b.va_init_rad = r[8] * kDegToRad;
        b.vmax = r[11];
        b.vmin = r[12];
        if (b.vmin <= 0.0 || b.vmax < b.vmin - 1e-12) {
            err_code = "NODALIS-INVALID-VOLTAGE-BOUNDS";
            return false;
        }
        if (b.vmax < b.vmin) b.vmax = b.vmin;
        bus_id_to_idx[bid] = b.idx;
        grid.buses.push_back(b);
    }

    if (grid.buses.empty()) {
        err_code = "NODALIS-EMPTY-BUSES";
        return false;
    }

    grid.gens.reserve(gen_rows.size());
    for (size_t g_orig = 0; g_orig < gen_rows.size(); ++g_orig) {
        const auto &r = gen_rows[g_orig];
        if (r.size() < 10) {
            err_code = "NODALIS-MALFORMED-GEN-ROW";
            return false;
        }
        for (size_t c = 0; c < 10; ++c) {
            if (!is_fin(r[c])) {
                err_code = "NODALIS-NONFINITE-INPUT";
                return false;
            }
        }
        if (r[7] <= 0.0) continue;
        int bid = static_cast<int>(std::llround(r[0]));
        auto it = bus_id_to_idx.find(bid);
        if (it == bus_id_to_idx.end()) continue;

        const auto &gc = gencost_rows[g_orig];
        if (gc.size() < 4) {
            err_code = "NODALIS-MALFORMED-GENCOST";
            return false;
        }
        int model = static_cast<int>(std::llround(gc[0]));
        if (model != 2) {
            err_code = "NODALIS-UNSUPPORTED-GENCOST-MODEL";
            return false;
        }
        int ncoef = static_cast<int>(std::llround(gc[3]));
        if (ncoef < 0 || ncoef > 3 || static_cast<size_t>(4 + ncoef) > gc.size()) {
            err_code = "NODALIS-UNSUPPORTED-GENCOST-DEGREE";
            return false;
        }
        double c2 = 0.0, c1 = 0.0, c0 = 0.0;
        if (ncoef == 3) {
            c2 = gc[4]; c1 = gc[5]; c0 = gc[6];
        } else if (ncoef == 2) {
            c1 = gc[4]; c0 = gc[5];
        } else if (ncoef == 1) {
            c0 = gc[4];
        }
        if (!is_fin(c2) || !is_fin(c1) || !is_fin(c0)) {
            err_code = "NODALIS-NONFINITE-INPUT";
            return false;
        }

        Gen g;
        g.idx = static_cast<int>(grid.gens.size());
        g.orig_idx = static_cast<int>(g_orig);
        g.bus = it->second;
        g.pg_init_pu = r[1] / base_mva;
        g.qg_init_pu = r[2] / base_mva;
        g.qmax_pu = r[3] / base_mva;
        g.qmin_pu = r[4] / base_mva;
        g.pmax_pu = r[8] / base_mva;
        g.pmin_pu = r[9] / base_mva;
        if (g.pmax_pu < g.pmin_pu - 1e-12 || g.qmax_pu < g.qmin_pu - 1e-12) {
            err_code = "NODALIS-INVALID-GEN-BOUNDS";
            return false;
        }
        if (g.pmax_pu < g.pmin_pu) g.pmax_pu = g.pmin_pu;
        if (g.qmax_pu < g.qmin_pu) g.qmax_pu = g.qmin_pu;
        g.c2_pu = c2 * base_mva * base_mva;
        g.c1_pu = c1 * base_mva;
        g.c0 = c0;
        grid.gens.push_back(g);
    }

    if (grid.gens.empty()) {
        err_code = "NODALIS-NO-ONLINE-GENS";
        return false;
    }

    grid.branches.reserve(branch_rows.size());
    for (size_t l_orig = 0; l_orig < branch_rows.size(); ++l_orig) {
        const auto &r = branch_rows[l_orig];
        if (r.size() < 6) {
            err_code = "NODALIS-MALFORMED-BRANCH-ROW";
            return false;
        }
        double status = (r.size() > 10) ? r[10] : 1.0;
        if (!is_fin(status)) {
            err_code = "NODALIS-NONFINITE-INPUT";
            return false;
        }
        if (status <= 0.0) continue;

        int fb = static_cast<int>(std::llround(r[0]));
        int tb = static_cast<int>(std::llround(r[1]));
        auto itf = bus_id_to_idx.find(fb);
        auto itt = bus_id_to_idx.find(tb);
        if (itf == bus_id_to_idx.end() || itt == bus_id_to_idx.end()) continue;
        if (itf->second == itt->second) {
            err_code = "NODALIS-SELF-LOOP-BRANCH";
            return false;
        }

        double br_r = r[2], br_x = r[3], br_b = r[4], rate_a = r[5];
        double tap_raw = (r.size() > 8) ? r[8] : 0.0;
        double shift_deg = (r.size() > 9) ? r[9] : 0.0;
        double angmin_deg = (r.size() > 11) ? r[11] : -360.0;
        double angmax_deg = (r.size() > 12) ? r[12] : 360.0;

        if (!is_fin(br_r) || !is_fin(br_x) || !is_fin(br_b) || !is_fin(rate_a) ||
            !is_fin(tap_raw) || !is_fin(shift_deg) || !is_fin(angmin_deg) || !is_fin(angmax_deg)) {
            err_code = "NODALIS-NONFINITE-INPUT";
            return false;
        }
        if (rate_a < 0.0) {
            err_code = "NODALIS-NEGATIVE-RATEA";
            return false;
        }
        double denom = br_r * br_r + br_x * br_x;
        if (denom <= 0.0) {
            err_code = "NODALIS-ZERO-IMPEDANCE";
            return false;
        }

        double tap = (tap_raw == 0.0) ? 1.0 : tap_raw;
        double shift_rad = shift_deg * kDegToRad;
        double gs = br_r / denom;
        double bs = -br_x / denom;
        double cs = std::cos(shift_rad);
        double sn = std::sin(shift_rad);
        double inv_tap2 = 1.0 / (tap * tap);
        double inv_tap = 1.0 / tap;

        // y_ff = (gs + j*(bs + 0.5*b)) / tap^2
        // y_ft = -(gs + j*bs) / (tap*(cs - j*sn)) = -(gs + j*bs)*(cs + j*sn)/tap
        // y_tf = -(gs + j*bs) / (tap*(cs + j*sn)) = -(gs + j*bs)*(cs - j*sn)/tap
        // y_tt = gs + j*(bs + 0.5*b)
        Branch br;
        br.idx = static_cast<int>(grid.branches.size());
        br.orig_idx = static_cast<int>(l_orig);
        br.fbus = itf->second;
        br.tbus = itt->second;
        br.r = br_r;
        br.x = br_x;
        br.b = br_b;
        br.tap = tap;
        br.shift_rad = shift_rad;
        br.smax_pu = (rate_a > 0.0) ? (rate_a / base_mva) : 0.0;

        bool unconstrained = (angmin_deg == 0.0 && angmax_deg == 0.0);
        br.has_angmin = (!unconstrained) && (angmin_deg > -360.0 && angmin_deg < 360.0);
        br.has_angmax = (!unconstrained) && (angmax_deg > -360.0 && angmax_deg < 360.0);
        if (br.has_angmin && br.has_angmax && angmin_deg > angmax_deg + 1e-12) {
            err_code = "NODALIS-INVALID-ANGLE-BOUNDS";
            return false;
        }
        br.angmin_rad = br.has_angmin ? (angmin_deg * kDegToRad) : -kPi;
        br.angmax_rad = br.has_angmax ? (angmax_deg * kDegToRad) : kPi;

        br.g_ff = gs * inv_tap2;
        br.b_ff = (bs + 0.5 * br_b) * inv_tap2;
        br.g_ft = -(gs * cs - bs * sn) * inv_tap;
        br.b_ft = -(gs * sn + bs * cs) * inv_tap;
        br.g_tf = -(gs * cs + bs * sn) * inv_tap;
        br.b_tf = -(bs * cs - gs * sn) * inv_tap;
        br.g_tt = gs;
        br.b_tt = bs + 0.5 * br_b;
        grid.branches.push_back(br);
    }

    // Connectivity, island infeasibility guards, and per-component reference bus selection
    const int nb = static_cast<int>(grid.buses.size());
    std::vector<std::vector<int>> adj(nb);
    for (const auto &br : grid.branches) {
        adj[br.fbus].push_back(br.tbus);
        adj[br.tbus].push_back(br.fbus);
    }
    std::vector<uint8_t> has_gen(nb, 0);
    std::vector<double> bus_pmax(nb, 0.0);
    for (const auto &g : grid.gens) {
        has_gen[g.bus] = 1;
        bus_pmax[g.bus] += g.pmax_pu;
    }

    std::vector<uint8_t> vis(nb, 0);
    std::vector<int> comp;
    comp.reserve(nb);
    for (int s = 0; s < nb; ++s) {
        if (vis[s]) continue;
        comp.clear();
        std::queue<int> q;
        q.push(s);
        vis[s] = 1;
        while (!q.empty()) {
            int u = q.front();
            q.pop();
            comp.push_back(u);
            for (int v : adj[u]) {
                if (!vis[v]) {
                    vis[v] = 1;
                    q.push(v);
                }
            }
        }
        double comp_pd = 0.0, comp_abs = 0.0, comp_pmax = 0.0, comp_min_gs = 0.0;
        bool comp_has_gen = false;
        int chosen_ref = -1;
        for (int u : comp) {
            comp_pd += grid.buses[u].pd_pu;
            comp_abs += std::abs(grid.buses[u].pd_pu) + std::abs(grid.buses[u].qd_pu);
            comp_pmax += bus_pmax[u];
            if (has_gen[u]) comp_has_gen = true;
            if (grid.buses[u].gs_pu < comp_min_gs) comp_min_gs = grid.buses[u].gs_pu;
            if (grid.buses[u].type == 3 && chosen_ref < 0) chosen_ref = u;
        }
        if (comp_abs > 1e-12 && !comp_has_gen) {
            err_code = "NODALIS-INFEASIBLE-ISLANDED-LOAD";
            return false;
        }
        if (comp_min_gs >= -1e-12 && comp_pd > comp_pmax + 1e-6) {
            err_code = "NODALIS-INFEASIBLE-OVERLOAD";
            return false;
        }
        if (chosen_ref < 0) chosen_ref = comp[0];
        grid.buses[chosen_ref].is_ref = true;
        grid.ref_buses.push_back(chosen_ref);
    }

    return true;
}

}  // namespace nodalis
